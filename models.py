"""
CG-SDE: Conditional Graph Stochastic Differential Equation
Conditional Diffusion Stress Testing in a Synthetic High-Frequency Proxy Trade Network
Reference: Sections 2.1-2.5 and Appendix C Algorithm 1 of the manuscript
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Dataset
from typing import Tuple, Optional, List, Callable
import warnings

warnings.filterwarnings('ignore')


class PoincareManifold:
    """Poincaré ball model operations for hyperbolic geometry (c = 1.0 baseline)."""

    def __init__(self, dim: int = 64, c: float = 1.0):
        self.dim = dim
        self.c = c

    def conformal_factor(self, x: torch.Tensor) -> torch.Tensor:
        """Compute conformal factor lambda_x = 2 / (1 - c ||x||^2) clamped to ball interior."""
        x_norm_sq = torch.sum(x ** 2, dim=-1, keepdim=True)
        denom = torch.clamp(1.0 - self.c * x_norm_sq, min=1e-5)
        return 2.0 / denom

    def mobius_add(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Möbius addition on Poincaré ball."""
        x_norm_sq = torch.sum(x ** 2, dim=-1, keepdim=True)
        y_norm_sq = torch.sum(y ** 2, dim=-1, keepdim=True)
        xy_dot = torch.sum(x * y, dim=-1, keepdim=True)

        numerator = (1.0 + 2.0 * self.c * xy_dot + self.c * y_norm_sq) * x + (1.0 - self.c * x_norm_sq) * y
        denominator = 1.0 + 2.0 * self.c * xy_dot + (self.c ** 2) * x_norm_sq * y_norm_sq
        return numerator / torch.clamp(denominator, min=1e-8)

    def exp_map(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Riemannian exponential map Exp_x(v) from tangent space at x to the Poincaré ball."""
        sqrt_c = x.new_tensor(self.c).sqrt()
        lambda_x = self.conformal_factor(x)
        v_norm = torch.norm(v, dim=-1, keepdim=True)
        arg = torch.clamp(sqrt_c * lambda_x * v_norm / 2.0, max=15.0)
        tanh_factor = torch.tanh(arg)
        direction = v / torch.clamp(v_norm, min=1e-8)
        step = direction * (tanh_factor / sqrt_c)
        return self.mobius_add(x, step)

    def log_map(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Riemannian logarithmic map Log_x(y) from Poincaré ball to tangent space at x."""
        sqrt_c = x.new_tensor(self.c).sqrt()
        diff = self.mobius_add(-x, y)
        diff_norm = torch.norm(diff, dim=-1, keepdim=True)
        lambda_x = self.conformal_factor(x)
        norm_factor = 2.0 / (sqrt_c * lambda_x)
        clamped_norm = torch.clamp(sqrt_c * diff_norm, max=1.0 - 1e-5)
        atanh_factor = torch.atanh(clamped_norm)
        return diff * (norm_factor * atanh_factor / torch.clamp(diff_norm, min=1e-8))

    def geodesic_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Hyperbolic geodesic distance between points."""
        sqrt_c = x.new_tensor(self.c).sqrt()
        diff = self.mobius_add(-x, y)
        diff_norm = torch.clamp(sqrt_c * torch.norm(diff, dim=-1), max=1.0 - 1e-5)
        return (2.0 / sqrt_c) * torch.atanh(diff_norm)

    def clip_to_ball(self, x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Clip disk coordinates below 1 / sqrt(c) - eps (Section 2.4 / Algorithm 1)."""
        norm = torch.norm(x, dim=-1, keepdim=True)
        max_norm = (1.0 / float(np.sqrt(self.c))) - eps
        scale = torch.clamp(max_norm / torch.clamp(norm, min=1e-12), max=1.0)
        return x * scale


class ScoreGNN(nn.Module):
    """Multi-order spatial attention score matching network outputting Riemannian gradient s_omega."""

    def __init__(
        self,
        node_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 4,
        M: int = 3,
        dropout: float = 0.15,
        leaky_slope: float = 0.2,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.M = M
        self.dropout = dropout

        self.W_q = nn.Linear(node_dim, hidden_dim)
        self.W_k = nn.Linear(node_dim, hidden_dim)
        self.W_c = nn.Linear(node_dim, hidden_dim)
        self.time_proj = nn.Linear(1, hidden_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True,
        )

        self.projection_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LeakyReLU(leaky_slope),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_layers)
        ])

        self.output_proj = nn.Linear(hidden_dim, node_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.manifold = PoincareManifold(dim=node_dim)

    def forward(
        self,
        Y: torch.Tensor,
        C: torch.Tensor,
        t: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate Riemannian gradient field s_omega(Y_t, C, t) aligned with Equation 6."""
        t_feat = self.time_proj(t.view(-1, 1, 1).expand(Y.shape[0], Y.shape[1], 1))
        Z = self.W_q(Y) + self.W_c(C) + t_feat

        adj_2d = adjacency[0] if adjacency.dim() == 3 else adjacency
        adj_bin = (adj_2d > 0).float()

        for _m in range(1, self.M + 1):
            hop_mask = (adj_bin == 0)
            if hop_mask.all():
                hop_mask = None
            for layer_idx in range(self.num_layers):
                attn_out, _ = self.attention(Z, Z, Z, attn_mask=hop_mask)
                Z = self.layer_norm(Z + attn_out)
                proj_out = self.projection_layers[layer_idx](Z)
                Z = self.layer_norm(Z + proj_out)
                Z = F.dropout(Z, p=self.dropout, training=self.training)
            adj_bin = ((adj_bin @ (adj_2d > 0).float()) > 0).float()

        raw_score = self.output_proj(Z)

        # Riemannian gradient scaling factor ((1 - ||Y||^2)^2) / 4 from Equation 6
        y_norm_sq = torch.sum(Y ** 2, dim=-1, keepdim=True)
        riemannian_scale = (torch.clamp(1.0 - y_norm_sq, min=1e-5) ** 2) / 4.0
        return raw_score * riemannian_scale


class ForwardSDE:
    """Forward variance-preserving artificial corruption process (Equation 2)."""

    def __init__(
        self,
        theta_min: float = 0.1,
        theta_max: float = 20.0,
        T: float = 1.0,
        manifold: Optional[PoincareManifold] = None,
    ):
        self.theta_min = theta_min
        self.theta_max = theta_max
        self.T = T
        self.manifold = manifold or PoincareManifold()

    def noise_schedule(self, t: torch.Tensor) -> torch.Tensor:
        """Linear noise scheduling function theta(t)."""
        return self.theta_min + t * (self.theta_max - self.theta_min)

    def forward_step(
        self,
        Y: torch.Tensor,
        t: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single tangent-space Euler-Maruyama corruption step with exponential-map retraction."""
        theta_t = self.noise_schedule(t)
        noise = torch.randn_like(Y) * torch.sqrt(theta_t * dt)
        delta_Y = -0.5 * theta_t * Y * dt + noise
        Y_next = self.manifold.exp_map(Y, delta_Y)
        Y_next = self.manifold.clip_to_ball(Y_next)
        return Y_next, noise

    def forward_chain(
        self,
        Y_0: torch.Tensor,
        K: int = 1000,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward artificial corruption chain."""
        dt = self.T / K
        Y_t = Y_0.clone()
        noise_history = []

        for k in range(K):
            t_k = Y_0.new_tensor(k * dt)
            Y_t, noise = self.forward_step(Y_t, t_k, dt)
            noise_history.append(noise)

        return Y_t, torch.stack(noise_history)


class InverseEulerMaruyamaSolver:
    """Reverse-time Euler-Maruyama sampler with retraction and Dykstra flow projection (Equations 8-10)."""

    def __init__(
        self,
        K: int = 1000,
        theta_min: float = 0.1,
        theta_max: float = 20.0,
        T: float = 1.0,
        dykstra_max_iter: int = 50,
        dykstra_tol: float = 1e-6,
        manifold: Optional[PoincareManifold] = None,
    ):
        self.K = K
        self.theta_min = theta_min
        self.theta_max = theta_max
        self.T = T
        self.dt = T / K
        self.dykstra_max_iter = dykstra_max_iter
        self.dykstra_tol = dykstra_tol
        self.manifold = manifold or PoincareManifold()

    def noise_schedule(self, t: torch.Tensor) -> torch.Tensor:
        return self.theta_min + t * (self.theta_max - self.theta_min)

    def dykstra_flow_projection(
        self,
        Y_retracted: torch.Tensor,
        b_i: torch.Tensor,
        eps_i: torch.Tensor,
    ) -> torch.Tensor:
        """Ambient Euclidean Dykstra alternating projection onto nonnegativity and deficit-adjusted balance set C."""
        x = Y_retracted.clone()
        p_nonneg = torch.zeros_like(x)
        p_bal = torch.zeros_like(x)
        n_cols = max(x.shape[-1], 1)
        is_square = (x.dim() >= 2 and x.shape[-2] == x.shape[-1])

        for _ in range(self.dykstra_max_iter):
            x_old = x.clone()

            # Projection 1: nonnegative orthant
            y_pos = torch.clamp(x + p_nonneg, min=0.0)
            p_nonneg = x + p_nonneg - y_pos

            # Projection 2: deficit-adjusted node flow balance |sum_j Y_ij - sum_j Y_ji - b_i| <= eps_i
            z = y_pos + p_bal
            inflow = torch.sum(z, dim=-1, keepdim=True)
            if is_square:
                outflow = torch.sum(z, dim=-2, keepdim=True).transpose(-1, -2)
            else:
                outflow = torch.sum(z, dim=-2, keepdim=True).mean(dim=-1, keepdim=True).expand_as(inflow)
            imbalance = inflow - outflow - b_i
            excess = torch.clamp(torch.abs(imbalance) - eps_i, min=0.0) * torch.sign(imbalance)
            x = z - excess / (2.0 * n_cols)
            p_bal = z - x

            rel_change = torch.norm(x - x_old) / torch.clamp(torch.norm(x_old), min=1e-8)
            if rel_change.item() < self.dykstra_tol:
                break

        return x

    def solve(
        self,
        Y_T: torch.Tensor,
        C: torch.Tensor,
        score_func: Callable,
        adjacency: torch.Tensor,
        b_i: Optional[torch.Tensor] = None,
        eps_i: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute Algorithm 1: conformal rescaling, Eq. 8 increment, Exp retraction, clipping, and Dykstra projection."""
        Y_k = self.manifold.clip_to_ball(Y_T.clone())

        for k in range(self.K, 0, -1):
            t_k = Y_k.new_tensor(k * self.dt)
            theta_tk = self.noise_schedule(t_k)

            xi_k = torch.randn_like(Y_k) * torch.sqrt(theta_tk * self.dt)
            s_riemann = score_func(Y_k, C, t_k, adjacency)

            # Recover tangent-space Euclidean score via squared conformal factor lambda(Y_k)^2
            lambda_sq = self.manifold.conformal_factor(Y_k) ** 2
            tangent_score = lambda_sq * s_riemann

            # Tangent-space Euler-Maruyama increment Delta Y_k (Equation 8)
            delta_Y = (
                0.5 * theta_tk * self.dt * Y_k
                + theta_tk * self.dt * tangent_score
                + xi_k
            )

            # Retract increment onto Poincaré ball and clip disk coordinates (Equation 9 lead-in)
            Y_prime = self.manifold.exp_map(Y_k, delta_Y)
            Y_prime = self.manifold.clip_to_ball(Y_prime)

            # Ambient Euclidean Dykstra projection onto constraint set C (Equations 9-10)
            if b_i is not None and eps_i is not None:
                Y_k = self.dykstra_flow_projection(Y_prime, b_i, eps_i)
            else:
                Y_k = torch.clamp(Y_prime, min=0.0)

        return Y_k


class ConditionalGraphSDE(nn.Module):
    """Complete CG-SDE framework for conditional stress testing in a synthetic proxy trade network."""

    def __init__(
        self,
        node_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 4,
        M: int = 3,
        K: int = 1000,
        theta_min: float = 0.1,
        theta_max: float = 20.0,
        T: float = 1.0,
        dropout: float = 0.15,
        leaky_slope: float = 0.2,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.K = K
        self.T = T
        self.dt = T / K

        self.manifold = PoincareManifold(dim=node_dim)
        self.score_gnn = ScoreGNN(
            node_dim=node_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            M=M,
            dropout=dropout,
            leaky_slope=leaky_slope,
        )
        self.forward_sde = ForwardSDE(
            theta_min=theta_min,
            theta_max=theta_max,
            T=T,
            manifold=self.manifold,
        )
        self.inverse_solver = InverseEulerMaruyamaSolver(
            K=K,
            theta_min=theta_min,
            theta_max=theta_max,
            T=T,
            manifold=self.manifold,
        )

    def compute_loss_weight(self, t: torch.Tensor) -> torch.Tensor:
        """Time-dependent loss balancing weight lambda(t) matched to theta(t)."""
        return self.forward_sde.noise_schedule(t)

    def forward_denoising_loss(
        self,
        Y_0: torch.Tensor,
        C: torch.Tensor,
        t: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Curvature-weighted denoising score matching loss (Equation 5)."""
        Y_t, noise = self.forward_sde.forward_step(Y_0, t, self.dt)
        score_pred = self.score_gnn(Y_t, C, t, adjacency)

        theta_t = self.forward_sde.noise_schedule(t)
        euclid_target = -noise / (torch.sqrt(theta_t * self.dt) + 1e-8)

        y_norm_sq = torch.sum(Y_t ** 2, dim=-1, keepdim=True)
        riemannian_scale = (torch.clamp(1.0 - y_norm_sq, min=1e-5) ** 2) / 4.0
        score_true = euclid_target * riemannian_scale

        lambda_t = self.compute_loss_weight(t)
        return lambda_t * torch.mean((score_pred - score_true) ** 2)

    def train_step(
        self,
        Y_0: torch.Tensor,
        C: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        t = torch.rand(1, device=Y_0.device) * self.T
        return self.forward_denoising_loss(Y_0, C, t, adjacency)

    def reconstruct(
        self,
        Y_T: torch.Tensor,
        C: torch.Tensor,
        adjacency: torch.Tensor,
        b_i: Optional[torch.Tensor] = None,
        eps_i: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.inverse_solver.solve(
            Y_T=Y_T,
            C=C,
            score_func=self.score_gnn,
            adjacency=adjacency,
            b_i=b_i,
            eps_i=eps_i,
        )


class TradeNetworkDataset(Dataset):
    """Dataset for synthetic high-frequency proxy trade graph snapshots."""

    def __init__(
        self,
        tensor_path: str,
        time_indices: List[int],
        node_dim: int = 64,
    ):
        self.tensor_path = tensor_path
        self.time_indices = time_indices
        self.node_dim = node_dim
        self.data = np.load(tensor_path)
        self.num_nodes = self.data.shape[1]

    def __len__(self):
        return len(self.time_indices)

    def __getitem__(self, idx):
        t_idx = self.time_indices[idx]
        Y_t = torch.tensor(self.data[t_idx, :, :self.node_dim], dtype=torch.float32)
        adjacency = torch.ones(self.num_nodes, self.num_nodes, dtype=torch.float32)
        return Y_t, adjacency


def train_model(
    train_loader: DataLoader,
    model: ConditionalGraphSDE,
    epochs: int = 5000,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    shadow_decay: float = 0.999,
    device: str = 'cuda',
) -> ConditionalGraphSDE:
    """Training loop with gradient clipping and EMA shadow update mechanism (alpha = 0.999)."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    shadow_params = {name: param.data.clone() for name, param in model.named_parameters()}

    for epoch in range(epochs):
        epoch_loss = 0.0
        for Y_0, adjacency in train_loader:
            Y_0 = Y_0.to(device)
            adjacency = adjacency.to(device)
            C = torch.randn_like(Y_0, device=device)

            loss = model.train_step(Y_0, C, adjacency)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                for name, param in model.named_parameters():
                    shadow_params[name] = (
                        shadow_decay * shadow_params[name] + (1.0 - shadow_decay) * param.data
                    )
            epoch_loss += loss.item()

        scheduler.step()
        if epoch % 500 == 0 and epoch > 0:
            print(f"Epoch {epoch}, Loss: {epoch_loss / len(train_loader):.6f}")

    with torch.no_grad():
        for name, param in model.named_parameters():
            param.data.copy_(shadow_params[name])

    return model
