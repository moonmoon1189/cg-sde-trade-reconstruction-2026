"""
CG-SDE Day-Indexed Conditional Stress-Response Sampling
Reference: Section 2.4 and Appendix C Algorithm 1 of the manuscript
"""

from typing import Optional
import torch
from models import ConditionalGraphSDE, PoincareManifold


def load_model(model_path: str, config: dict) -> ConditionalGraphSDE:
    """Load trained CG-SDE model checkpoint."""
    model = ConditionalGraphSDE(
        node_dim=config['node_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        M=config['M'],
        K=config['K'],
        theta_min=config['theta_min'],
        theta_max=config['theta_max'],
        T=config['T'],
        dropout=config['dropout'],
        leaky_slope=config['leaky_slope'],
    )
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model


def generate_conditional_stress_sample(
    model: ConditionalGraphSDE,
    num_nodes: int = 2464,
    node_dim: int = 64,
    b_i: Optional[torch.Tensor] = None,
    eps_i: Optional[torch.Tensor] = None,
    device: str = 'cuda',
) -> torch.Tensor:
    """Generate one day-indexed conditional stress-response state via Algorithm 1."""
    noise_state = torch.randn(1, num_nodes, node_dim, device=device)
    manifold = PoincareManifold(dim=node_dim)
    noise_state = manifold.clip_to_ball(noise_state)

    condition = torch.randn_like(noise_state)
    adjacency = torch.ones(num_nodes, num_nodes, device=device)

    model.eval()
    with torch.no_grad():
        reconstructed = model.reconstruct(
            Y_T=noise_state,
            C=condition,
            adjacency=adjacency,
            b_i=b_i,
            eps_i=eps_i,
        )

    return reconstructed


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = {
        'node_dim': 64,
        'hidden_dim': 256,
        'num_layers': 4,
        'M': 3,
        'K': 1000,
        'theta_min': 0.1,
        'theta_max': 20.0,
        'T': 1.0,
        'dropout': 0.15,
        'leaky_slope': 0.2,
    }

    model = load_model('cg_sde_model.pt', config).to(device)
    sample_state = generate_conditional_stress_sample(model, device=device)
    print(f"Conditional sample shape: {sample_state.shape}")


if __name__ == '__main__':
    main()
