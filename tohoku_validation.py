"""
Conditional Historical Shock Consistency Interface: 2011 Tohoku Validation-Year Case
Reference: Section 4.2 (Tables 13-17) of the manuscript

Note: Restricted customs and UN Comtrade records are excluded from redistribution.
Running this file directly executes a self-contained mock smoke test of the metric
and concordance interface; it does not redistribute empirical datasets or run full
2464-node checkpoint inference.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from typing import Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class TohokuConsistencyCheck:
    """Validation-year conditional consistency check interface for the 2011 Tohoku shock input."""

    def __init__(self, num_nodes: int = 64):
        self.wiod_mapping = self._create_sector_mapping()
        self.num_global_nodes = num_nodes
        self.global_adjacency = np.ones((num_nodes, num_nodes), dtype=np.float32)

    def _create_sector_mapping(self) -> pd.DataFrame:
        """Create 56-sector WIOD crosswalk scaffold."""
        sectors = [f'S{i:02d}' for i in range(1, 57)]
        return pd.DataFrame([
            {
                'isic_rev4_code': f'C{10 + i:02d}',
                'wiod_sector': sector,
                'node_index': i,
            }
            for i, sector in enumerate(sectors)
        ])

    def apply_x13_seasonal_adjustment(
        self,
        time_series: np.ndarray,
        period: int = 12,
    ) -> np.ndarray:
        """Simplified seasonal ratio adjustment stub (manuscript uses X-13ARIMA-SEATS)."""
        if len(time_series) < 2 * period:
            return time_series

        seasonal = np.zeros_like(time_series, dtype=np.float64)
        for i in range(period):
            indices = np.arange(i, len(time_series), period)
            if len(indices) > 0:
                seasonal[indices] = np.mean(time_series[indices])

        return time_series / (np.where(np.abs(seasonal) < 1e-8, 1.0, seasonal))

    def map_boehm_estimates_to_wiod(
        self,
        boehm_data: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Map published Boehm et al. (2019) initial sector disruption inputs to WIOD sectors."""
        if boehm_data is None:
            boehm_data = {
                'C26': -24.5,
                'C27': -20.1,
                'C28': -18.7,
                'C29': -15.3,
                'C30': -12.8,
            }

        contraction_map = {}
        for isic_code, contraction in boehm_data.items():
            matching = self.wiod_mapping[self.wiod_mapping['isic_rev4_code'] == isic_code]
            if len(matching) > 0:
                contraction_map[matching.iloc[0]['wiod_sector']] = contraction
        return contraction_map

    def construct_shock_vector(self, contraction_map: Dict[str, float]) -> np.ndarray:
        """Construct day-specific retention vector encoding initial localized disruption magnitudes."""
        retention_vector = np.ones(self.num_global_nodes, dtype=np.float32)
        for sector, contraction in contraction_map.items():
            nodes = self.wiod_mapping[self.wiod_mapping['wiod_sector'] == sector]['node_index'].values
            if len(nodes) > 0:
                retention_vector[nodes] = 1.0 - abs(contraction) / 100.0
        return retention_vector

    def compute_alignment_metrics(
        self,
        conditional_response: np.ndarray,
        reference_series: np.ndarray,
        top_k: int = 50,
    ) -> Dict[str, float]:
        """Compute synthetic-reference alignment and descriptive consistency metrics."""
        resp_flat = conditional_response.flatten()
        ref_flat = reference_series.flatten()

        mae = float(np.mean(np.abs(resp_flat - ref_flat)))
        rmse = float(np.sqrt(np.mean((resp_flat - ref_flat) ** 2)))
        spearman_corr, _ = spearmanr(resp_flat, ref_flat)

        k_eff = min(top_k, len(resp_flat))
        top_k_resp = np.argsort(resp_flat)[-k_eff:]
        top_k_ref = np.argsort(ref_flat)[-k_eff:]
        hit_rate = len(set(top_k_resp) & set(top_k_ref)) / k_eff

        return {
            'mae': mae,
            'rmse': rmse,
            'spearman_corr': float(spearman_corr),
            'top_k_hit_rate': float(hit_rate),
        }

    def run_interface_smoke_test(self, seed: int = 42) -> Dict[str, float]:
        """Execute a self-contained mock smoke test of the consistency metric interface."""
        rng = np.random.default_rng(seed)
        mock_customs = rng.uniform(0.8, 1.2, size=180)
        _ = self.apply_x13_seasonal_adjustment(mock_customs)

        contraction_map = self.map_boehm_estimates_to_wiod()
        shock_retention = self.construct_shock_vector(contraction_map)

        mock_conditional_response = shock_retention + rng.normal(0.0, 0.04, size=self.num_global_nodes)
        mock_reference = shock_retention

        return self.compute_alignment_metrics(
            conditional_response=mock_conditional_response,
            reference_series=mock_reference,
            top_k=50,
        )


def main():
    checker = TohokuConsistencyCheck()
    results = checker.run_interface_smoke_test()
    print("Interface Smoke Test - 2011 Tohoku Validation-Year Consistency Check (Mock Stub Data)")
    print(f"MAE: {results['mae']:.4f}")
    print(f"RMSE: {results['rmse']:.4f}")
    print(f"Spearman Rank Correlation: {results['spearman_corr']:.4f}")
    print(f"Top-50 Hub Contraction Hit Rate: {results['top_k_hit_rate']:.1%}")
    return results


if __name__ == '__main__':
    main()
