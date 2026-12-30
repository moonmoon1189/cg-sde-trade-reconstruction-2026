# cg-sde-trade-reconstruction-2026

Conditional Diffusion Stress Testing of Global Trade Disturbances in a Synthetic High-Frequency Proxy Network

## Research Scope

This repository provides the model architecture, training configuration, day-indexed conditional sampling routine, and validation-year consistency interface accompanying the manuscript. All model evaluations operate within a nominal trade flow preserving synthetic high-frequency proxy network constructed from annual WIOD 2016 tables and monthly IMF Direction of Trade Statistics and UN Comtrade anchors.

- The framework performs **synthetic-reference reconstruction alignment** and **model-internal conditional stress testing** across day-indexed condition matrices without reconstructing observed daily global trade disturbance paths.
- Consecutive economic days are sampled independently from day-indexed condition matrices without a cross-day state-transition equation, yielding model-generated day-indexed conditional stress responses rather than causal dynamic propagation trajectories.
- Historical evaluations for the 2011 Tohoku earthquake and 2011 Thailand flood fall inside the 2011 validation year and serve as descriptive conditional historical consistency checks rather than independent external validation.
- Daily interpolated tensor files are not redistributed because UN Comtrade terms restrict re-dissemination of product-level records; Appendix C of the manuscript documents the complete preprocessing workflow from public WIOD tables and licensed anchor series.

## Repository Contents

| File | Description |
| :--- | :--- |
| `models.py` | Poincaré hyperbolic manifold utilities, multi-order spatial attention `ScoreGNN`, forward variance-preserving SDE, and inverse Euler-Maruyama solver with conformal score rescaling, exponential-map retraction, and ambient-coordinate Dykstra flow projection |
| `training_config.yaml` | Training, validation (`2011`), and synthetic test (`2012-2014`) partition configuration alongside solver, projection, and optimization hyperparameters |
| `train.py` | Training entry point (`4015` daily synthetic snapshots from `2000-2010`, AdamW, cosine annealing, shadow EMA `0.999`, seed `42`) |
| `sample.py` | Day-indexed conditional stress-response sampling interface corresponding to Section 2.4 and Appendix C Algorithm 1 |
| `tohoku_validation.py` | Interface and smoke-test stub for the 2011 Tohoku validation-year conditional historical shock alignment |
| `checkpoint_validation.json` | Summary record of manuscript benchmark, ablation, uncertainty, and validation-year alignment metrics |
| `hs_isic_wiod_mapping.xlsx` | Harmonized System to ISIC Rev.4 to WIOD 56-sector concordance workbook |
| `requirements.txt` | Python package dependencies (`PyTorch >= 2.0.0`, `NumPy`, `SciPy`, `pandas`, `statsmodels`, `PyYAML`, etc.) |
