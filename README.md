# Physics-Guided Hierarchical Bayesian Model for Intact Rock Young's Modulus

Code-only repository implementing a **monotonic, physics-guided hierarchical Bayesian model** (PyMC) for predicting intact rock static Young's modulus ($E$) with calibrated uncertainty, variance decomposition, out-of-distribution (OOD) detection, and **exact conditional Normal-Normal conjugate few-shot site calibration**.

![Hierarchical Bayesian Rock Modulus Calibration Demo](docs/demo_figure.png)
*Synthetic demonstration: unseen-site parity with 90% posterior intervals (left) and exact Normal-Normal conjugate RMSE/MPIW contraction as local calibration cores $k$ increase (right).*

## Key Features
- **Monotonic Physics Priors:** `HalfNormal` positive slopes on $\ln E_{\text{dyn}}$, $\ln \sigma_c$, and $\ln I_{s(50)}$ prevent unphysical negative elasticity relationships.
- **Hierarchical Variance Decomposition:** Separates residual lithology variance ($\tau^2$), inter-laboratory/regional variance ($\sigma_{\text{lab}}^2$), and aleatoric noise ($\sigma^2$).
- **Exact Conjugate Few-Shot Site Updating:** Closed-form conditional Normal-Normal posterior updating for new sites/formations ($k = 1, 2, 3, \dots$ local cores), eliminating particle weight degeneracy from naive importance sampling.
- **Expanded Benchmarks:** Compares against **Matérn 5/2 Gaussian Process Regression (GPR)**, **Monotonic Physics-GBR**, Random Forest, XGBoost, CatBoost (with split conformal intervals), Deere-Miller power law, and $k \cdot E_{\text{dyn}}$ scaling.
- **Validation:** Balanced 5-fold CV, Leave-One-Rock-Type-Out (LORTO) extrapolation, prior sensitivity, Mahalanobis OOD distance vs. $\text{MPIW}_{90}$, and reliability curves.

## Usage

```bash
pip install -r requirements.txt
python src/train_hierarchical_bayes.py --train-data path/to/young_module.csv --proof-data path/to/proof.xlsx --fast
```

Run the synthetic unit test (no external dataset required):
```bash
pytest tests/test_smoke.py
```

> **Note:** Raw datasets and unpublished manuscripts are intentionally excluded from this repository.
