import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_hierarchical_bayes import (
    preprocess_data,
    exact_conjugate_few_shot_update,
    mahalanobis_distance,
    get_matern_gpr,
    get_monotonic_physics_gbr,
)


def test_conjugate_few_shot_reduces_uncertainty():
    rng = np.random.default_rng(0)
    n_draws, n_test = 400, 10
    mu_fixed_test = np.full((n_test, n_draws), 3.0)
    mu_fixed_cal = np.full((3, n_draws), 3.0)
    y_cal_log = np.array([3.4, 3.5, 3.45])
    sigma = np.full(n_draws, 0.15)
    prior_var = np.full(n_draws, 0.50)

    _, l0, u0, _ = exact_conjugate_few_shot_update(
        mu_fixed_cal[:0], y_cal_log[:0], mu_fixed_test, sigma, prior_var, rng=rng
    )
    _, l3, u3, _ = exact_conjugate_few_shot_update(
        mu_fixed_cal, y_cal_log, mu_fixed_test, sigma, prior_var, rng=rng
    )
    assert np.mean(u3 - l3) < np.mean(u0 - l0)


def test_preprocess_and_baselines():
    rng = np.random.default_rng(1)
    n = 30
    df = pd.DataFrame({
        "Country": ["A"] * 15 + ["B"] * 15,
        "Rock Class": ["Sedimentary"] * n,
        "Rock Type": ["Limestone"] * 15 + ["Sandstone"] * 15,
        "rho_d": rng.uniform(2.2, 2.7, n),
        "Vp": rng.uniform(3000, 5500, n),
        "Is50": rng.uniform(1.5, 6.0, n),
        "sigma_c": rng.uniform(30, 140, n),
        "E": rng.uniform(10, 65, n),
    })
    out, _, _ = preprocess_data(df)
    X = out[["log_E_dyn_GPa", "log_sigma_c", "log_Is50"]].values
    y = np.log(out["E"].values)
    assert mahalanobis_distance(X[:20], X[20:]).shape == (10,)
    assert get_matern_gpr().fit(X[:20], y[:20]).predict(X[20:]).shape == (10,)
    assert get_monotonic_physics_gbr().fit(X[:20], y[:20]).predict(X[20:]).shape == (10,)
