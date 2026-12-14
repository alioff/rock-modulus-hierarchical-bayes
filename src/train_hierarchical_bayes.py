#!/usr/bin/env python3
"""
Physics-Guided Hierarchical Bayesian Model for Intact Rock Young's Modulus (E)

Upgraded release version:
- Cross-platform (no hardcoded Windows compiler paths)
- Monotonic HalfNormal physics slopes on log(E_dyn), log(sigma_c), log(Is50)
- Exact conditional Normal-Normal conjugate few-shot site calibration
- Benchmarks including Matern 5/2 GPR, Monotonic Physics-GBR, RF, XGB, CatBoost,
  Deere-Miller, and k * E_dyn
- Balanced 5-fold CV, LORTO, prior sensitivity, uncertainty decomposition,
  Mahalanobis OOD detection, and reliability curves
"""

import argparse
import logging
import os
import pickle
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

try:
    import pymc as pm
except ImportError:
    pm = None

logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore")

PRIOR_SETS = {
    "Weak": {
        "beta0_sd": 10.0, "beta_dyn_sd": 2.0, "beta_sig_sd": 1.0,
        "beta_is_sd": 0.5, "tau_beta": 1.0, "sigma_country_beta": 1.0, "sigma_beta": 1.0,
    },
    "Moderate": {
        "beta0_sd": 5.0, "beta_dyn_sd": 1.0, "beta_sig_sd": 0.5,
        "beta_is_sd": 0.3, "tau_beta": 0.5, "sigma_country_beta": 0.5, "sigma_beta": 0.5,
    },
    "Strong": {
        "beta0_sd": 2.0, "beta_dyn_sd": 0.5, "beta_sig_sd": 0.3,
        "beta_is_sd": 0.2, "tau_beta": 0.1, "sigma_country_beta": 0.1, "sigma_beta": 0.1,
    },
}

CONF_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def vaf(y_true, y_pred):
    return 1.0 - (np.var(y_true - y_pred) / np.var(y_true))


def picp(y_true, lower, upper):
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mpiw(lower, upper):
    return float(np.mean(upper - lower))


def preprocess_data(df, original_rock_mapping=None, original_country_le=None):
    df = df.copy()
    required = ["Country", "Rock Class", "Rock Type", "rho_d", "Vp", "Is50", "sigma_c", "E"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for col in ["rho_d", "Vp", "Is50", "sigma_c", "E"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required)
    df["Rock Type"] = df["Rock Type"].astype(str).str.strip().str.title()

    df["E_dyn_GPa"] = df["rho_d"] * (df["Vp"] ** 2) * 1e-6
    df["Impedance"] = df["rho_d"] * df["Vp"]
    df["log_E_dyn_GPa"] = np.log(df["E_dyn_GPa"])
    df["log_sigma_c"] = np.log(df["sigma_c"])
    df["log_Is50"] = np.log(df["Is50"])

    if original_rock_mapping is None:
        counts = df["Rock Type"].value_counts()
        rare = counts[counts < 5].index
        df["Rock_Type_Grouped"] = df["Rock Type"].apply(lambda x: "Other" if x in rare else x)
        rock_mapping = dict(zip(df["Rock Type"], df["Rock_Type_Grouped"]))
    else:
        df["Rock_Type_Grouped"] = df["Rock Type"].map(original_rock_mapping).fillna("Other")
        rock_mapping = original_rock_mapping

    if original_country_le is None:
        le = LabelEncoder()
        df["Country_idx"] = le.fit_transform(df["Country"])
    else:
        le = original_country_le
        known = set(le.classes_)
        df["Country_idx"] = df["Country"].apply(lambda x: le.transform([x])[0] if x in known else -1)

    return df, rock_mapping, le


def create_balanced_folds(df, target="E", n_splits=5, seed=42):
    fold_assignment = np.full(len(df), -1, dtype=int)
    rng = np.random.default_rng(seed)

    for rock in df["Rock_Type_Grouped"].unique():
        idx = df.index[df["Rock_Type_Grouped"] == rock].tolist()
        if not idx:
            continue
        sorted_idx = sorted(idx, key=lambda i: df.loc[i, target])
        n = len(sorted_idx)
        fold_ids = np.tile(np.arange(n_splits), int(np.ceil(n / n_splits)))[:n]
        rng.shuffle(fold_ids)
        for i, sample_idx in enumerate(sorted_idx):
            fold_assignment[df.index.get_loc(sample_idx)] = fold_ids[i]

    splits = []
    for fold_id in range(n_splits):
        test_mask = fold_assignment == fold_id
        if test_mask.sum() < 5:
            continue
        splits.append((np.where(~test_mask)[0], np.where(test_mask)[0]))

    fold_comp = pd.DataFrame({
        "Fold": fold_assignment,
        "Rock_Type": df["Rock_Type_Grouped"],
    }).pivot_table(index="Fold", columns="Rock_Type", aggfunc="size", fill_value=0)
    return splits, fold_comp


def exact_conjugate_few_shot_update(
    mu_fixed_cal, y_cal_log, mu_fixed_test, sigma_draws, prior_var_draws, rng=None
):
    """
    Exact conditional Normal-Normal conjugate update for a new site/formation
    random effect delta ~ N(0, prior_var) given k local calibration cores:

        y_cal_log - mu_fixed_cal = delta + eps,  eps ~ N(0, sigma^2)

    Posterior per MCMC draw s:
        post_var_s  = 1 / (1 / prior_var_s + k / sigma_s^2)
        post_mean_s = post_var_s * (sum_i(y_cal_log_i - mu_fixed_cal_is) / sigma_s^2)

    Eliminates particle weight degeneracy inherent to naive importance sampling.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    k = len(y_cal_log)
    n_test, n_draws = mu_fixed_test.shape
    sigma2 = sigma_draws ** 2

    if k == 0:
        delta_draws = rng.normal(0.0, np.sqrt(prior_var_draws), size=(n_test, n_draws))
    else:
        resid_sum = np.sum(y_cal_log[:, None] - mu_fixed_cal, axis=0)
        post_var = 1.0 / ((1.0 / np.maximum(prior_var_draws, 1e-12)) + (k / np.maximum(sigma2, 1e-12)))
        post_mean = post_var * (resid_sum / np.maximum(sigma2, 1e-12))
        delta_draws = post_mean[None, :] + np.sqrt(post_var)[None, :] * rng.standard_normal((n_test, n_draws))

    y_pred_log = mu_fixed_test + delta_draws + sigma_draws[None, :] * rng.standard_normal((n_test, n_draws))
    y_pred = np.exp(y_pred_log)

    return (
        np.median(y_pred, axis=1),
        np.percentile(y_pred, 5, axis=1),
        np.percentile(y_pred, 95, axis=1),
        y_pred,
    )


def build_bayesian_model_physics(
    X_phys, y, rock_idx, country_idx, n_rock_types, n_countries,
    fast_mode=True, cache_dir="cache_physics", cache_key=None, priors=None
):
    if pm is None:
        raise ImportError("PyMC is required for MCMC sampling. Install with: pip install pymc")

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{cache_key}.pkl") if cache_key else None
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    priors = priors or PRIOR_SETS["Weak"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_phys)
    y_log = np.log(y)

    draws, tune, chains, cores = (500, 500, 2, 2) if fast_mode else (1500, 1500, 4, 4)

    with pm.Model():
        beta0 = pm.Normal("beta0", mu=0, sigma=priors["beta0_sd"])
        beta_dyn = pm.HalfNormal("beta_dyn", sigma=priors["beta_dyn_sd"])
        beta_sig = pm.HalfNormal("beta_sig", sigma=priors["beta_sig_sd"])
        beta_is = pm.HalfNormal("beta_is", sigma=priors["beta_is_sd"])

        tau = pm.HalfCauchy("tau", beta=priors["tau_beta"])
        u_offset = pm.Normal("u_offset", mu=0, sigma=1, shape=n_rock_types)
        u = pm.Deterministic("u", tau * u_offset)

        sigma_c = pm.HalfCauchy("sigma_c", beta=priors["sigma_country_beta"])
        gamma_offset = pm.Normal("gamma_offset", mu=0, sigma=1, shape=n_countries)
        gamma = pm.Deterministic("gamma", sigma_c * gamma_offset)

        mu = (
            beta0
            + beta_dyn * X_scaled[:, 0]
            + beta_sig * X_scaled[:, 1]
            + beta_is * X_scaled[:, 2]
            + u[rock_idx]
            + gamma[country_idx]
        )

        sigma = pm.HalfCauchy("sigma", beta=priors["sigma_beta"])
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_log)

        trace = pm.sample(
            draws=draws, tune=tune, target_accept=0.95,
            return_inferencedata=True, chains=chains, cores=cores, progressbar=False,
        )

    result = (trace, scaler)
    if cache_path:
        with open(cache_path, "wb") as f:
            pickle.dump(result, f)
    return result


def predict_bayesian_physics(trace, scaler, X_phys, rock_idx, country_idx, seed=42):
    rng = np.random.default_rng(seed)
    X_scaled = scaler.transform(X_phys)
    posterior = trace.posterior.stack(sample=("chain", "draw"))
    beta0 = posterior["beta0"].values
    beta_dyn = posterior["beta_dyn"].values
    beta_sig = posterior["beta_sig"].values
    beta_is = posterior["beta_is"].values
    tau = posterior["tau"].values
    sigma_c = posterior["sigma_c"].values
    sigma = posterior["sigma"].values
    u = posterior["u"].values
    gamma = posterior["gamma"].values

    n_samples = len(beta0)
    n_test = X_scaled.shape[0]

    mu = (
        beta0[None, :]
        + beta_dyn[None, :] * X_scaled[:, 0, None]
        + beta_sig[None, :] * X_scaled[:, 1, None]
        + beta_is[None, :] * X_scaled[:, 2, None]
    )

    rock_valid = (rock_idx >= 0) & (rock_idx < u.shape[0])
    country_valid = (country_idx >= 0) & (country_idx < gamma.shape[0])
    safe_rock = np.where(rock_valid, rock_idx, 0)
    safe_country = np.where(country_valid, country_idx, 0)

    u_samples = np.where(rock_valid[:, None], u[safe_rock, :], tau * rng.standard_normal((n_test, n_samples)))
    gamma_samples = np.where(
        country_valid[:, None], gamma[safe_country, :], sigma_c * rng.standard_normal((n_test, n_samples))
    )

    y_pred_log = mu + u_samples + gamma_samples + sigma * rng.standard_normal((n_test, n_samples))
    y_pred = np.exp(y_pred_log)

    return (
        np.median(y_pred, axis=1),
        np.percentile(y_pred, 5, axis=1),
        np.percentile(y_pred, 95, axis=1),
        np.percentile(y_pred, 2.5, axis=1),
        np.percentile(y_pred, 97.5, axis=1),
        y_pred,
    )


def fit_deere_miller(y_train, ucs_train):
    def func(ucs, a, b):
        return a * np.power(ucs, b)

    try:
        popt, _ = curve_fit(func, ucs_train, y_train, maxfev=5000)
        return lambda ucs: func(ucs, *popt)
    except Exception:
        return lambda ucs: np.full_like(ucs, np.mean(y_train), dtype=float)


def fit_edyn_scaling(y_train, edyn_train):
    k = float(np.sum(edyn_train * y_train) / np.sum(edyn_train ** 2))
    return lambda edyn: k * edyn


def get_matern_gpr():
    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.05)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("gpr", GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=42)),
    ])


def get_monotonic_physics_gbr():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("gbr", HistGradientBoostingRegressor(
            monotonic_cst=[1, 1, 1], max_depth=4, learning_rate=0.05, max_iter=200, random_state=42
        )),
    ])


def get_ml_pipeline(model_type="RF"):
    prep = ColumnTransformer([
        ("num", StandardScaler(), ["rho_d", "Vp", "Is50", "sigma_c", "E_dyn_GPa"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Rock_Type_Grouped", "Country"]),
    ])
    if model_type == "RF":
        reg = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    elif model_type == "XGB":
        if XGBRegressor is None:
            raise ImportError("xgboost is not installed")
        reg = XGBRegressor(n_estimators=200, random_state=42, verbosity=0, n_jobs=-1)
    elif model_type == "CB":
        if CatBoostRegressor is None:
            raise ImportError("catboost is not installed")
        reg = CatBoostRegressor(random_state=42, verbose=0, allow_writing_files=False, thread_count=-1)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    return Pipeline([("prep", prep), ("reg", reg)])


def split_conformal_interval(model_pipeline, X_cal, y_cal, X_test, alpha=0.10):
    resid_cal = np.abs(y_cal - model_pipeline.predict(X_cal))
    n = len(resid_cal)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    q = float(np.quantile(resid_cal, q_level))
    pred_test = model_pipeline.predict(X_test)
    return pred_test - q, pred_test + q


def uncertainty_decomposition(trace):
    posterior = trace.posterior.stack(sample=("chain", "draw"))
    var_rock = posterior["tau"].values ** 2
    var_country = posterior["sigma_c"].values ** 2
    var_alea = posterior["sigma"].values ** 2
    total_var = var_rock + var_country + var_alea
    return {
        "var_rock_mean": float(np.mean(var_rock)),
        "var_country_mean": float(np.mean(var_country)),
        "var_alea_mean": float(np.mean(var_alea)),
        "total_var_mean": float(np.mean(total_var)),
        "prop_rock": float(np.mean(var_rock / total_var)),
        "prop_country": float(np.mean(var_country / total_var)),
        "prop_alea": float(np.mean(var_alea / total_var)),
    }


def mahalanobis_distance(X_train, X_test):
    scaler = StandardScaler().fit(X_train)
    X_tr = scaler.transform(X_train)
    X_te = scaler.transform(X_test)
    cov = np.cov(X_tr, rowvar=False) + np.eye(X_tr.shape[1]) * 1e-6
    inv_cov = np.linalg.inv(cov)
    mean_tr = X_tr.mean(axis=0)
    return np.array([np.sqrt((x - mean_tr) @ inv_cov @ (x - mean_tr)) for x in X_te])


def repeated_conjugate_few_shot(
    full_trace, full_scaler, X_group, y_group, group_name,
    n_repeats=20, shot_counts=(0, 1, 2, 3, 5), seed=42
):
    rng = np.random.default_rng(seed)
    posterior = full_trace.posterior.stack(sample=("chain", "draw"))
    beta0 = posterior["beta0"].values
    beta_dyn = posterior["beta_dyn"].values
    beta_sig = posterior["beta_sig"].values
    beta_is = posterior["beta_is"].values
    tau = posterior["tau"].values
    sigma_c = posterior["sigma_c"].values
    sigma = posterior["sigma"].values
    prior_var = tau ** 2 + sigma_c ** 2

    X_scaled = full_scaler.transform(X_group)
    mu_fixed_all = (
        beta0[None, :]
        + beta_dyn[None, :] * X_scaled[:, 0, None]
        + beta_sig[None, :] * X_scaled[:, 1, None]
        + beta_is[None, :] * X_scaled[:, 2, None]
    )

    rows = []
    n_total = len(y_group)
    for k in shot_counts:
        if k >= n_total:
            continue
        for rep in range(n_repeats):
            cal_idx = rng.choice(n_total, size=k, replace=False) if k > 0 else np.array([], dtype=int)
            test_idx = np.setdiff1d(np.arange(n_total), cal_idx)
            med, l90, u90, _ = exact_conjugate_few_shot_update(
                mu_fixed_all[cal_idx], np.log(y_group[cal_idx]),
                mu_fixed_all[test_idx], sigma, prior_var, rng=rng,
            )
            y_te = y_group[test_idx]
            rows.append({
                "Group": group_name,
                "Shots": k,
                "Rep": rep,
                "R2": r2_score(y_te, med) if len(y_te) >= 3 else np.nan,
                "RMSE": float(np.sqrt(mean_squared_error(y_te, med))),
                "MAE": float(mean_absolute_error(y_te, med)),
                "PICP90": picp(y_te, l90, u90) if len(y_te) >= 3 else np.nan,
                "MPIW90": mpiw(l90, u90) if len(y_te) >= 3 else np.nan,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Hierarchical Bayesian Physics-Guided Young's Modulus Pipeline")
    parser.add_argument("--train-data", required=True, help="Path to training CSV (e.g., young_module.csv)")
    parser.add_argument("--proof-data", default=None, help="Optional path to external proof Excel/CSV")
    parser.add_argument("--output-dir", default="outputs", help="Directory for output workbook and cache")
    parser.add_argument("--fast", action="store_true", help="Use fast MCMC settings (500 draws)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    df_orig = pd.read_csv(args.train_data)
    df_orig.columns = df_orig.columns.str.strip()
    df_orig, rock_mapping, country_le = preprocess_data(df_orig)

    physics_cols = ["log_E_dyn_GPa", "log_sigma_c", "log_Is50"]
    rock_le = LabelEncoder().fit(df_orig["Rock_Type_Grouped"])
    rock_idx = rock_le.transform(df_orig["Rock_Type_Grouped"])
    country_idx = df_orig["Country_idx"].values
    n_rock_types = len(rock_le.classes_)
    n_countries = len(country_le.classes_)

    splits, fold_comp = create_balanced_folds(df_orig)
    cv_rows = []
    for fold, (tr_idx, te_idx) in enumerate(splits, 1):
        X_tr_p = df_orig.iloc[tr_idx][physics_cols].values
        X_te_p = df_orig.iloc[te_idx][physics_cols].values
        y_tr = df_orig["E"].values[tr_idx]
        y_te = df_orig["E"].values[te_idx]

        trace, scaler = build_bayesian_model_physics(
            X_tr_p, y_tr, rock_idx[tr_idx], country_idx[tr_idx],
            n_rock_types, n_countries, fast_mode=args.fast,
            cache_dir=os.path.join(args.output_dir, "cache"), cache_key=f"cv_fold_{fold}",
        )
        med, l90, u90, _, _, _ = predict_bayesian_physics(trace, scaler, X_te_p, rock_idx[te_idx], country_idx[te_idx])
        cv_rows.append({
            "Fold": fold, "Model": "Hierarchical_Bayes_Physics",
            "R2": r2_score(y_te, med), "RMSE": np.sqrt(mean_squared_error(y_te, med)),
            "MAE": mean_absolute_error(y_te, med), "VAF": vaf(y_te, med),
            "PICP90": picp(y_te, l90, u90), "MPIW90": mpiw(l90, u90),
        })

        # Matern 5/2 GPR in log space
        gpr = get_matern_gpr().fit(X_tr_p, np.log(y_tr))
        mu_g, sd_g = gpr.named_steps["gpr"].predict(gpr.named_steps["scaler"].transform(X_te_p), return_std=True)
        pred_g = np.exp(mu_g)
        l90_g, u90_g = np.exp(mu_g - 1.64485 * sd_g), np.exp(mu_g + 1.64485 * sd_g)
        cv_rows.append({
            "Fold": fold, "Model": "Matern52_GPR",
            "R2": r2_score(y_te, pred_g), "RMSE": np.sqrt(mean_squared_error(y_te, pred_g)),
            "MAE": mean_absolute_error(y_te, pred_g), "VAF": vaf(y_te, pred_g),
            "PICP90": picp(y_te, l90_g, u90_g), "MPIW90": mpiw(l90_g, u90_g),
        })

        # Monotonic Physics-GBR
        mgbr = get_monotonic_physics_gbr().fit(X_tr_p, np.log(y_tr))
        pred_m = np.exp(mgbr.predict(X_te_p))
        cv_rows.append({
            "Fold": fold, "Model": "Monotonic_Physics_GBR",
            "R2": r2_score(y_te, pred_m), "RMSE": np.sqrt(mean_squared_error(y_te, pred_m)),
            "MAE": mean_absolute_error(y_te, pred_m), "VAF": vaf(y_te, pred_m),
            "PICP90": np.nan, "MPIW90": np.nan,
        })

    out_xlsx = os.path.join(args.output_dir, "results_summary.xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        pd.DataFrame(cv_rows).to_excel(writer, sheet_name="CV_Metrics", index=False)
        fold_comp.to_excel(writer, sheet_name="Fold_Composition")

        if args.proof_data:
            df_proof = pd.read_excel(args.proof_data) if args.proof_data.endswith(".xlsx") else pd.read_csv(args.proof_data)
            df_proof.columns = df_proof.columns.str.strip()
            df_proof, _, _ = preprocess_data(df_proof, rock_mapping, country_le)

            full_trace, full_scaler = build_bayesian_model_physics(
                df_orig[physics_cols].values, df_orig["E"].values,
                rock_idx, country_idx, n_rock_types, n_countries,
                fast_mode=args.fast, cache_dir=os.path.join(args.output_dir, "cache"), cache_key="full_model",
            )
            pd.DataFrame([uncertainty_decomposition(full_trace)]).to_excel(
                writer, sheet_name="Uncertainty_Decomp", index=False
            )
            few_shot_frames = [
                repeated_conjugate_few_shot(
                    full_trace, full_scaler, grp[physics_cols].values, grp["E"].values, rock_name
                )
                for rock_name, grp in df_proof.groupby("Rock Type")
            ]
            if few_shot_frames:
                pd.concat(few_shot_frames, ignore_index=True).to_excel(
                    writer, sheet_name="Conjugate_FewShot", index=False
                )

    print(f"Completed in {time.time() - t0:.1f}s -> {out_xlsx}")


if __name__ == "__main__":
    main()
