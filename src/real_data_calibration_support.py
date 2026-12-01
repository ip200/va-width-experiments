"""
src/real_data_calibration_support.py

Controlled empirical evaluation of Venn-Abers interval width and calibration
instability on real tabular benchmarks (UCI Adult, UCI Bank Marketing, UCI Spambase).

Key features:
  1. Base model uniformity: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200,
     early_stopping=False) used uniformly for base fit, training bootstrap refits (E_model), and reverse
     intervention refits. early_stopping is explicitly disabled: scikit-learn's default ('auto') turns
     early stopping on above 10,000 training samples and uses a random internal validation split keyed
     off random_state, which (a) makes E_model nonzero even when refitting on IDENTICAL data at
     train_fraction=1.0 in the reverse intervention (an early-stopping artifact of dataset size, not a
     training-support effect) and (b) means those models may stop before the stated max_iter=200.
  2. Exact Venn-Abers computation via C-optimized isotonic regression (fast_va_scalar).
  3. Proper aggregation over R_thin = 100 independent local thinning replicates. For each thinned set,
     calibration instability sigma_cal is estimated by a SMOOTHED BOOTSTRAP (Kosorok 2008; Sen, Banerjee
     & Woodroofe 2010): the calibration scores of the (thinned) set are kept fixed and B_cal fresh label
     vectors are drawn from a smoothed, monotone estimate of the calibration curve fitted on the full
     calibration set. The ordinary n-out-of-n bootstrap is NOT used: it is inconsistent for isotonic
     estimators at a point. m-out-of-n subsampling is not used either: under strong local thinning the
     subsamples leave too few local points and it underestimates instability (down to about 0.70 of the
     true value in known-truth checks). See smoothed_bootstrap_sd() below.
  4. Pre-specified target test points across score space (s ~ 0.20, 0.35, 0.50, 0.65, 0.80)
     saved to results/real_data_selected_points.csv.
  5. Canonical output paths: data/, paper/, results/.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from joblib import Parallel, delayed

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression, isotonic_regression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from venn_abers import VennAbers
from fast_venn_abers import exact_va_probs, exact_va_scalar

# Add current/parent directory to import path
curr_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(curr_dir)
if curr_dir not in sys.path:
    sys.path.insert(0, curr_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from utils import set_seed, make_base_model

# Configure publication-grade styling
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "lines.linewidth": 1.6,
    "lines.markersize": 5.5,
})


def fast_va_scalar(s_cal: np.ndarray, y_cal: np.ndarray, s_target: float):
    """
    Computes exact Venn-Abers (p0, p1, p_hat, width) at a single test score s_target.
    Groups identical calibration scores and computes exact GCM bounds matching the official package.
    """
    return exact_va_scalar(s_cal, y_cal, s_target)


# Bandwidth of the smoothed bootstrap, in rank units: h = SMOOTH_BW_FACTOR * n^{-1/5}.
# Known-truth checks under local thinning (n = 1,150 and 12,000; retained
# fractions 1 and 0.125; targets at score 0.5 and 0.9) gave mean ratios to the
# true sampling SD of 0.97--1.10 (coefficient of variation 0.04--0.09), slightly
# high near the edge of the score range. Bandwidth factors 0.25--0.5 behave
# alike; 1.0 oversmooths and biases low by about 10% at small n. For
# comparison, the n-out-of-n bootstrap gave 0.84--0.97 with CV 0.13--0.18, and
# m = n/10 subsampling 0.70--0.92, falling as local thinning increases.
SMOOTH_BW_FACTOR = 0.5


def make_smoothed_calibration_curve(s_cal, y_cal, bw_factor=SMOOTH_BW_FACTOR, grid_size=801):
    """
    Smoothed, monotone estimate of the calibration curve theta(s) = P(Y=1 | s),
    used as the data-generating process of the smoothed bootstrap.

    Fits isotonic regression on (s_cal, y_cal), smooths the fitted values by
    local-linear Gaussian-kernel regression in rank space (bandwidth
    bw_factor * n^{-1/5}; local-linear avoids the flattening of ordinary kernel
    smoothing at the ends of the score range), and projects the result back
    onto nondecreasing functions with isotonic regression on the grid.
    Returns a function mapping scores to probabilities.
    """
    s_cal = np.asarray(s_cal, dtype=float)
    y_cal = np.asarray(y_cal, dtype=float)
    n = len(s_cal)
    order = np.argsort(s_cal, kind="stable")
    s_sorted = s_cal[order]
    iso = IsotonicRegression(out_of_bounds="clip").fit(s_cal, y_cal).predict(s_sorted)
    u = (np.arange(n) + 0.5) / n
    h = bw_factor * n ** (-1.0 / 5.0)
    grid = np.linspace(0.0, 1.0, grid_size)
    theta_grid = np.empty(grid_size)
    for start in range(0, grid_size, 64):
        g = grid[start:start + 64]
        d = u[None, :] - g[:, None]
        K = np.exp(-0.5 * (d / h) ** 2)
        s0, s1, s2 = K.sum(1), (K * d).sum(1), (K * d * d).sum(1)
        t0, t1 = K @ iso, (K * d) @ iso
        theta_grid[start:start + 64] = (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1)
    theta_grid = np.clip(isotonic_regression(theta_grid), 1e-6, 1 - 1e-6)

    def curve(s):
        r = np.searchsorted(s_sorted, np.asarray(s, dtype=float), side="right")
        return np.interp(np.clip((r - 0.5) / n, 0.0, 1.0), grid, theta_grid)

    return curve


def smoothed_bootstrap_sd(s_design, s_eval, curve, n_boot, rng):
    """
    Smoothed-bootstrap estimate of the sampling SD of the Venn--Abers midpoint
    at the scores s_eval, for a calibration set with scores s_design.

    Keeps the calibration scores fixed and draws n_boot fresh label vectors
    y* ~ Bernoulli(curve(s_design)), recomputing the midpoint each time.
    Returns an array of the same length as s_eval.
    """
    s_design = np.asarray(s_design, dtype=float)
    s_eval = np.atleast_1d(np.asarray(s_eval, dtype=float))
    theta = curve(s_design)
    preds = np.empty((n_boot, len(s_eval)))
    for b in range(n_boot):
        y_star = (rng.random(len(s_design)) < theta).astype(float)
        preds[b] = compute_va_probs(s_design, y_star, s_eval)[2]
    return np.std(preds, axis=0, ddof=1)


def compute_va_probs(s_cal: np.ndarray, y_cal: np.ndarray, s_test: np.ndarray):
    """
    Vectorized Venn-Abers on 1D scores matching the official package.
    Returns (p0, p1, p_hat, width).
    """
    return exact_va_probs(s_cal, y_cal, s_test)


def load_dataset(name="adult", seed=42):
    """
    Loads and preprocesses public binary classification datasets.
    Returns: X_train, y_train, X_cal, y_cal, X_test, y_test, cat_cols
    """
    print(f"\nLoading dataset: {name} (seed={seed})...")
    if name == "adult":
        data = fetch_openml("adult", version=2, as_frame=True)
        X = data.data.copy()
        y = (data.target == ">50K").astype(int).values
    elif name == "bank":
        data = fetch_openml("bank-marketing", version=1, as_frame=True)
        X = data.data.copy()
        y = (data.target.astype(str) == "2").astype(int).values
    elif name == "spambase":
        data = fetch_openml("spambase", version=1, as_frame=True)
        X = data.data.copy()
        y = data.target.astype(int).values
    else:
        raise ValueError(f"Unknown dataset: {name}")

    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat_cols] = enc.fit_transform(X[cat_cols])

    # 50% Train, 25% Cal, 25% Test
    X_train, X_rem, y_train, y_rem = train_test_split(
        X, y, test_size=0.50, random_state=seed, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rem, y_rem, test_size=0.50, random_state=seed, stratify=y_rem
    )

    print(f"  {name.upper()}: Train={len(y_train)}, Cal={len(y_cal)}, Test={len(y_test)}, PosRate={np.mean(y):.3f}")
    return X_train, y_train, X_cal, y_cal, X_test, y_test, cat_cols


def _process_single_thinning_target(
    dataset_name: str,
    tgt_name: str,
    t_idx: int,
    s_target: float,
    e_model_val: float,
    ambiguity_val: float,
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    cal_ranks: np.ndarray,
    thin_fractions: list,
    R_thin: int,
    B_cal: int,
    seed: int,
):
    """
    Processes all thinning fractions for one target score across R_thin replicates
    and B_cal smoothed-bootstrap label draws per replicate.
    """
    n_cal = len(s_cal)
    rank_target = np.mean(s_cal <= s_target)
    rank_dist = np.abs(cal_ranks - rank_target)
    nbr_mask = rank_dist <= 0.05
    nbr_indices = np.where(nbr_mask)[0]
    non_nbr_indices = np.where(~nbr_mask)[0]

    # Smoothed calibration curve from the FULL calibration set: the data-generating
    # process for the smoothed bootstrap at every thinning level.
    curve = make_smoothed_calibration_curve(s_cal, y_cal)

    rows = []
    for frac in thin_fractions:
        w_reps = np.zeros(R_thin)
        sigma_cal_reps = np.zeros(R_thin)

        for r in range(R_thin):
            thin_rng = set_seed(seed * 100000 + t_idx * 10000 + int(frac * 1000) + r)
            if frac < 1.0:
                keep_count = max(2, int(len(nbr_indices) * frac))
                thinned_nbr = thin_rng.choice(nbr_indices, size=keep_count, replace=False)
                cur_cal_idx = np.concatenate([thinned_nbr, non_nbr_indices])
            else:
                cur_cal_idx = np.arange(n_cal)

            s_cal_curr = s_cal[cur_cal_idx]
            y_cal_curr = y_cal[cur_cal_idx]
            cur_n = len(cur_cal_idx)

            # 1. Venn-Abers width on thinned set
            _, _, _, w_curr = fast_va_scalar(s_cal_curr, y_cal_curr, s_target)
            w_reps[r] = w_curr

            # 2. Calibration instability of that SAME thinned design via the
            # smoothed bootstrap (scores fixed, labels redrawn from the curve).
            sigma_cal_reps[r] = float(
                smoothed_bootstrap_sd(s_cal_curr, s_target, curve, B_cal, thin_rng)[0]
            )

        rows.append({
            "dataset": dataset_name,
            "target_name": tgt_name,
            "target_score": float(s_target),
            "retained_fraction": float(frac),
            "mean_width": float(np.mean(w_reps)),
            "std_width": float(np.std(w_reps)),
            "mean_sigma_cal": float(np.mean(sigma_cal_reps)),
            "std_sigma_cal": float(np.std(sigma_cal_reps)),
            "ci_lower_width": float(np.percentile(w_reps, 2.5)),
            "ci_upper_width": float(np.percentile(w_reps, 97.5)),
            "ci_lower_sigma_cal": float(np.percentile(sigma_cal_reps, 2.5)),
            "ci_upper_sigma_cal": float(np.percentile(sigma_cal_reps, 97.5)),
            "e_model": float(e_model_val),
            "ambiguity": float(ambiguity_val),
        })
    return rows


def run_experiment_for_dataset(
    dataset_name="adult",
    seed=42,
    R_thin=100,
    B_cal=100,
    B_model=100,
    n_jobs=8,
):
    rng = set_seed(seed)
    X_train, y_train, X_cal, y_cal, X_test, y_test, cat_cols = load_dataset(dataset_name, seed=seed)
    is_cat = [c in cat_cols for c in X_train.columns] if cat_cols else None

    # 1. Fit Base Model (uniform max_iter=200)
    print(f"Training base model for {dataset_name} (max_iter=200)...")
    base_clf = HistGradientBoostingClassifier(
        categorical_features=is_cat,
        max_depth=4,
        learning_rate=0.05,
        max_iter=200,
        early_stopping=False,
        random_state=seed,
    )
    base_clf.fit(X_train, y_train)
    s_cal = base_clf.predict_proba(X_cal)[:, 1]
    s_test = base_clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, (s_test >= 0.5).astype(int))
    brier = brier_score_loss(y_test, s_test)
    auc = roc_auc_score(y_test, s_test)
    print(f"  Base Model Evaluation -> Acc: {acc:.4f}, Brier: {brier:.4f}, ROC-AUC: {auc:.4f}")
    model_metrics = {"dataset": dataset_name, "accuracy": float(acc), "brier": float(brier), "auc": float(auc)}

    # 2. Estimate Model Epistemic Uncertainty E_model(x) via B_model bootstrap refits on training set
    print(f"Estimating Model Epistemic Uncertainty (B_model={B_model}, max_iter=200)...")
    model_preds_test = np.zeros((B_model, len(X_test)))
    n_tr = len(X_train)
    X_tr_arr = X_train.values
    y_tr_arr = y_train

    def _fit_single_boot_model(b):
        boot_rng = set_seed(seed + b * 7)
        boot_idx = boot_rng.choice(n_tr, size=n_tr, replace=True)
        clf_b = HistGradientBoostingClassifier(
            categorical_features=is_cat,
            max_depth=4,
            learning_rate=0.05,
            max_iter=200,
            early_stopping=False,
            random_state=seed + b * 7,
        )
        clf_b.fit(X_tr_arr[boot_idx], y_tr_arr[boot_idx])
        return clf_b.predict_proba(X_test)[:, 1]

    boot_preds_list = Parallel(n_jobs=n_jobs)(
        delayed(_fit_single_boot_model)(b) for b in range(B_model)
    )
    for b, preds in enumerate(boot_preds_list):
        model_preds_test[b, :] = preds

    e_model_test = np.std(model_preds_test, axis=0, ddof=1)

    # 3. Base Venn-Abers Calibration on full Calibration Set
    p0_base, p1_base, p_hat_base, w_base = compute_va_probs(s_cal, y_cal, s_test)
    ambiguity_test = p_hat_base * (1.0 - p_hat_base)
    u_cal_test = np.sqrt(ambiguity_test * w_base)

    # 4. Select representative held-out test points across score space
    score_targets = [0.20, 0.35, 0.50, 0.65, 0.80]
    target_names = ["s~0.20", "s~0.35", "s~0.50", "s~0.65", "s~0.80"]
    target_indices = []
    selected_points_records = []
    for tgt_name, tgt in zip(target_names, score_targets):
        idx_nearest = int(np.argmin(np.abs(s_test - tgt)))
        target_indices.append(idx_nearest)
        selected_points_records.append({
            "dataset": dataset_name,
            "target_name": tgt_name,
            "grid_target": tgt,
            "test_idx": idx_nearest,
            "base_score": float(s_test[idx_nearest]),
            "p0": float(p0_base[idx_nearest]),
            "p1": float(p1_base[idx_nearest]),
            "p_mid": float(p_hat_base[idx_nearest]),
            "width": float(w_base[idx_nearest]),
            "ambiguity": float(ambiguity_test[idx_nearest]),
            "e_model": float(e_model_test[idx_nearest]),
        })

    # 5. Local Calibration Support Intervention
    thin_fractions = [1.0, 0.75, 0.50, 0.25, 0.125]
    n_cal = len(s_cal)
    cal_ranks = stats.rankdata(s_cal) / n_cal

    print(f"Running Local Calibration Support Thinning (R_thin={R_thin}, B_cal={B_cal} smoothed-bootstrap draws)...")
    parallel_jobs = []
    for tgt_name, t_idx in zip(target_names, target_indices):
        parallel_jobs.append(
            delayed(_process_single_thinning_target)(
                dataset_name=dataset_name,
                tgt_name=tgt_name,
                t_idx=t_idx,
                s_target=float(s_test[t_idx]),
                e_model_val=float(e_model_test[t_idx]),
                ambiguity_val=float(ambiguity_test[t_idx]),
                s_cal=s_cal,
                y_cal=y_cal,
                cal_ranks=cal_ranks,
                thin_fractions=thin_fractions,
                R_thin=R_thin,
                B_cal=B_cal,
                seed=seed,
            )
        )
    nested_results = Parallel(n_jobs=n_jobs)(parallel_jobs)
    thin_results = [row for target_rows in nested_results for row in target_rows]
    df_thinning = pd.DataFrame(thin_results)

    # 6. Reverse Intervention: Subsample training set while calibration set is fixed
    print("Running Reverse Intervention: Alter base model training support (max_iter=200)...")
    train_fractions = [1.0, 0.75, 0.50, 0.25]
    reverse_results = []

    for tr_frac in train_fractions:
        n_sub = int(n_tr * tr_frac)

        def _fit_single_reverse_model(b):
            sub_rng = set_seed(seed + b * 13 + int(tr_frac * 1000))
            sub_idx = sub_rng.choice(n_tr, size=n_sub, replace=False)
            clf_sub = HistGradientBoostingClassifier(
                categorical_features=is_cat,
                max_depth=4,
                learning_rate=0.05,
                max_iter=200,
                early_stopping=False,
                random_state=seed + b * 13,
            )
            clf_sub.fit(X_tr_arr[sub_idx], y_tr_arr[sub_idx])
            s_test_sub = clf_sub.predict_proba(X_test.iloc[target_indices])[:, 1]
            s_cal_sub = clf_sub.predict_proba(X_cal)[:, 1]
            
            # Compute width at all target points using compute_va_probs
            _, _, _, w_targets = compute_va_probs(s_cal_sub, y_cal, s_test_sub)
            return s_test_sub, w_targets

        rev_runs = Parallel(n_jobs=n_jobs)(
            delayed(_fit_single_reverse_model)(b) for b in range(B_model)
        )
        preds_sub = np.array([r[0] for r in rev_runs])
        widths_sub = np.array([r[1] for r in rev_runs])

        for idx_t, tgt_name in enumerate(target_names):
            reverse_results.append({
                "dataset": dataset_name,
                "target_name": tgt_name,
                "train_fraction": float(tr_frac),
                "e_model": float(np.std(preds_sub[:, idx_t], ddof=1)),
                "mean_width": float(np.mean(widths_sub[:, idx_t])),
                "std_width": float(np.std(widths_sub[:, idx_t])),
            })

    df_reverse = pd.DataFrame(reverse_results)

    # 7. Quantitative Decomposition Across Representative Held-out Test Points
    n_eval = min(500, len(X_test))
    eval_indices = np.linspace(0, len(X_test) - 1, n_eval, dtype=int)
    s_test_eval = s_test[eval_indices]
    e_model_eval = e_model_test[eval_indices]
    w_eval = w_base[eval_indices]
    a_eval = ambiguity_test[eval_indices]
    u_cal_eval = u_cal_test[eval_indices]

    print(f"Computing calibration instability (smoothed bootstrap, 200 draws) on {n_eval} held-out test points...")
    sigma_cal_eval = smoothed_bootstrap_sd(
        s_cal, s_test_eval, make_smoothed_calibration_curve(s_cal, y_cal), 200, set_seed(seed + 90000)
    )

    df_points = pd.DataFrame({
        "dataset": dataset_name,
        "score": s_test_eval,
        "ambiguity": a_eval,
        "e_model": e_model_eval,
        "width": w_eval,
        "u_cal": u_cal_eval,
        "sigma_cal": sigma_cal_eval,
    })

    return df_thinning, df_reverse, df_points, selected_points_records, model_metrics


def fit_linear_model(X_mat, y_vec):
    """Fits OLS regression and computes R2, MAE, RMSE, and coefficients."""
    X_design = np.column_stack([np.ones(len(y_vec)), X_mat])
    beta, _, _, _ = np.linalg.lstsq(X_design, y_vec, rcond=None)
    y_pred = X_design @ beta
    resid = y_vec - y_pred
    ss_tot = np.sum((y_vec - np.mean(y_vec)) ** 2)
    ss_res = np.sum(resid ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    mae = float(np.mean(np.abs(resid)))
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return {
        "beta": beta,
        "y_pred": y_pred,
        "r2": float(r2),
        "mae": mae,
        "rmse": rmse,
    }


def _kfold_cv_r2(X_mat, y_vec, k, rng):
    """K-fold cross-validated R^2: out-of-sample residuals, not in-sample fit.

    Unlike in-sample R^2 (which cannot decrease when a regressor is added, purely
    as a matter of least-squares algebra), this can be negative or can decrease
    when an added regressor carries no real out-of-sample signal, so it is a
    valid way to test whether an extra regressor actually helps.
    """
    n = len(y_vec)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    y_pred_oos = np.empty(n)
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        fit = fit_linear_model(X_mat[train_idx], y_vec[train_idx])
        X_design_test = np.column_stack([np.ones(len(test_idx)), X_mat[test_idx]])
        y_pred_oos[test_idx] = X_design_test @ fit["beta"]
    ss_res = np.sum((y_vec - y_pred_oos) ** 2)
    ss_tot = np.sum((y_vec - np.mean(y_vec)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def run_nested_decomposition(df_points, B_boot=2000, n_perm=5000, k_folds=10, seed=42):
    rng = set_seed(seed)
    y = df_points["sigma_cal"].values
    A = df_points["ambiguity"].values
    E = df_points["e_model"].values
    W = df_points["width"].values
    U = df_points["u_cal"].values
    n = len(y)

    # Model A: sigma_cal ~ Ambiguity
    res_A = fit_linear_model(A.reshape(-1, 1), y)
    # Model B: sigma_cal ~ Ambiguity + E_model
    res_B = fit_linear_model(np.column_stack([A, E]), y)
    # Model C: sigma_cal ~ Ambiguity + E_model + Width
    res_C = fit_linear_model(np.column_stack([A, E, W]), y)
    # Model D: sigma_cal ~ Ambiguity + E_model + U_cal (the functional form the theory predicts)
    res_D = fit_linear_model(np.column_stack([A, E, U]), y)

    # In-sample Delta R^2. NOTE: because Model C's regressors are a strict
    # superset of Model B's, ordinary least squares guarantees delta_r2_CB >= 0
    # algebraically, regardless of whether width carries any real signal beyond
    # A and E -- adding any regressor to an unregularized OLS fit cannot lower
    # in-sample R^2. The bootstrap CI computed by refitting in-sample on each
    # resample inherits the same guarantee and can never contain zero, so it is
    # NOT valid evidence that width helps; it is reported below only as a
    # descriptive in-sample fit statistic, alongside the two tests that are
    # actually informative (permutation test and cross-validated Delta R^2).
    delta_r2_CB = res_C["r2"] - res_B["r2"]
    delta_r2_CA = res_C["r2"] - res_A["r2"]

    boot_delta_CB = []
    boot_delta_CA = []
    for _ in range(B_boot):
        idx = rng.choice(n, size=n, replace=True)
        y_b, A_b, E_b, W_b = y[idx], A[idx], E[idx], W[idx]
        r2_A_b = fit_linear_model(A_b.reshape(-1, 1), y_b)["r2"]
        r2_B_b = fit_linear_model(np.column_stack([A_b, E_b]), y_b)["r2"]
        r2_C_b = fit_linear_model(np.column_stack([A_b, E_b, W_b]), y_b)["r2"]
        boot_delta_CB.append(r2_C_b - r2_B_b)
        boot_delta_CA.append(r2_C_b - r2_A_b)

    ci_CB = np.percentile(boot_delta_CB, [2.5, 97.5])
    ci_CA = np.percentile(boot_delta_CA, [2.5, 97.5])

    # Valid test 1: permutation test. Shuffle width relative to (y, A, E) so the
    # null hypothesis (width carries no information about sigma_cal beyond A, E)
    # is actually simulated, rather than compared against a guaranteed-positive
    # in-sample quantity.
    perm_delta = np.empty(n_perm)
    for i in range(n_perm):
        W_perm = rng.permutation(W)
        r2_C_perm = fit_linear_model(np.column_stack([A, E, W_perm]), y)["r2"]
        perm_delta[i] = r2_C_perm - res_B["r2"]
    perm_p_value = float(np.mean(perm_delta >= delta_r2_CB))

    # Valid test 2: k-fold cross-validated Delta R^2, an honest out-of-sample
    # comparison that can be negative if width does not generalize.
    cv_rng = set_seed(seed + 1)
    r2_B_cv = _kfold_cv_r2(np.column_stack([A, E]), y, k_folds, cv_rng)
    cv_rng = set_seed(seed + 1)
    r2_C_cv = _kfold_cv_r2(np.column_stack([A, E, W]), y, k_folds, cv_rng)
    delta_r2_cv = r2_C_cv - r2_B_cv

    return {
        "res_A": res_A,
        "res_B": res_B,
        "res_C": res_C,
        "res_D": res_D,
        "delta_r2_CB": delta_r2_CB,
        "ci_CB": ci_CB,
        "delta_r2_CA": delta_r2_CA,
        "ci_CA": ci_CA,
        "perm_p_value": perm_p_value,
        "delta_r2_cv": delta_r2_cv,
        "r2_B_cv": r2_B_cv,
        "r2_C_cv": r2_C_cv,
    }


def generate_figures_and_tables(df_all_thinning, df_all_reverse, df_all_points, decomp_results):
    """Generates Figure 6, Figure 7, and Table 4."""
    paper_dir = os.path.join(root_dir, "paper")
    os.makedirs(paper_dir, exist_ok=True)
    
    datasets = ["adult", "bank", "spambase"]
    palette = {"adult": "#1f77b4", "bank": "#2ca02c", "spambase": "#d62728"}
    markers = {"adult": "o", "bank": "s", "spambase": "^"}
    ds_labels = {"adult": "UCI Adult", "bank": "UCI Bank", "spambase": "UCI Spambase"}

    # Figure 6: real_data_local_support.png / .pdf
    print("\nGenerating Figure 6: real_data_local_support...")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.0, 3.8))

    for ds in datasets:
        sub = df_all_thinning[df_all_thinning["dataset"] == ds]
        mean_by_frac = sub.groupby("retained_fraction").agg({
            "mean_width": "mean",
            "mean_sigma_cal": "mean",
            "e_model": "mean",
        }).reset_index().sort_values("retained_fraction")

        fracs = mean_by_frac["retained_fraction"].values * 100.0

        # Panel A: Width vs retained fraction
        ax1.plot(fracs, mean_by_frac["mean_width"], f"{markers[ds]}-", color=palette[ds],
                 lw=1.8, label=ds_labels[ds])
        
        # Panel B: Calibration instability (smoothed bootstrap) vs retained fraction
        ax2.plot(fracs, mean_by_frac["mean_sigma_cal"], f"{markers[ds]}-", color=palette[ds],
                 lw=1.8, label=ds_labels[ds])

        # Panel C: Model Epistemic SD vs retained fraction
        ax3.plot(fracs, mean_by_frac["e_model"], f"{markers[ds]}--", color=palette[ds],
                 lw=1.8, label=ds_labels[ds])

    ax1.set_xlabel("Retained local calibration support (%)")
    ax1.set_ylabel(r"Mean Venn--Abers width $\bar{w}$")
    ax1.set_title(r"(a) Calibration width $w$ vs. local support")
    ax1.invert_xaxis()
    ax1.set_ylim(-0.005, 0.27)
    ax1.legend(loc="upper right", framealpha=0.9)

    ax2.set_xlabel("Retained local calibration support (%)")
    ax2.set_ylabel(r"Calibration instability $\sigma_{\mathrm{cal}}$")
    ax2.set_title(r"(b) Calibration instability vs. local support")
    ax2.invert_xaxis()
    ax2.set_ylim(0.015, 0.12)
    ax2.legend(loc="upper right", framealpha=0.9)

    ax3.set_xlabel("Retained local calibration support (%)")
    ax3.set_ylabel(r"Base model epistemic SD $E_{\mathrm{model}}$")
    ax3.set_title(r"(c) Base-model uncertainty (invariant)")
    ax3.invert_xaxis()
    ax3.set_ylim(0.035, 0.15)
    ax3.legend(loc="center right", framealpha=0.9)

    plt.tight_layout()
    fig6_png = os.path.join(paper_dir, "real_data_local_support.png")
    fig6_pdf = os.path.join(paper_dir, "real_data_local_support.pdf")
    plt.savefig(fig6_png, dpi=300)
    plt.savefig(fig6_pdf)
    plt.close()
    print(f"Saved Figure 6 to:\n  - {fig6_png}\n  - {fig6_pdf}")

    # Figure 7: training_support_epistemic.png / .pdf
    print("\nGenerating Figure 7: training_support_epistemic...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ds in datasets:
        sub_rev = df_all_reverse[df_all_reverse["dataset"] == ds]
        rev_agg = sub_rev.groupby("train_fraction").agg({
            "e_model": "mean",
            "mean_width": "mean",
        }).reset_index().sort_values("train_fraction")

        tr_pct = rev_agg["train_fraction"].values * 100.0
        ax1.plot(tr_pct, rev_agg["e_model"], f"{markers[ds]}-", color=palette[ds],
                 lw=1.8, label=ds_labels[ds])
        ax2.plot(tr_pct, rev_agg["mean_width"], f"{markers[ds]}--", color=palette[ds],
                 lw=1.8, label=ds_labels[ds])

    ax1.set_xlabel("Retained training support (%)")
    ax1.set_ylabel(r"Model epistemic SD $E_{\mathrm{model}}$")
    ax1.set_title(r"(a) Base model epistemic SD vs. training support")
    ax1.invert_xaxis()
    ax1.set_ylim(-0.005, 0.185)
    ax1.legend(loc="upper right", framealpha=0.9)

    ax2.set_xlabel("Retained training support (%)")
    ax2.set_ylabel(r"Mean Venn--Abers width $\bar{w}$")
    ax2.set_title(r"(b) Calibration width under fixed cal support")
    ax2.invert_xaxis()
    ax2.set_ylim(0.0, 0.075)
    ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    fig7_png = os.path.join(paper_dir, "training_support_epistemic.png")
    fig7_pdf = os.path.join(paper_dir, "training_support_epistemic.pdf")
    plt.savefig(fig7_png, dpi=300)
    plt.savefig(fig7_pdf)
    plt.close()
    print(f"Saved Figure 7 to:\n  - {fig7_png}\n  - {fig7_pdf}")

    # Table 4: table_real_data_nested.tex
    print("\nGenerating Table 4: table_real_data_nested.tex...")
    table_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Held-out real-data comparison of calibration-instability models across three public tabular benchmarks ($N=500$ test points; calibration instability $\sigma_{\mathrm{cal}}$ estimated by a smoothed bootstrap with $200$ label draws). Model A uses score-conditional outcome ambiguity $A(x)=\hat p(1-\hat p)$; Model B adds base-model epistemic uncertainty $E_{\mathrm{model}}(x)$; Model C adds Venn--Abers width $w(x)$; Model D replaces $w$ with the theory-predicted composite $u_{\mathrm{cal}}(x)=\sqrt{A(x)\,w(x)}$. All $R^2$ values shown are in-sample and are reported descriptively: because Model C's regressors are a strict superset of Model B's, in-sample $R^2$ cannot decrease when $w$ is added, so the bootstrap CI on $\Delta R^2$(C$-$B) can never exclude zero by chance and is not evidence on its own. The permutation $p$-value (width shuffled against $A, E_{\mathrm{model}}$, 5,000 resamples) and the $10$-fold cross-validated $\Delta R^2$ are the valid, potentially-negative out-of-sample tests of whether $w$ has genuine incremental predictive value.}",
        r"\label{tab:real_data_nested}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Dataset & Model Specification & $R^2$ (in-sample) & MAE & RMSE \\",
        r"\midrule",
    ]

    for ds in datasets:
        d = decomp_results[ds]
        lbl = ds_labels[ds]
        r2_A, mae_A, rmse_A = d["res_A"]["r2"], d["res_A"]["mae"], d["res_A"]["rmse"]
        r2_B, mae_B, rmse_B = d["res_B"]["r2"], d["res_B"]["mae"], d["res_B"]["rmse"]
        r2_C, mae_C, rmse_C = d["res_C"]["r2"], d["res_C"]["mae"], d["res_C"]["rmse"]
        r2_D, mae_D, rmse_D = d["res_D"]["r2"], d["res_D"]["mae"], d["res_D"]["rmse"]
        delta_CB = d["delta_r2_CB"]
        ci_l, ci_u = d["ci_CB"]
        perm_p = d["perm_p_value"]
        delta_cv = d["delta_r2_cv"]

        table_lines.extend([
            f"\\multirow{{6}}{{*}}{{{lbl}}} & Model A: Ambiguity $A$ & {r2_A:.4f} & {mae_A:.4f} & {rmse_A:.4f} \\\\",
            f" & Model B: Ambiguity + $E_{{\\mathrm{{model}}}}$ & {r2_B:.4f} & {mae_B:.4f} & {rmse_B:.4f} \\\\",
            f" & Model C: Ambiguity + $E_{{\\mathrm{{model}}}}$ + Width $w$ & \\textbf{{{r2_C:.4f}}} & \\textbf{{{mae_C:.4f}}} & \\textbf{{{rmse_C:.4f}}} \\\\",
            f" & Model D: Ambiguity + $E_{{\\mathrm{{model}}}}$ + $u_{{\\mathrm{{cal}}}}=\\sqrt{{Aw}}$ & {r2_D:.4f} & {mae_D:.4f} & {rmse_D:.4f} \\\\",
            f" & $\\Delta R^2$ in-sample (C $-$ B, descriptive only) & \\multicolumn{{3}}{{c}}{{+ {delta_CB:.4f} [95\\% CI: {ci_l:.4f}, {ci_u:.4f}]}} \\\\",
            f" & $\\Delta R^2$ 10-fold CV (C $-$ B) / permutation $p$ & \\multicolumn{{3}}{{c}}{{+ {delta_cv:.4f} / $p={perm_p:.4f}$}} \\\\",
            r"\midrule" if ds != datasets[-1] else r"\bottomrule",
        ])

    table_lines.extend([
        r"\end{tabular}",
        r"\end{table}",
    ])
    table_tex = "\n".join(table_lines) + "\n"
    table_path = os.path.join(paper_dir, "table_real_data_nested.tex")
    with open(table_path, "w") as f:
        f.write(table_tex)
    print(f"Saved Table 4 to: {table_path}")


def main():
    start_time = time.time()
    data_dir = os.path.join(root_dir, "data")
    results_dir = os.path.join(root_dir, "results")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    datasets = ["adult", "bank", "spambase"]
    all_thinning = []
    all_reverse = []
    all_points = []
    all_selected_points = []
    all_model_metrics = []
    decomp_results = {}

    for ds in datasets:
        df_thin, df_rev, df_pts, sel_pts, model_metrics = run_experiment_for_dataset(
            dataset_name=ds, seed=42, R_thin=100, B_cal=100, B_model=100, n_jobs=4
        )
        all_thinning.append(df_thin)
        all_reverse.append(df_rev)
        all_points.append(df_pts)
        all_selected_points.extend(sel_pts)
        all_model_metrics.append(model_metrics)
        decomp_results[ds] = run_nested_decomposition(df_pts, B_boot=2000, seed=42)

    df_all_thinning = pd.concat(all_thinning, ignore_index=True)
    df_all_reverse = pd.concat(all_reverse, ignore_index=True)
    df_all_points = pd.concat(all_points, ignore_index=True)
    df_sel_points = pd.DataFrame(all_selected_points)

    # Save Canonical Datasets
    csv_results_path = os.path.join(data_dir, "REAL_DATA_RESULTS.csv")
    df_all_thinning.to_csv(csv_results_path, index=False)
    print(f"\nSaved canonical thinning results to: {csv_results_path}")

    csv_rev_path = os.path.join(data_dir, "REVERSE_INTERVENTION_RESULTS.csv")
    df_all_reverse.to_csv(csv_rev_path, index=False)
    print(f"Saved canonical reverse results to: {csv_rev_path}")

    csv_decomp_path = os.path.join(data_dir, "UNCERTAINTY_DECOMPOSITION.csv")
    df_all_points.to_csv(csv_decomp_path, index=False)
    print(f"Saved canonical uncertainty points to: {csv_decomp_path}")

    csv_sel_path = os.path.join(results_dir, "real_data_selected_points.csv")
    df_sel_points.to_csv(csv_sel_path, index=False)
    print(f"Saved pre-specified test points to: {csv_sel_path}")

    # Base-model evaluation metrics (accuracy, Brier, ROC-AUC) on the held-out
    # test set, per dataset. Previously computed and printed to stdout but not
    # exported, so the accuracy/Brier/AUC figures quoted in the paper's prose
    # could silently drift out of sync with the code (no macro tied them
    # together). Persisting this table lets generate_manifest.py turn them
    # into LaTeX macros so the manuscript always reflects the last run.
    df_model_metrics = pd.DataFrame(all_model_metrics)
    csv_metrics_path = os.path.join(data_dir, "REAL_DATA_MODEL_METRICS.csv")
    df_model_metrics.to_csv(csv_metrics_path, index=False)
    print(f"Saved base-model evaluation metrics to: {csv_metrics_path}")

    # Generate Figures and Tables
    generate_figures_and_tables(df_all_thinning, df_all_reverse, df_all_points, decomp_results)
    
    elapsed = time.time() - start_time
    print(f"\nReal-data experiments completed successfully in {elapsed:.1f}s ({elapsed/60.0:.2f} min).")


if __name__ == "__main__":
    main()
