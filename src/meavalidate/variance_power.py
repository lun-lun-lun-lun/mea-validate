"""Part 1: Crossed/nested REML variance-component estimation (with exact analytical
REML gradients and automatic connected-component block Cholesky), parametric bootstrap CIs,
nested Monte Carlo power & Type-I error simulation, and exact binomial reference-panel
precision tables mapped to the March 2026 FDA CDER NAMs Draft Guidance (FDA-2025-D-6131)
and ISTAND DDT-IST-000074.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.stats as stats
import statsmodels.formula.api as smf


@dataclass
class VarianceComponentResult:
    endpoint: str
    n_obs: int
    vc_names: List[str]
    variances: Dict[str, float]
    iccs: Dict[str, float]
    total_var: float
    fixed_effects: Dict[str, float]
    reml_loglik: float
    converged: bool
    method: str
    group_counts: Dict[str, int]
    statsmodels_variances: Optional[Dict[str, float]] = None


@dataclass
class _BlockStructure:
    """Precomputed block-diagonal design structure for fast exact REML + analytical gradients."""
    n: int
    p: int
    x_names: List[str]
    vc_cols: List[str]
    counts: Dict[str, int]
    X_full: np.ndarray
    blocks: List[Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]]
    # Each block holds: (row_idx, X_b, [Z_bm dense], [K_bm = Z_bm Z_bm^T])


def _build_block_structure(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    vc_cols: Sequence[str],
) -> Tuple[np.ndarray, _BlockStructure]:
    """Build fixed-effect design matrix X and partition observations into disjoint
    connected components induced by the random-effect grouping factors.
    """
    cols_needed = [y_col] + list(fixed_cols) + list(vc_cols)
    sub = df[cols_needed].dropna().copy()
    sub = sub[np.isfinite(pd.to_numeric(sub[y_col], errors="coerce"))].copy()
    y = sub[y_col].to_numpy(dtype=np.float64)
    n = len(y)

    x_parts = [np.ones((n, 1), dtype=np.float64)]
    x_names = ["Intercept"]
    for fc in fixed_cols:
        s = sub[fc]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
            x_parts.append(s.to_numpy(dtype=np.float64).reshape(-1, 1))
            x_names.append(fc)
        else:
            dummies = pd.get_dummies(s.astype(str), prefix=fc, drop_first=True, dtype=np.float64)
            if dummies.shape[1] > 0:
                x_parts.append(dummies.to_numpy(dtype=np.float64))
                x_names.extend(dummies.columns.tolist())
    X = np.hstack(x_parts)

    # Factorize each random-effect column and find connected components of observations
    codes_list: List[np.ndarray] = []
    counts: Dict[str, int] = {}
    adj_rows = []
    adj_cols = []
    for vc in vc_cols:
        codes, uniques = pd.factorize(sub[vc].astype(str), sort=True)
        codes_list.append(codes)
        counts[vc] = len(uniques)
        # Connect each observation in a group to the first observation of that group (star graph -> same components!)
        first_idx = np.full(len(uniques), -1, dtype=np.int64)
        for obs_i, g in enumerate(codes):
            if first_idx[g] == -1:
                first_idx[g] = obs_i
            else:
                adj_rows.append(first_idx[g])
                adj_cols.append(obs_i)

    if adj_rows:
        adj = sp.csr_matrix(
            (np.ones(len(adj_rows), dtype=np.int8), (adj_rows, adj_cols)),
            shape=(n, n),
        )
        n_comp, comp_labels = csgraph.connected_components(adj, directed=False)
    else:
        n_comp = n
        comp_labels = np.arange(n)

    blocks = []
    for c_id in range(n_comp):
        idx = np.where(comp_labels == c_id)[0]
        X_b = X[idx]
        Z_b_list = []
        K_b_list = []
        for codes in codes_list:
            c_sub = codes[idx]
            _, inv = np.unique(c_sub, return_inverse=True)
            q = int(inv.max()) + 1
            Z_bm = np.zeros((len(idx), q), dtype=np.float64)
            Z_bm[np.arange(len(idx)), inv] = 1.0
            Z_b_list.append(Z_bm)
            K_b_list.append(Z_bm @ Z_bm.T)
        blocks.append((idx, X_b, Z_b_list, K_b_list))

    struct = _BlockStructure(
        n=n,
        p=X.shape[1],
        x_names=x_names,
        vc_cols=list(vc_cols),
        counts=counts,
        X_full=X,
        blocks=blocks,
    )
    return y, struct


def _profile_reml_nll_and_grad(
    ratios: np.ndarray,
    y: np.ndarray,
    struct: _BlockStructure,
    need_grad: bool = True,
) -> Tuple[float, np.ndarray, float, np.ndarray]:
    """Exact profiled REML NLL and analytical gradient w.r.t. variance ratios r_m >= 0.

    Exploits block-diagonal structure across disjoint connected components for O(sum n_b^3) speed.
    """
    m = len(struct.vc_cols)
    p = struct.p
    df_reml = max(struct.n - p, 1)

    logdet_H = 0.0
    XtHinvX = np.zeros((p, p), dtype=np.float64)
    XtHinvy = np.zeros(p, dtype=np.float64)

    # First pass across blocks: Cholesky of H_b, accumulate XtHinvX, XtHinvy, and cache solves
    block_cache = []
    for idx, X_b, Z_b_list, K_b_list in struct.blocks:
        nb = len(idx)
        H_b = np.eye(nb, dtype=np.float64)
        for r_m, K_bm in zip(ratios, K_b_list):
            if r_m > 0.0:
                H_b += r_m * K_bm
        try:
            L_b = sla.cholesky(H_b, lower=True, check_finite=False)
        except sla.LinAlgError:
            return 1e18, np.zeros(m), np.nan, np.full(p, np.nan)

        logdet_H += 2.0 * float(np.sum(np.log(np.diag(L_b))))
        # Solve L_b * A = X_b, L_b * w = y_b
        y_b = y[idx]
        Linv_X = sla.solve_triangular(L_b, X_b, lower=True, check_finite=False)
        Linv_y = sla.solve_triangular(L_b, y_b, lower=True, check_finite=False)
        XtHinvX += Linv_X.T @ Linv_X
        XtHinvy += Linv_X.T @ Linv_y
        block_cache.append((idx, L_b, Linv_X, Linv_y, Z_b_list))

    try:
        L_x = sla.cholesky(XtHinvX, lower=True, check_finite=False)
    except sla.LinAlgError:
        return 1e18, np.zeros(m), np.nan, np.full(p, np.nan)

    logdet_XtHinvX = 2.0 * float(np.sum(np.log(np.diag(L_x))))
    beta = sla.cho_solve((L_x, True), XtHinvy, check_finite=False)

    # Compute quadratic form r^T H^{-1} r and exact analytical gradient
    quad = 0.0
    tr_P_K = np.zeros(m, dtype=np.float64)
    quad_K = np.zeros(m, dtype=np.float64)

    for idx, L_b, Linv_X, Linv_y, Z_b_list in block_cache:
        Linv_r = Linv_y - Linv_X @ beta
        quad += float(Linv_r @ Linv_r)
        if need_grad:
            Py_b = sla.solve_triangular(L_b, Linv_r, lower=True, trans="T", check_finite=False)
            W_b = sla.solve_triangular(L_x, Linv_X.T, lower=True, check_finite=False).T
            # Concatenate all Z_bm for a single BLAS-3 triangular solve per block
            Z_cat = np.hstack(Z_b_list)
            A_cat = sla.solve_triangular(L_b, Z_cat, lower=True, check_finite=False)
            B_cat = W_b.T @ A_cat
            a_col_sq = np.sum(A_cat * A_cat, axis=0)
            b_col_sq = np.sum(B_cat * B_cat, axis=0)
            offset = 0
            for k, Z_bm in enumerate(Z_b_list):
                q = Z_bm.shape[1]
                tr_P_K[k] += float(np.sum(a_col_sq[offset:offset + q]) - np.sum(b_col_sq[offset:offset + q]))
                offset += q
                z_py = Z_bm.T @ Py_b
                quad_K[k] += float(z_py @ z_py)

    sigma_e2 = max(quad / df_reml, 1e-12)
    nll = 0.5 * (logdet_H + logdet_XtHinvX + df_reml * (np.log(sigma_e2) + 1.0))
    grad = 0.5 * (tr_P_K - quad_K / sigma_e2) if need_grad else np.zeros(m)
    return float(nll), grad, float(sigma_e2), beta


def _fit_from_struct(
    y: np.ndarray,
    struct: _BlockStructure,
    starts: Sequence[np.ndarray],
    maxiter: int = 200,
) -> Tuple[np.ndarray, float, float, np.ndarray, bool]:
    m = len(struct.vc_cols)
    bounds = [(0.0, 1e4)] * m
    best = None
    for x0 in starts:
        res = sopt.minimize(
            lambda r: _profile_reml_nll_and_grad(r, y, struct, need_grad=True)[:2],
            x0=x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": maxiter},
        )
        if best is None or res.fun < best.fun:
            best = res
    ratios = np.maximum(best.x, 0.0)
    nll, _, sigma_e2, beta = _profile_reml_nll_and_grad(ratios, y, struct, need_grad=False)
    return ratios, nll, sigma_e2, beta, bool(best.success)


def fit_reml_variance_components(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    vc_cols: Sequence[str],
    endpoint_label: Optional[str] = None,
    cross_check_statsmodels: bool = True,
) -> VarianceComponentResult:
    """Fit exact crossed/nested REML variance components via block-Cholesky analytical-gradient REML."""
    y, struct = _build_block_structure(df, y_col, fixed_cols, vc_cols)
    m = len(vc_cols)
    starts = [
        np.full(m, 0.2, dtype=np.float64),
        np.full(m, 1.0, dtype=np.float64),
        np.full(m, 0.02, dtype=np.float64),
    ]
    ratios, nll, sigma_e2, beta, converged = _fit_from_struct(y, struct, starts)

    variances: Dict[str, float] = {}
    for name, r_k in zip(vc_cols, ratios):
        variances[name] = float(r_k * sigma_e2)
    variances["residual"] = float(sigma_e2)
    total_var = float(sum(variances.values()))
    iccs = {k: (v / total_var if total_var > 0 else 0.0) for k, v in variances.items()}
    fixed_dict = {nm: float(val) for nm, val in zip(struct.x_names, beta)}

    sm_vars: Optional[Dict[str, float]] = None
    if cross_check_statsmodels:
        try:
            sub = df[[y_col] + list(fixed_cols) + list(vc_cols)].dropna().copy()
            sub = sub[np.isfinite(pd.to_numeric(sub[y_col], errors="coerce"))].copy()
            sub["_grp"] = "all"
            sub["_y_val"] = sub[y_col].to_numpy(dtype=np.float64)
            rhs_terms = []
            for fc in fixed_cols:
                s = sub[fc]
                if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
                    rhs_terms.append(f"Q('{fc}')")
                else:
                    rhs_terms.append(f"C(Q('{fc}'))")
            rhs = " + ".join(rhs_terms) if rhs_terms else "1"
            vc_form = {vc: f"0 + C(Q('{vc}'))" for vc in vc_cols}
            model = smf.mixedlm(f"_y_val ~ {rhs}", data=sub, groups=sub["_grp"], vc_formula=vc_form)
            fit = model.fit(reml=True, method="lbfgs", disp=False)
            sm_vars = {vc: float(fit.vcomp[i]) for i, vc in enumerate(vc_cols)}
            sm_vars["residual"] = float(fit.scale)
        except Exception:
            sm_vars = None

    return VarianceComponentResult(
        endpoint=endpoint_label or y_col,
        n_obs=len(y),
        vc_names=list(vc_cols) + ["residual"],
        variances=variances,
        iccs=iccs,
        total_var=total_var,
        fixed_effects=fixed_dict,
        reml_loglik=float(-nll),
        converged=converged,
        method="exact_block_REML_analytical_grad",
        group_counts=struct.counts,
        statsmodels_variances=sm_vars,
    )


def bootstrap_variance_components(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    vc_cols: Sequence[str],
    fit_res: VarianceComponentResult,
    n_boot: int = 500,
    seed: int = 20261218,
) -> Dict[str, Tuple[float, float]]:
    """Fast exact parametric bootstrap 95% CIs for ICCs respecting empirical block structure."""
    _, struct = _build_block_structure(df, y_col, fixed_cols, vc_cols)
    beta_hat = np.array([fit_res.fixed_effects[nm] for nm in struct.x_names], dtype=np.float64)
    mu_hat = struct.X_full @ beta_hat

    # Precompute Cholesky of V_b per connected block for fast exact sampling
    block_chols = []
    sig_e2 = fit_res.variances["residual"]
    for idx, _, _, K_b_list in struct.blocks:
        V_b = sig_e2 * np.eye(len(idx), dtype=np.float64)
        for vc, K_bm in zip(vc_cols, K_b_list):
            V_b += fit_res.variances[vc] * K_bm
        V_b += 1e-10 * np.eye(len(idx), dtype=np.float64)
        block_chols.append((idx, sla.cholesky(V_b, lower=True)))

    rng = np.random.default_rng(seed)
    r_init = np.array(
        [max(fit_res.variances[vc] / max(sig_e2, 1e-12), 1e-4) for vc in vc_cols],
        dtype=np.float64,
    )

    boot_iccs: Dict[str, List[float]] = {k: [] for k in fit_res.vc_names}
    for _ in range(n_boot):
        y_b = mu_hat.copy()
        for idx, L_b in block_chols:
            y_b[idx] += L_b @ rng.standard_normal(len(idx))
        res_b = sopt.minimize(
            lambda r: _profile_reml_nll_and_grad(r, y_b, struct, need_grad=True)[:2],
            x0=r_init,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1e4)] * len(vc_cols),
            options={"ftol": 1e-7, "gtol": 1e-5, "maxiter": 50},
        )
        r_b = np.maximum(res_b.x, 0.0)
        denom = 1.0 + float(np.sum(r_b))
        for vc, rv in zip(vc_cols, r_b):
            boot_iccs[vc].append(float(rv / denom))
        boot_iccs["residual"].append(float(1.0 / denom))

    ci: Dict[str, Tuple[float, float]] = {}
    for k, vals in boot_iccs.items():
        arr = np.asarray(vals, dtype=np.float64)
        ci[k] = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    return ci


def simulate_nested_power_cell(
    n_top: int,
    n_mid_per_top: int,
    n_wells_per_cond_per_mid: int,
    var_top: float,
    var_mid: float,
    var_resid: float,
    effect_sd: float,
    design: str = "between_plate",
    var_top_x_trt: float = 0.0,
    n_sims: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261218,
) -> Dict[str, float]:
    """Monte Carlo power and Type-I error simulation for a 3-level nested MEA experiment."""
    rng = np.random.default_rng(seed)
    sd_top = np.sqrt(max(var_top, 0.0))
    sd_mid = np.sqrt(max(var_mid, 0.0))
    sd_res = np.sqrt(max(var_resid, 1e-12))
    sd_int = np.sqrt(max(var_top_x_trt, 0.0))
    total_sd = np.sqrt(var_top + var_mid + var_resid)
    delta = effect_sd * total_sd

    K = n_top
    P = n_mid_per_top
    W = n_wells_per_cond_per_mid

    if design == "within_plate":
        u_top = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_int = rng.normal(0.0, sd_int, size=(n_sims, K, 1, 1))

        y_veh = u_top + u_mid + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))
        y_trt = u_top + u_mid + delta + u_int + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))

        v_flat = y_veh.reshape(n_sims, -1)
        t_flat = y_trt.reshape(n_sims, -1)
        _, p_naive = stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)

        diff_plate = (y_trt.mean(axis=3) - y_veh.mean(axis=3)).reshape(n_sims, K * P)
        p_plate = stats.ttest_1samp(diff_plate, 0.0, axis=1)[1] if K * P >= 2 else np.full(n_sims, np.nan)

        diff_top = y_trt.mean(axis=(2, 3)) - y_veh.mean(axis=(2, 3))
        p_top = stats.ttest_1samp(diff_top, 0.0, axis=1)[1] if K >= 2 else np.full(n_sims, np.nan)

    elif design == "between_plate":
        u_top = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid_veh = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_mid_trt = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_int = rng.normal(0.0, sd_int, size=(n_sims, K, 1, 1))

        y_veh = u_top + u_mid_veh + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))
        y_trt = u_top + u_mid_trt + delta + u_int + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))

        v_flat = y_veh.reshape(n_sims, -1)
        t_flat = y_trt.reshape(n_sims, -1)
        _, p_naive = stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)

        pm_veh = y_veh.mean(axis=3).reshape(n_sims, K * P)
        pm_trt = y_trt.mean(axis=3).reshape(n_sims, K * P)
        p_plate = stats.ttest_ind(pm_trt, pm_veh, axis=1, equal_var=False)[1] if K * P >= 2 else np.full(n_sims, np.nan)

        diff_top = y_trt.mean(axis=(2, 3)) - y_veh.mean(axis=(2, 3))
        p_top = stats.ttest_1samp(diff_top, 0.0, axis=1)[1] if K >= 2 else np.full(n_sims, np.nan)
    else:
        raise ValueError(f"Unknown design: {design}")

    def rej(pvals: np.ndarray) -> float:
        valid = np.isfinite(pvals)
        return float(np.mean(pvals[valid] < alpha)) if np.any(valid) else float("nan")

    return {
        "n_top": K,
        "n_mid_per_top": P,
        "n_wells_per_cond_per_mid": W,
        "total_wells_per_cond": K * P * W,
        "design": design,
        "effect_sd": effect_sd,
        "var_top": var_top,
        "var_mid": var_mid,
        "var_resid": var_resid,
        "var_top_x_trt": var_top_x_trt,
        "reject_naive_well": rej(p_naive),
        "reject_plate_level": rej(p_plate),
        "reject_top_level": rej(p_top),
    }


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson two-sided (1 - alpha) confidence interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score two-sided (1 - alpha) confidence interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def build_reference_panel_ci_table(
    panel_sizes: Sequence[int] = (3, 5, 10, 15, 20, 30, 50),
    rates: Sequence[float] = (0.70, 0.80, 0.85, 0.90),
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Exact Clopper-Pearson and Wilson 95% CI widths for reference-compound panels (FDA §III.D)."""
    rows = []
    for n in panel_sizes:
        for rate in rates:
            k = int(round(rate * n))
            obs = k / n
            cp_lo, cp_hi = clopper_pearson_ci(k, n, alpha=alpha)
            w_lo, w_hi = wilson_ci(k, n, alpha=alpha)
            rows.append({
                "n_compounds": n,
                "target_rate": rate,
                "k_correct": k,
                "observed_rate": obs,
                "cp_ci_low": cp_lo,
                "cp_ci_high": cp_hi,
                "cp_ci_width": cp_hi - cp_lo,
                "wilson_ci_low": w_lo,
                "wilson_ci_high": w_hi,
                "wilson_ci_width": w_hi - w_lo,
            })
    return pd.DataFrame(rows)
