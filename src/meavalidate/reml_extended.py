"""Extended REML Mixed Models for Neural MEA Longitudinal & Random-Slope Designs.

Implements two biostatistical workhorses expected by regulatory & pharma teams (matching
R ``lme4``/``lmerTest``/``mmrm`` and ``SAS PROC MIXED``):

1. ``fit_correlated_random_slopes_reml`` — Correlated random intercept + slope LMM
   ``(1 + x | group)`` with unstructured 2x2 Cholesky-parameterized group covariance ``G``,
   exact profiled REML log-likelihood, group-level BLUPs, and Satterthwaite fixed-effect inference.
2. ``fit_mmrm_reml`` — Longitudinal Mixed Model for Repeated Measures (MMRM) across DIV / DPD
   timepoints with ``AR(1)`` (discrete or continuous-time spacing), Compound Symmetry (``CS``),
   and Unstructured (``UN``) within-unit residual covariance matrices, exact REML estimation,
   and Satterthwaite fixed-effect inference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.stats as stats

from meavalidate.variance_power import _build_block_structure


def _finite_diff_hessian(fn, theta: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Central second-order finite-difference Hessian of scalar function ``fn(theta)``."""
    k = len(theta)
    H = np.zeros((k, k), dtype=np.float64)
    f0 = float(fn(theta))
    steps = np.maximum(eps, eps * np.abs(theta))
    for i in range(k):
        ei = np.zeros(k, dtype=np.float64)
        ei[i] = steps[i]
        fp = float(fn(theta + ei))
        fm = float(fn(theta - ei))
        H[i, i] = (fp - 2.0 * f0 + fm) / (steps[i] ** 2)
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=np.float64)
            ej[j] = steps[j]
            fpp = float(fn(theta + ei + ej))
            fpm = float(fn(theta + ei - ej))
            fmp = float(fn(theta - ei + ej))
            fmm = float(fn(theta - ei - ej))
            val = (fpp - fpm - fmp + fmm) / (4.0 * steps[i] * steps[j])
            H[i, j] = val
            H[j, i] = val
    return H


def _satterthwaite_from_cov_fn(
    cov_fn,
    theta_hat: np.ndarray,
    reml_nll_fn,
    beta: np.ndarray,
    x_names: Sequence[str],
    df_max: float,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, Tuple[float, float]]]:
    """Compute exact Satterthwaite df, SE, t, p, and 95% CI from observed REML Hessian."""
    phi = np.asarray(cov_fn(theta_hat), dtype=np.float64)
    p = len(beta)
    k = len(theta_hat)

    # Observed REML information matrix I_obs = Hessian(reml_nll) w.r.t. variance parameters
    H = _finite_diff_hessian(reml_nll_fn, theta_hat, eps=1e-4)
    # Symmetrize and invert active PSD subspace safely
    H = 0.5 * (H + H.T)
    evals, evecs = sla.eigh(H)
    tol = max(1e-10, 1e-8 * float(np.max(np.abs(evals))) if k > 0 else 1e-10)
    inv_evals = np.where(evals > tol, 1.0 / np.maximum(evals, tol), 0.0)
    cov_theta = (evecs * inv_evals) @ evecs.T

    # Central finite-difference Jacobian dPhi / dtheta_j
    steps = np.maximum(1e-4, 1e-4 * np.abs(theta_hat))
    dphi = []
    for j in range(k):
        ej = np.zeros(k, dtype=np.float64)
        ej[j] = steps[j]
        ph_p = cov_fn(theta_hat + ej)
        ph_m = cov_fn(theta_hat - ej)
        dphi.append((ph_p - ph_m) / (2.0 * steps[j]))

    se_map: Dict[str, float] = {}
    df_map: Dict[str, float] = {}
    t_map: Dict[str, float] = {}
    p_map: Dict[str, float] = {}
    ci_map: Dict[str, Tuple[float, float]] = {}

    for i, nm in enumerate(x_names):
        var_i = max(float(phi[i, i]), 1e-30)
        se_i = math.sqrt(var_i)
        grad_v = np.array([float(dphi[j][i, i]) for j in range(k)], dtype=np.float64)
        denom = float(grad_v @ cov_theta @ grad_v)
        if denom > 1e-24 and math.isfinite(denom):
            df_i = float(np.clip(2.0 * (var_i ** 2) / denom, 1.0, max(1.0, df_max)))
        else:
            df_i = float(max(1.0, df_max))
        t_i = float(beta[i]) / se_i
        p_i = float(2.0 * stats.t.sf(abs(t_i), df=df_i))
        t_crit = float(stats.t.ppf(0.975, df=df_i))
        se_map[nm] = se_i
        df_map[nm] = df_i
        t_map[nm] = t_i
        p_map[nm] = p_i
        ci_map[nm] = (float(beta[i]) - t_crit * se_i, float(beta[i]) + t_crit * se_i)

    return phi, se_map, df_map, t_map, p_map, ci_map


@dataclass
class RandomSlopeREMLResult:
    """Result of correlated random-intercept + random-slope REML LMM ``(1 + slope | group)``."""

    endpoint: str
    group_col: str
    slope_col: str
    n_obs: int
    n_groups: int
    var_intercept: float
    var_slope: float
    cov_intercept_slope: float
    corr_intercept_slope: float
    var_residual: float
    reml_loglik: float
    converged: bool
    is_singular: bool
    fixed_effects: Dict[str, float]
    fixed_effect_se: Dict[str, float]
    fixed_effect_df: Dict[str, float]
    fixed_effect_t: Dict[str, float]
    fixed_effect_p: Dict[str, float]
    fixed_effect_ci95: Dict[str, Tuple[float, float]]
    fixed_effect_cov: np.ndarray
    blups: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def fixed_effects_summary(self) -> pd.DataFrame:
        rows = []
        for nm, est in self.fixed_effects.items():
            lo, hi = self.fixed_effect_ci95[nm]
            rows.append({
                "term": nm,
                "estimate": est,
                "se": self.fixed_effect_se[nm],
                "df_satterthwaite": self.fixed_effect_df[nm],
                "t_value": self.fixed_effect_t[nm],
                "p_value": self.fixed_effect_p[nm],
                "ci95_low": lo,
                "ci95_high": hi,
            })
        return pd.DataFrame(rows)


def fit_correlated_random_slopes_reml(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    group_col: str,
    slope_col: str,
    *,
    endpoint_label: Optional[str] = None,
    categorical_fixed_cols: Optional[Sequence[str]] = None,
    continuous_fixed_cols: Optional[Sequence[str]] = None,
    reference_levels: Optional[Dict[str, Any]] = None,
    drop_rank_deficient: bool = False,
) -> RandomSlopeREMLResult:
    """Fit Gaussian LMM with correlated random intercept and slope ``(1 + slope_col | group_col)``.

    Uses exact block-diagonal REML with Cholesky-parameterized unstructured 2x2 covariance
    ``G = sigma_e^2 * (L @ L.T)`` (internally standardizing ``slope_col`` for conditioning and
    back-transforming ``G`` and BLUPs identically to the original ``slope_col`` scale), followed
    by Satterthwaite fixed-effect inference from the observed REML Hessian.
    """
    if group_col not in df.columns or slope_col not in df.columns or y_col not in df.columns:
        raise ValueError("y_col, group_col, and slope_col must exist in df.")

    # Reuse _build_block_structure for rock-solid fixed-effect design matrix construction
    work = df.dropna(subset=[y_col, group_col, slope_col]).copy()
    slope_raw_all = pd.to_numeric(work[slope_col], errors="coerce").to_numpy(dtype=np.float64)
    work = work.loc[np.isfinite(slope_raw_all)].copy()

    cat_set = set(categorical_fixed_cols) if categorical_fixed_cols is not None else set()
    eff_cont: Optional[List[str]] = list(continuous_fixed_cols) if continuous_fixed_cols is not None else []
    if slope_col not in cat_set and slope_col not in eff_cont:
        eff_cont.append(slope_col)

    y, struct = _build_block_structure(
        work,
        y_col=y_col,
        fixed_cols=fixed_cols,
        vc_cols=[],
        categorical_fixed_cols=categorical_fixed_cols,
        continuous_fixed_cols=eff_cont or None,
        warn_unnested=False,
        reference_levels=reference_levels,
        drop_rank_deficient=drop_rank_deficient,
    )
    sub = work.loc[struct.obs_index]
    X_std = struct.X_full
    n, p = X_std.shape
    df_reml = n - p
    if df_reml <= 2:
        raise ValueError(f"Insufficient residual degrees of freedom (n={n}, p={p}).")

    x_s_raw = pd.to_numeric(sub[slope_col], errors="coerce").to_numpy(dtype=np.float64)
    s_mu = float(np.mean(x_s_raw))
    s_sd = float(np.std(x_s_raw))
    if s_sd <= 1e-12:
        raise ValueError(f"slope_col={slope_col!r} has zero variance across observations.")
    x_s_std = (x_s_raw - s_mu) / s_sd

    grp_series = sub[group_col].astype(str)
    grp_labels, grp_codes = np.unique(grp_series.to_numpy(), return_inverse=True)
    n_groups = len(grp_labels)
    if n_groups < 2:
        raise ValueError(f"Need at least 2 groups in {group_col!r}, got {n_groups}.")

    # Pre-slice group arrays for fast exact block REML evaluation
    groups_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for g in range(n_groups):
        idx = np.where(grp_codes == g)[0]
        Xg = X_std[idx]
        yg = y[idx]
        Zg = np.column_stack([np.ones(len(idx), dtype=np.float64), x_s_std[idx]])
        groups_data.append((idx, Xg, yg, Zg))

    y_msq = float(y @ y) / max(df_reml, 1)
    sigma_floor = max(float(np.finfo(np.float64).tiny), 1e-30 * max(y_msq, 1e-30))

    def _eval_profiled(l_params: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
        l0 = float(l_params[0])
        l1 = float(l_params[1])
        l2 = float(l_params[2])
        L = np.array([[l0, 0.0], [l1, l2]], dtype=np.float64)
        R = L @ L.T  # 2x2 PSD ratio matrix G / sigma_e^2

        logdet_H = 0.0
        XtHinvX = np.zeros((p, p), dtype=np.float64)
        XtHinvy = np.zeros(p, dtype=np.float64)
        Hinv_cache = []

        for _, Xg, yg, Zg in groups_data:
            ng = len(yg)
            # Woodbury identity on 2x2 inner system: H_g = I + Z_g L L^T Z_g^T
            ZL = Zg @ L  # (ng, 2)
            M = np.eye(2, dtype=np.float64) + ZL.T @ ZL  # 2x2 SPD!
            Lm = sla.cholesky(M, lower=True, check_finite=False)
            logdet_H += 2.0 * float(np.sum(np.log(np.diag(Lm))))

            # H_g^{-1} A = A - ZL M^{-1} (ZL^T A)
            ZLtX = ZL.T @ Xg
            ZLty = ZL.T @ yg
            W_X = sla.cho_solve((Lm, True), ZLtX, check_finite=False)
            W_y = sla.cho_solve((Lm, True), ZLty, check_finite=False)
            XtHinvX += Xg.T @ Xg - ZLtX.T @ W_X
            XtHinvy += Xg.T @ yg - ZLtX.T @ W_y
            Hinv_cache.append((Xg, yg, ZL, Lm, ZLtX, ZLty))

        Lx = sla.cholesky(XtHinvX, lower=True, check_finite=False)
        logdet_XtHinvX = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        beta_std = sla.cho_solve((Lx, True), XtHinvy, check_finite=False)

        quad = 0.0
        for Xg, yg, ZL, Lm, _, _ in Hinv_cache:
            rg = yg - Xg @ beta_std
            ZLtr = ZL.T @ rg
            Wr = sla.cho_solve((Lm, True), ZLtr, check_finite=False)
            quad += float(rg @ rg - ZLtr @ Wr)

        sigma_e2 = max(quad / df_reml, sigma_floor)
        nll = 0.5 * (
            logdet_H
            + logdet_XtHinvX
            + df_reml * (math.log(sigma_e2) + 1.0 + math.log(2.0 * math.pi))
        )
        return float(nll), float(sigma_e2), beta_std, XtHinvX

    def _obj(l_params: np.ndarray) -> float:
        try:
            val, _, _, _ = _eval_profiled(l_params)
            return val if math.isfinite(val) else 1e30
        except Exception:
            return 1e30

    bounds = [(0.0, 50.0), (-50.0, 50.0), (0.0, 50.0)]
    starts = [
        np.array([0.8, 0.0, 0.4], dtype=np.float64),
        np.array([1.2, 0.3, 0.6], dtype=np.float64),
        np.array([1.2, -0.3, 0.6], dtype=np.float64),
        np.array([0.2, 0.0, 0.1], dtype=np.float64),
    ]
    best_res = None
    for x0 in starts:
        res_opt = sopt.minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-9})
        if best_res is None or res_opt.fun < best_res.fun:
            best_res = res_opt

    assert best_res is not None
    l_hat = np.asarray(best_res.x, dtype=np.float64)
    nll_hat, sigma_e2_hat, beta_std_hat, _ = _eval_profiled(l_hat)
    L_hat = np.array([[l_hat[0], 0.0], [l_hat[1], l_hat[2]]], dtype=np.float64)
    G_std = sigma_e2_hat * (L_hat @ L_hat.T)

    # Exact back-transformation from standardized slope z = (x - mu)/sd to original slope x:
    # u0_std + u1_std * (x - mu)/sd = (u0_std - (mu/sd)*u1_std) + (u1_std / sd) * x  =>  u_orig = T @ u_std
    T_back = np.array([[1.0, -s_mu / s_sd], [0.0, 1.0 / s_sd]], dtype=np.float64)
    G_orig = T_back @ G_std @ T_back.T
    var_int = max(0.0, float(G_orig[0, 0]))
    var_slp = max(0.0, float(G_orig[1, 1]))
    cov_is = float(G_orig[0, 1])
    denom_corr = math.sqrt(max(var_int * var_slp, 0.0))
    corr_is = float(np.clip(cov_is / denom_corr, -1.0, 1.0)) if denom_corr > 1e-12 else 0.0
    is_singular = bool(l_hat[0] < 1e-5 or l_hat[2] < 1e-5 or abs(corr_is) > 0.9999)

    # Exact group BLUPs on original slope scale
    blups: Dict[str, Tuple[float, float]] = {}
    R_std = L_hat @ L_hat.T
    for g_idx, (_, Xg, yg, Zg) in enumerate(groups_data):
        rg = yg - Xg @ beta_std_hat
        ZL = Zg @ L_hat
        M = np.eye(2, dtype=np.float64) + ZL.T @ ZL
        Lm = sla.cholesky(M, lower=True, check_finite=False)
        # H_g^{-1} r_g
        Hinv_r = rg - ZL @ sla.cho_solve((Lm, True), ZL.T @ rg, check_finite=False)
        u_std = R_std @ (Zg.T @ Hinv_r)
        u_orig = T_back @ u_std
        blups[str(grp_labels[g_idx])] = (float(u_orig[0]), float(u_orig[1]))

    # Exact affine back-transformation for fixed effects (if continuous predictors were centered/scaled)
    A_inv = struct.x_transform_A_inv
    logdet_A = float(struct.x_transform_logdet)
    beta_orig = (A_inv @ beta_std_hat) if A_inv is not None else beta_std_hat

    # Unprofiled REML NLL and fixed-effect covariance as functions of full theta = (l0, l1, l2, log_sigma_e2)
    def _full_cov_and_nll(theta: np.ndarray) -> Tuple[np.ndarray, float]:
        l0, l1, l2, log_se2 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        se2 = math.exp(np.clip(log_se2, -40.0, 40.0))
        Lt = np.array([[l0, 0.0], [l1, l2]], dtype=np.float64)
        logdet_H = 0.0
        XtHinvX = np.zeros((p, p), dtype=np.float64)
        XtHinvy = np.zeros(p, dtype=np.float64)
        cache_t = []
        for _, Xg, yg, Zg in groups_data:
            ZL = Zg @ Lt
            M = np.eye(2, dtype=np.float64) + ZL.T @ ZL
            Lm = sla.cholesky(M, lower=True, check_finite=False)
            logdet_H += 2.0 * float(np.sum(np.log(np.diag(Lm))))
            ZLtX = ZL.T @ Xg
            ZLty = ZL.T @ yg
            W_X = sla.cho_solve((Lm, True), ZLtX, check_finite=False)
            W_y = sla.cho_solve((Lm, True), ZLty, check_finite=False)
            XtHinvX += Xg.T @ Xg - ZLtX.T @ W_X
            XtHinvy += Xg.T @ yg - ZLtX.T @ W_y
            cache_t.append((Xg, yg, ZL, Lm))
        Lx = sla.cholesky(XtHinvX, lower=True, check_finite=False)
        logdet_XtHinvX = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        b_t = sla.cho_solve((Lx, True), XtHinvy, check_finite=False)
        quad = 0.0
        for Xg, yg, ZL, Lm in cache_t:
            rg = yg - Xg @ b_t
            ZLtr = ZL.T @ rg
            Wr = sla.cho_solve((Lm, True), ZLtr, check_finite=False)
            quad += float(rg @ rg - ZLtr @ Wr)
        nll_u = 0.5 * (
            logdet_H
            + logdet_XtHinvX
            + df_reml * math.log(se2)
            + quad / se2
            + df_reml * math.log(2.0 * math.pi)
        ) + logdet_A
        phi_std = se2 * sla.cho_solve((Lx, True), np.eye(p, dtype=np.float64), check_finite=False)
        phi_orig = (A_inv @ phi_std @ A_inv.T) if A_inv is not None else phi_std
        return phi_orig, float(nll_u)

    theta_hat = np.array([l_hat[0], l_hat[1], l_hat[2], math.log(sigma_e2_hat)], dtype=np.float64)
    phi_orig, se_map, df_map, t_map, p_map, ci_map = _satterthwaite_from_cov_fn(
        lambda th: _full_cov_and_nll(th)[0],
        theta_hat,
        lambda th: _full_cov_and_nll(th)[1],
        beta_orig,
        struct.x_names,
        df_max=float(df_reml),
    )

    reml_ll_orig = -(nll_hat + logdet_A)
    return RandomSlopeREMLResult(
        endpoint=endpoint_label or y_col,
        group_col=group_col,
        slope_col=slope_col,
        n_obs=n,
        n_groups=n_groups,
        var_intercept=var_int,
        var_slope=var_slp,
        cov_intercept_slope=cov_is,
        corr_intercept_slope=corr_is,
        var_residual=float(sigma_e2_hat),
        reml_loglik=float(reml_ll_orig),
        converged=bool(best_res.success),
        is_singular=is_singular,
        fixed_effects={nm: float(val) for nm, val in zip(struct.x_names, beta_orig)},
        fixed_effect_se=se_map,
        fixed_effect_df=df_map,
        fixed_effect_t=t_map,
        fixed_effect_p=p_map,
        fixed_effect_ci95=ci_map,
        fixed_effect_cov=phi_orig,
        blups=blups,
    )


@dataclass
class MMRMResult:
    """Result of longitudinal Mixed Model for Repeated Measures (MMRM) REML fit."""

    endpoint: str
    unit_col: str
    time_col: str
    cov_structure: str
    n_obs: int
    n_units: int
    time_levels: List[Any]
    rho: Optional[float]
    sigma2_resid: float
    visit_cov_matrix: np.ndarray
    reml_loglik: float
    converged: bool
    fixed_effects: Dict[str, float]
    fixed_effect_se: Dict[str, float]
    fixed_effect_df: Dict[str, float]
    fixed_effect_t: Dict[str, float]
    fixed_effect_p: Dict[str, float]
    fixed_effect_ci95: Dict[str, Tuple[float, float]]
    fixed_effect_cov: np.ndarray

    def fixed_effects_summary(self) -> pd.DataFrame:
        rows = []
        for nm, est in self.fixed_effects.items():
            lo, hi = self.fixed_effect_ci95[nm]
            rows.append({
                "term": nm,
                "estimate": est,
                "se": self.fixed_effect_se[nm],
                "df_satterthwaite": self.fixed_effect_df[nm],
                "t_value": self.fixed_effect_t[nm],
                "p_value": self.fixed_effect_p[nm],
                "ci95_low": lo,
                "ci95_high": hi,
            })
        return pd.DataFrame(rows)


def fit_mmrm_reml(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    unit_col: str,
    time_col: str,
    *,
    cov_structure: str = "ar1",
    continuous_time: bool = False,
    endpoint_label: Optional[str] = None,
    categorical_fixed_cols: Optional[Sequence[str]] = None,
    continuous_fixed_cols: Optional[Sequence[str]] = None,
    reference_levels: Optional[Dict[str, Any]] = None,
    drop_rank_deficient: bool = False,
) -> MMRMResult:
    """Fit longitudinal Mixed Model for Repeated Measures (MMRM) via exact REML.

    Models repeated measurements on biological units (e.g., individual MEA wells or organoids)
    across longitudinal DIV/DPD visits with structured within-unit residual covariance ``R_i``:
      - ``cov_structure="ar1"``: First-order autoregressive ``R[a, b] = rho ** |d(a, b)|``
        (with ``d`` equal to integer visit index difference, or actual numeric ``time_col``
        spacing when ``continuous_time=True``).
      - ``cov_structure="cs"``: Compound Symmetry ``R[a, b] = rho`` for ``a != b``.
      - ``cov_structure="un"``: Unstructured SPD visit covariance matrix (``T <= 10`` visits;
        matches R ``mmrm`` / ``SAS PROC MIXED TYPE=UN``).
    """
    cov_s = cov_structure.lower()
    if cov_s not in ("ar1", "cs", "un"):
        raise ValueError(f"Unsupported cov_structure={cov_structure!r}; choose 'ar1', 'cs', or 'un'.")
    if unit_col not in df.columns or time_col not in df.columns or y_col not in df.columns:
        raise ValueError("y_col, unit_col, and time_col must exist in df.")

    work = df.dropna(subset=[y_col, unit_col, time_col]).copy()
    y, struct = _build_block_structure(
        work,
        y_col=y_col,
        fixed_cols=fixed_cols,
        vc_cols=[],
        categorical_fixed_cols=categorical_fixed_cols,
        continuous_fixed_cols=continuous_fixed_cols,
        warn_unnested=False,
        reference_levels=reference_levels,
        drop_rank_deficient=drop_rank_deficient,
    )
    sub = work.loc[struct.obs_index]
    X_std = struct.X_full
    n, p = X_std.shape
    df_reml = n - p
    if df_reml <= 2:
        raise ValueError(f"Insufficient residual degrees of freedom (n={n}, p={p}).")

    t_series = sub[time_col]
    if pd.api.types.is_numeric_dtype(t_series):
        time_levels = sorted(t_series.unique().tolist())
        t_to_idx = {v: i for i, v in enumerate(time_levels)}
        t_idx_all = np.array([t_to_idx[v] for v in t_series.to_numpy()], dtype=np.int64)
        t_num_levels = np.asarray(time_levels, dtype=np.float64)
    else:
        time_levels = sorted(t_series.astype(str).unique().tolist())
        t_to_idx = {v: i for i, v in enumerate(time_levels)}
        t_idx_all = np.array([t_to_idx[str(v)] for v in t_series.to_numpy()], dtype=np.int64)
        t_num_levels = np.arange(len(time_levels), dtype=np.float64)

    T = len(time_levels)
    if T < 2:
        raise ValueError(f"MMRM requires at least 2 distinct timepoints in {time_col!r}, got {T}.")
    if cov_s == "un" and T > 10:
        raise ValueError(f"Unstructured MMRM ('un') supports at most 10 visits (got {T}); use 'ar1' or 'cs'.")

    unit_labels, unit_codes = np.unique(sub[unit_col].astype(str).to_numpy(), return_inverse=True)
    n_units = len(unit_labels)
    if n_units < 2:
        raise ValueError(f"MMRM requires at least 2 independent units in {unit_col!r}, got {n_units}.")

    # Build unit blocks and validate no duplicate (unit, time) measurements
    units_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for u in range(n_units):
        idx = np.where(unit_codes == u)[0]
        t_u = t_idx_all[idx]
        if len(np.unique(t_u)) != len(t_u):
            raise ValueError(
                f"Duplicate timepoint detected for unit {unit_labels[u]!r} in column {time_col!r}. "
                "Aggregate or assign unique visit indices before fitting MMRM."
            )
        order = np.argsort(t_u)
        idx = idx[order]
        units_data.append((X_std[idx], y[idx], t_idx_all[idx]))

    # Pairwise time distances for AR(1)
    if continuous_time:
        diffs_full = np.abs(t_num_levels[:, None] - t_num_levels[None, :])
        pos_steps = diffs_full[diffs_full > 0]
        dt_scale = float(np.min(pos_steps)) if len(pos_steps) > 0 else 1.0
        dist_mat = diffs_full / max(dt_scale, 1e-12)
    else:
        grid_i = np.arange(T, dtype=np.float64)
        dist_mat = np.abs(grid_i[:, None] - grid_i[None, :])

    y_msq = float(y @ y) / max(df_reml, 1)
    sigma_floor = max(float(np.finfo(np.float64).tiny), 1e-30 * max(y_msq, 1e-30))

    def _build_R_full(params: np.ndarray) -> np.ndarray:
        if cov_s == "ar1":
            rho = float(params[0])
            if continuous_time:
                rho = max(1e-6, min(0.995, rho))
            return np.power(rho, dist_mat)
        if cov_s == "cs":
            rho = float(params[0])
            R = np.full((T, T), rho, dtype=np.float64)
            np.fill_diagonal(R, 1.0)
            return R
        # Unstructured lower-triangular Cholesky with unit-normalized (0,0) = 1.0 (overall scale is sigma^2)
        L = np.zeros((T, T), dtype=np.float64)
        L[0, 0] = 1.0
        pos = 0
        for r in range(1, T):
            for c in range(r):
                L[r, c] = float(params[pos])
                pos += 1
            L[r, r] = math.exp(float(np.clip(params[pos], -8.0, 8.0)))
            pos += 1
        return L @ L.T

    def _eval_mmrm_profiled(params: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
        R_full = _build_R_full(params)
        logdet_R = 0.0
        XtRinvX = np.zeros((p, p), dtype=np.float64)
        XtRinvy = np.zeros(p, dtype=np.float64)
        unit_chol = []
        for Xu, yu, tu in units_data:
            Ru = R_full[np.ix_(tu, tu)]
            Lu = sla.cholesky(Ru, lower=True, check_finite=False)
            logdet_R += 2.0 * float(np.sum(np.log(np.diag(Lu))))
            RinvX = sla.cho_solve((Lu, True), Xu, check_finite=False)
            Rinvy = sla.cho_solve((Lu, True), yu, check_finite=False)
            XtRinvX += Xu.T @ RinvX
            XtRinvy += Xu.T @ Rinvy
            unit_chol.append((Xu, yu, Lu))
        Lx = sla.cholesky(XtRinvX, lower=True, check_finite=False)
        logdet_XtRinvX = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        beta_std = sla.cho_solve((Lx, True), XtRinvy, check_finite=False)
        quad = 0.0
        for Xu, yu, Lu in unit_chol:
            ru = yu - Xu @ beta_std
            quad += float(ru @ sla.cho_solve((Lu, True), ru, check_finite=False))
        sigma2 = max(quad / df_reml, sigma_floor)
        nll = 0.5 * (
            logdet_R
            + logdet_XtRinvX
            + df_reml * (math.log(sigma2) + 1.0 + math.log(2.0 * math.pi))
        )
        return float(nll), float(sigma2), beta_std, R_full

    def _obj(params: np.ndarray) -> float:
        try:
            v, _, _, _ = _eval_mmrm_profiled(params)
            return v if math.isfinite(v) else 1e30
        except Exception:
            return 1e30

    if cov_s == "ar1":
        lo_rho = 1e-4 if continuous_time else -0.985
        hi_rho = 0.985
        res_1d = sopt.minimize_scalar(lambda r: _obj(np.array([r])), bounds=(lo_rho, hi_rho), method="bounded", options={"xatol": 1e-9})
        p_hat = np.array([float(res_1d.x)], dtype=np.float64)
        converged = bool(res_1d.success)
    elif cov_s == "cs":
        lo_rho = -1.0 / (T - 1.0) + 1e-3
        hi_rho = 0.995
        res_1d = sopt.minimize_scalar(lambda r: _obj(np.array([r])), bounds=(lo_rho, hi_rho), method="bounded", options={"xatol": 1e-9})
        p_hat = np.array([float(res_1d.x)], dtype=np.float64)
        converged = bool(res_1d.success)
    else:
        n_un_params = T * (T + 1) // 2 - 1
        x0 = np.zeros(n_un_params, dtype=np.float64)
        res_un = sopt.minimize(_obj, x0, method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-8})
        p_hat = np.asarray(res_un.x, dtype=np.float64)
        converged = bool(res_un.success)

    nll_hat, sigma2_hat, beta_std_hat, R_full_hat = _eval_mmrm_profiled(p_hat)
    visit_cov = sigma2_hat * R_full_hat
    rho_out = float(p_hat[0]) if cov_s in ("ar1", "cs") else None

    A_inv = struct.x_transform_A_inv
    logdet_A = float(struct.x_transform_logdet)
    beta_orig = (A_inv @ beta_std_hat) if A_inv is not None else beta_std_hat

    def _full_cov_and_nll(theta: np.ndarray) -> Tuple[np.ndarray, float]:
        par = theta[:-1]
        se2 = math.exp(float(np.clip(theta[-1], -40.0, 40.0)))
        R_full = _build_R_full(par)
        logdet_R = 0.0
        XtRinvX = np.zeros((p, p), dtype=np.float64)
        XtRinvy = np.zeros(p, dtype=np.float64)
        cache_u = []
        for Xu, yu, tu in units_data:
            Ru = R_full[np.ix_(tu, tu)]
            Lu = sla.cholesky(Ru, lower=True, check_finite=False)
            logdet_R += 2.0 * float(np.sum(np.log(np.diag(Lu))))
            RinvX = sla.cho_solve((Lu, True), Xu, check_finite=False)
            Rinvy = sla.cho_solve((Lu, True), yu, check_finite=False)
            XtRinvX += Xu.T @ RinvX
            XtRinvy += Xu.T @ Rinvy
            cache_u.append((Xu, yu, Lu))
        Lx = sla.cholesky(XtRinvX, lower=True, check_finite=False)
        logdet_XtRinvX = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        b_t = sla.cho_solve((Lx, True), XtRinvy, check_finite=False)
        quad = 0.0
        for Xu, yu, Lu in cache_u:
            ru = yu - Xu @ b_t
            quad += float(ru @ sla.cho_solve((Lu, True), ru, check_finite=False))
        nll_u = 0.5 * (
            logdet_R
            + logdet_XtRinvX
            + df_reml * math.log(se2)
            + quad / se2
            + df_reml * math.log(2.0 * math.pi)
        ) + logdet_A
        phi_std = se2 * sla.cho_solve((Lx, True), np.eye(p, dtype=np.float64), check_finite=False)
        phi_orig = (A_inv @ phi_std @ A_inv.T) if A_inv is not None else phi_std
        return phi_orig, float(nll_u)

    theta_hat = np.concatenate([p_hat, [math.log(sigma2_hat)]])
    phi_orig, se_map, df_map, t_map, p_map, ci_map = _satterthwaite_from_cov_fn(
        lambda th: _full_cov_and_nll(th)[0],
        theta_hat,
        lambda th: _full_cov_and_nll(th)[1],
        beta_orig,
        struct.x_names,
        df_max=float(df_reml),
    )

    return MMRMResult(
        endpoint=endpoint_label or y_col,
        unit_col=unit_col,
        time_col=time_col,
        cov_structure=cov_s,
        n_obs=n,
        n_units=n_units,
        time_levels=time_levels,
        rho=rho_out,
        sigma2_resid=float(sigma2_hat),
        visit_cov_matrix=visit_cov,
        reml_loglik=float(-(nll_hat + logdet_A)),
        converged=converged,
        fixed_effects={nm: float(val) for nm, val in zip(struct.x_names, beta_orig)},
        fixed_effect_se=se_map,
        fixed_effect_df=df_map,
        fixed_effect_t=t_map,
        fixed_effect_p=p_map,
        fixed_effect_ci95=ci_map,
        fixed_effect_cov=phi_orig,
    )
