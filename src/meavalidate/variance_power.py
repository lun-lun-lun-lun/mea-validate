"""Part 1: Crossed/nested REML variance-component estimation (with exact analytical
REML gradients and automatic connected-component block Cholesky), parametric bootstrap CIs,
nested Monte Carlo power & Type-I error simulation (including exact balanced REML mixed-model
inference), and exact binomial reference-panel precision tables mapped to the March 2026
FDA CDER NAMs Draft Guidance (FDA-2025-D-6131) and ISTAND DDT-IST-000074.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.stats as stats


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
    statsmodels_converged: Optional[bool] = None
    statsmodels_loglik: Optional[float] = None
    statsmodels_warnings: Optional[List[str]] = None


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


def _is_categorical_fixed(
    s: pd.Series,
    col_name: str,
    categorical_fixed_cols: Optional[Sequence[str]],
) -> bool:
    if categorical_fixed_cols is not None:
        return col_name in categorical_fixed_cols
    return not (pd.api.types.is_numeric_dtype(s) and s.nunique() > 10)


def _build_block_structure(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    vc_cols: Sequence[str],
    categorical_fixed_cols: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, _BlockStructure]:
    """Build fixed-effect design matrix X and partition observations into disjoint
    connected components induced by the random-effect grouping factors.

    Fixed-effect typing rule when `categorical_fixed_cols` is None:
      - Numeric columns with > 10 unique values are treated as continuous linear covariates.
      - Non-numeric columns or numeric columns with <= 10 unique values are dummy-encoded.
    Pass `categorical_fixed_cols` explicitly to override this heuristic.
    """
    cols_needed = [y_col] + list(fixed_cols) + list(vc_cols)
    sub = df[cols_needed].dropna().copy()
    y_num = pd.to_numeric(sub[y_col], errors="coerce")
    finite_mask = np.isfinite(y_num.to_numpy(dtype=np.float64))

    # Filter non-finite values on continuous numeric fixed covariates as well
    for fc in fixed_cols:
        if not _is_categorical_fixed(sub[fc], fc, categorical_fixed_cols):
            fc_num = pd.to_numeric(sub[fc], errors="coerce")
            finite_mask &= np.isfinite(fc_num.to_numpy(dtype=np.float64))

    sub = sub.loc[finite_mask].copy()
    y = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=np.float64)
    n = len(y)

    x_parts = [np.ones((n, 1), dtype=np.float64)]
    x_names = ["Intercept"]
    for fc in fixed_cols:
        s = sub[fc]
        if not _is_categorical_fixed(s, fc, categorical_fixed_cols):
            x_parts.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64).reshape(-1, 1))
            x_names.append(fc)
        else:
            dummies = pd.get_dummies(s.astype(str), prefix=fc, drop_first=True, dtype=np.float64)
            if dummies.shape[1] > 0:
                x_parts.append(dummies.to_numpy(dtype=np.float64))
                x_names.extend(dummies.columns.tolist())
    X = np.hstack(x_parts)
    p = X.shape[1]

    if n <= p:
        raise ValueError(
            f"Insufficient observations (n={n}) for p={p} fixed-effect parameters in REML fit."
        )
    if np.linalg.matrix_rank(X) < p:
        raise ValueError(
            f"Fixed-effect design matrix X is rank-deficient (rank={np.linalg.matrix_rank(X)} < p={p})."
        )

    # Factorize each random-effect column and find connected components of observations
    codes_list: List[np.ndarray] = []
    counts: Dict[str, int] = {}
    adj_rows: List[int] = []
    adj_cols: List[int] = []
    for vc in vc_cols:
        codes, uniques = pd.factorize(sub[vc].astype(str), sort=True)
        codes_list.append(codes)
        counts[vc] = len(uniques)
        # Connect each observation in a group to the first observation of that group
        first_idx = np.full(len(uniques), -1, dtype=np.int64)
        for obs_i, g in enumerate(codes):
            if first_idx[g] == -1:
                first_idx[g] = obs_i
            else:
                adj_rows.append(first_idx[g])
                adj_cols.append(obs_i)

    if len(vc_cols) == 0:
        blocks = [(np.arange(n, dtype=np.int64), X, [], [])]
    else:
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
        p=p,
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
    """Exact textbook profiled REML NLL (including 0.5*(n-p)*log(2*pi) constant)
    and analytical gradient w.r.t. variance ratios r_m = sigma_m^2 / sigma_e^2 >= 0.

    Exploits block-diagonal structure across disjoint connected components for O(sum n_b^3) speed.
    """
    m = len(struct.vc_cols)
    p = struct.p
    df_reml = struct.n - p

    if m == 0:
        XtX = struct.X_full.T @ struct.X_full
        L_x = sla.cholesky(XtX, lower=True, check_finite=False)
        logdet_XtX = 2.0 * float(np.sum(np.log(np.diag(L_x))))
        beta = sla.cho_solve((L_x, True), struct.X_full.T @ y, check_finite=False)
        resid = y - struct.X_full @ beta
        quad = float(resid @ resid)
        sigma_e2 = max(quad / df_reml, 1e-12)
        nll = 0.5 * (logdet_XtX + df_reml * (np.log(sigma_e2) + 1.0 + np.log(2.0 * np.pi)))
        return float(nll), np.zeros(0, dtype=np.float64), float(sigma_e2), beta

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

    quad = 0.0
    tr_P_K = np.zeros(m, dtype=np.float64)
    quad_K = np.zeros(m, dtype=np.float64)

    for idx, L_b, Linv_X, Linv_y, Z_b_list in block_cache:
        Linv_r = Linv_y - Linv_X @ beta
        quad += float(Linv_r @ Linv_r)
        if need_grad:
            Py_b = sla.solve_triangular(L_b, Linv_r, lower=True, trans="T", check_finite=False)
            W_b = sla.solve_triangular(L_x, Linv_X.T, lower=True, check_finite=False).T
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
    nll = 0.5 * (logdet_H + logdet_XtHinvX + df_reml * (np.log(sigma_e2) + 1.0 + np.log(2.0 * np.pi)))
    grad = 0.5 * (tr_P_K - quad_K / sigma_e2) if need_grad else np.zeros(m)
    return float(nll), grad, float(sigma_e2), beta


def _fit_from_struct(
    y: np.ndarray,
    struct: _BlockStructure,
    starts: Sequence[np.ndarray],
    maxiter: int = 200,
) -> Tuple[np.ndarray, float, float, np.ndarray, bool]:
    m = len(struct.vc_cols)
    if m == 0:
        nll, _, sigma_e2, beta = _profile_reml_nll_and_grad(np.zeros(0), y, struct, need_grad=False)
        return np.zeros(0, dtype=np.float64), nll, sigma_e2, beta, True

    bounds = [(0.0, 1e6)] * m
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
    converged = bool(best.success) and np.isfinite(nll) and nll < 1e17
    return ratios, nll, sigma_e2, beta, converged


def fit_reml_variance_components(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    vc_cols: Sequence[str],
    endpoint_label: Optional[str] = None,
    cross_check_statsmodels: bool = True,
    categorical_fixed_cols: Optional[Sequence[str]] = None,
) -> VarianceComponentResult:
    """Fit exact crossed/nested REML variance components via block-Cholesky analytical-gradient REML."""
    y, struct = _build_block_structure(
        df, y_col, fixed_cols, vc_cols, categorical_fixed_cols=categorical_fixed_cols
    )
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
    sm_converged: Optional[bool] = None
    sm_loglik: Optional[float] = None
    sm_warnings: Optional[List[str]] = None

    if cross_check_statsmodels and m > 0:
        try:
            import statsmodels.formula.api as smf

            cols_needed = [y_col] + list(fixed_cols) + list(vc_cols)
            sub = df[cols_needed].dropna().copy()
            y_num = pd.to_numeric(sub[y_col], errors="coerce")
            finite_mask = np.isfinite(y_num.to_numpy(dtype=np.float64))
            for fc in fixed_cols:
                if not _is_categorical_fixed(sub[fc], fc, categorical_fixed_cols):
                    fc_num = pd.to_numeric(sub[fc], errors="coerce")
                    finite_mask &= np.isfinite(fc_num.to_numpy(dtype=np.float64))
            sub = sub.loc[finite_mask].copy()
            sub["_grp"] = "all"
            sub["_y_val"] = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=np.float64)

            rhs_terms = []
            for fc in fixed_cols:
                if not _is_categorical_fixed(sub[fc], fc, categorical_fixed_cols):
                    rhs_terms.append(f"Q('{fc}')")
                else:
                    rhs_terms.append(f"C(Q('{fc}'))")
            rhs = " + ".join(rhs_terms) if rhs_terms else "1"
            vc_form = {vc: f"0 + C(Q('{vc}'))" for vc in vc_cols}

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = smf.mixedlm(
                    f"_y_val ~ {rhs}",
                    data=sub,
                    groups=sub["_grp"],
                    re_formula="0",
                    vc_formula=vc_form,
                )
                fit = model.fit(reml=True, method="lbfgs", disp=False)

            # Map using statsmodels' exact internal vc ordering (alphabetical exog_vc.names),
            # NOT positional vc_cols order!
            vc_names_sm = list(model.exog_vc.names)
            sm_vars = {vc: float(val) for vc, val in zip(vc_names_sm, fit.vcomp)}
            sm_vars["residual"] = float(fit.scale)
            sm_converged = bool(fit.converged)
            sm_loglik = float(fit.llf)
            sm_warnings = [str(w.message) for w in caught]
        except Exception as exc:
            sm_vars = None
            sm_converged = False
            sm_loglik = None
            sm_warnings = [f"{type(exc).__name__}: {exc}"]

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
        statsmodels_converged=sm_converged,
        statsmodels_loglik=sm_loglik,
        statsmodels_warnings=sm_warnings,
    )


def bootstrap_variance_components(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    vc_cols: Sequence[str],
    fit_res: VarianceComponentResult,
    n_boot: int = 500,
    seed: int = 20261218,
    categorical_fixed_cols: Optional[Sequence[str]] = None,
    composite_sums: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, Tuple[float, float]]:
    """Fast exact parametric bootstrap 95% CIs for ICCs respecting empirical block structure.

    Parameters
    ----------
    composite_sums : optional mapping {output_name: [vc_name_1, vc_name_2, ...]}
        Computes exact replicate-level bootstrap 95% CIs for arbitrary linear sums of
        ICC shares (e.g., ``{"batch_plus_plate": ["batch_uid", "plate_number"],
        "non_well_total": vc_cols}``) inside every bootstrap draw rather than summing
        marginal CIs.
    """
    if len(vc_cols) == 0:
        out: Dict[str, Tuple[float, float]] = {"residual": (1.0, 1.0)}
        if composite_sums:
            for cname, members in composite_sums.items():
                val = 1.0 if "residual" in members else 0.0
                out[cname] = (val, val)
        return out

    _, struct = _build_block_structure(
        df, y_col, fixed_cols, vc_cols, categorical_fixed_cols=categorical_fixed_cols
    )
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
    r_fallback = np.full(len(vc_cols), 0.2, dtype=np.float64)
    bounds = [(0.0, 1e6)] * len(vc_cols)

    boot_iccs: Dict[str, List[float]] = {k: [] for k in fit_res.vc_names}
    if composite_sums:
        for cname, members in composite_sums.items():
            for m in members:
                if m not in fit_res.vc_names:
                    raise ValueError(f"Unknown VC '{m}' in composite_sums['{cname}']; valid: {fit_res.vc_names}")
            boot_iccs[cname] = []

    n_failed = 0
    for _ in range(n_boot):
        y_b = mu_hat.copy()
        for idx, L_b in block_chols:
            y_b[idx] += L_b @ rng.standard_normal(len(idx))
        res_b = sopt.minimize(
            lambda r: _profile_reml_nll_and_grad(r, y_b, struct, need_grad=True)[:2],
            x0=r_init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-8, "gtol": 1e-5, "maxiter": 100},
        )
        if not (res_b.success and np.isfinite(res_b.fun) and res_b.fun < 1e17):
            res_b = sopt.minimize(
                lambda r: _profile_reml_nll_and_grad(r, y_b, struct, need_grad=True)[:2],
                x0=r_fallback,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"ftol": 1e-8, "gtol": 1e-5, "maxiter": 200},
            )
        if not (res_b.success and np.isfinite(res_b.fun) and res_b.fun < 1e17):
            n_failed += 1
            continue
        r_b = np.maximum(res_b.x, 0.0)
        denom = 1.0 + float(np.sum(r_b))
        rep_icc = {vc: float(rv / denom) for vc, rv in zip(vc_cols, r_b)}
        rep_icc["residual"] = float(1.0 / denom)
        for k in fit_res.vc_names:
            boot_iccs[k].append(rep_icc[k])
        if composite_sums:
            for cname, members in composite_sums.items():
                boot_iccs[cname].append(float(sum(rep_icc[m] for m in members)))

    if n_failed > 0:
        warnings.warn(
            f"bootstrap_variance_components: {n_failed}/{n_boot} resamples failed to converge and were skipped.",
            RuntimeWarning,
            stacklevel=2,
        )

    ci: Dict[str, Tuple[float, float]] = {}
    for k, vals in boot_iccs.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            ci[k] = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
        else:
            ci[k] = (float("nan"), float("nan"))
    return ci


def _two_sided_t_pvals(t_stat: np.ndarray, df: np.ndarray | float) -> np.ndarray:
    return 2.0 * stats.t.sf(np.abs(t_stat), df=df)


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
    """Monte Carlo power & Type-I error simulation for a 3-level nested MEA experiment.

    Designs:
      - 'within_plate': K top units x P plates/top; drug & vehicle share each plate
        (total_plates = K * P; total_wells_per_cond = K * P * W).
      - 'between_plate': K top units x P plates PER ARM per top (drug & vehicle share
        top-level donor/date u_top, on separate plates; total_plates = 2 * K * P;
        total_wells_per_cond = K * P * W).
      - 'unpaired_top': K vehicle top units + K separate drug top units x P plates/top
        (completely unpaired across donors/culture dates; total_plates = 2 * K * P;
        total_wells_per_cond = K * P * W).

    Inference methods returned:
      - reject_naive_well: Well-level Welch t-test ignoring hierarchical clustering.
      - reject_plate_level: Plate-level inference (paired diff for within_plate;
        top-block-adjusted plate ANOVA for between_plate; unpaired Welch for unpaired_top).
      - reject_top_level: Conservative top-level cluster t-test (df = K - 1 paired, or
        Welch for unpaired_top). Calibrated at alpha even with arbitrary var_top_x_trt.
      - reject_reml_lmm: Exact closed-form balanced-design REML mixed-model test
        respecting non-negative variance boundary constraints (pools within-top plate
        degrees of freedom whenever REML estimates the higher-level interaction/top
        variance component at zero).
    """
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
        total_plates = K * P
        u_top = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_int = rng.normal(0.0, sd_int, size=(n_sims, K, 1, 1))

        y_veh = u_top + u_mid + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))
        y_trt = u_top + u_mid + delta + u_int + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))

        v_flat = y_veh.reshape(n_sims, -1)
        t_flat = y_trt.reshape(n_sims, -1)
        _, p_naive = stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)

        diff_kp = y_trt.mean(axis=3) - y_veh.mean(axis=3)  # (n_sims, K, P)
        diff_plate = diff_kp.reshape(n_sims, K * P)
        p_plate = stats.ttest_1samp(diff_plate, 0.0, axis=1)[1] if K * P >= 2 else np.full(n_sims, np.nan)

        diff_k = diff_kp.mean(axis=2)  # (n_sims, K)
        p_top = stats.ttest_1samp(diff_k, 0.0, axis=1)[1] if K >= 2 else np.full(n_sims, np.nan)

        # Exact balanced REML LMM on plate differences D_{kp} = delta + u_int_k + e_{kp}
        if K >= 2 and P >= 2:
            grand = diff_kp.mean(axis=(1, 2))
            ms_top = P * np.sum((diff_k - grand[:, None]) ** 2, axis=1) / (K - 1)
            ms_mid = np.sum((diff_kp - diff_k[:, :, None]) ** 2, axis=(1, 2)) / (K * (P - 1))
            use_top = ms_top >= ms_mid
            ms_pool = ((K - 1) * ms_top + K * (P - 1) * ms_mid) / (K * P - 1)
            se2 = np.where(use_top, ms_top / (K * P), ms_pool / (K * P))
            df_lmm = np.where(use_top, float(K - 1), float(K * P - 1))
            t_lmm = grand / np.sqrt(np.maximum(se2, 1e-30))
            p_reml = _two_sided_t_pvals(t_lmm, df_lmm)
        elif K >= 2:
            p_reml = p_top
        elif K * P >= 2:
            p_reml = p_plate
        else:
            p_reml = np.full(n_sims, np.nan)

    elif design == "between_plate":
        total_plates = 2 * K * P
        u_top = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid_veh = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_mid_trt = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_int = rng.normal(0.0, sd_int, size=(n_sims, K, 1, 1))

        y_veh = u_top + u_mid_veh + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))
        y_trt = u_top + u_mid_trt + delta + u_int + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))

        v_flat = y_veh.reshape(n_sims, -1)
        t_flat = y_trt.reshape(n_sims, -1)
        _, p_naive = stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)

        m_veh = y_veh.mean(axis=3)  # (n_sims, K, P)
        m_trt = y_trt.mean(axis=3)  # (n_sims, K, P)
        km_veh = m_veh.mean(axis=2)  # (n_sims, K)
        km_trt = m_trt.mean(axis=2)  # (n_sims, K)
        diff_k = km_trt - km_veh     # (n_sims, K)
        grand = diff_k.mean(axis=1)

        p_top = stats.ttest_1samp(diff_k, 0.0, axis=1)[1] if K >= 2 else np.full(n_sims, np.nan)

        # Top-block-adjusted plate-level variance & exact balanced REML LMM
        # Under y ~ trt + (1|top) + (1|top:trt) + (1|plate):
        #   E[s2_D] = var_int + (2/P)*(var_mid + var_res/W), df = K - 1
        #   E[s2_plate_within] = var_mid + var_res/W, df = 2*K*(P - 1)
        if P >= 2:
            ss_plate_within = (
                np.sum((m_veh - km_veh[:, :, None]) ** 2, axis=(1, 2))
                + np.sum((m_trt - km_trt[:, :, None]) ** 2, axis=(1, 2))
            )
            df_w = 2 * K * (P - 1)
            s2_w = ss_plate_within / df_w
            if K >= 2:
                ss_d = np.sum((diff_k - grand[:, None]) ** 2, axis=1)
                s2_d = ss_d / (K - 1)
                df_pool = (K - 1) + df_w
                tau2_pool = ((P / 2.0) * ss_d + ss_plate_within) / df_pool
                # Top-adjusted plate test (assumes var_top_x_trt == 0)
                t_plate = grand / np.sqrt(np.maximum(2.0 * tau2_pool / (K * P), 1e-30))
                p_plate = _two_sided_t_pvals(t_plate, float(df_pool))

                # Exact balanced REML LMM (respects var_top_x_trt >= 0 boundary)
                use_top = s2_d >= (2.0 / P) * s2_w
                se2_lmm = np.where(use_top, s2_d / K, 2.0 * tau2_pool / (K * P))
                df_lmm = np.where(use_top, float(K - 1), float(df_pool))
                t_lmm = grand / np.sqrt(np.maximum(se2_lmm, 1e-30))
                p_reml = _two_sided_t_pvals(t_lmm, df_lmm)
            else:
                # K == 1, P >= 2: only within-top plate variance exists
                t_plate = grand / np.sqrt(np.maximum(2.0 * s2_w / P, 1e-30))
                p_plate = _two_sided_t_pvals(t_plate, float(df_w))
                p_reml = p_plate
        else:
            # P == 1: 1 drug plate & 1 vehicle plate per donor -> plate diff == donor diff
            p_plate = p_top
            p_reml = p_top

    elif design == "unpaired_top":
        total_plates = 2 * K * P
        u_top_veh = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_top_trt = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid_veh = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_mid_trt = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_int = rng.normal(0.0, sd_int, size=(n_sims, K, 1, 1))

        y_veh = u_top_veh + u_mid_veh + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))
        y_trt = u_top_trt + u_mid_trt + delta + u_int + rng.normal(0.0, sd_res, size=(n_sims, K, P, W))

        v_flat = y_veh.reshape(n_sims, -1)
        t_flat = y_trt.reshape(n_sims, -1)
        _, p_naive = stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)

        m_veh = y_veh.mean(axis=3)  # (n_sims, K, P)
        m_trt = y_trt.mean(axis=3)  # (n_sims, K, P)
        pm_veh = m_veh.reshape(n_sims, K * P)
        pm_trt = m_trt.reshape(n_sims, K * P)
        p_plate = stats.ttest_ind(pm_trt, pm_veh, axis=1, equal_var=False)[1] if K * P >= 2 else np.full(n_sims, np.nan)

        km_veh = m_veh.mean(axis=2)  # (n_sims, K)
        km_trt = m_trt.mean(axis=2)  # (n_sims, K)
        p_top = stats.ttest_ind(km_trt, km_veh, axis=1, equal_var=False)[1] if K >= 2 else np.full(n_sims, np.nan)

        # Exact balanced REML LMM for unpaired 2-arm 3-level hierarchy
        if K >= 2 and P >= 2:
            grand_diff = km_trt.mean(axis=1) - km_veh.mean(axis=1)
            ss_top = P * (
                np.sum((km_veh - km_veh.mean(axis=1, keepdims=True)) ** 2, axis=1)
                + np.sum((km_trt - km_trt.mean(axis=1, keepdims=True)) ** 2, axis=1)
            )
            df_top = 2 * (K - 1)
            ms_top = ss_top / df_top
            ss_mid = (
                np.sum((m_veh - km_veh[:, :, None]) ** 2, axis=(1, 2))
                + np.sum((m_trt - km_trt[:, :, None]) ** 2, axis=(1, 2))
            )
            df_mid = 2 * K * (P - 1)
            ms_mid = ss_mid / df_mid
            use_top = ms_top >= ms_mid
            ms_pool = (ss_top + ss_mid) / (df_top + df_mid)
            se2 = np.where(use_top, 2.0 * ms_top / (K * P), 2.0 * ms_pool / (K * P))
            df_lmm = np.where(use_top, float(df_top), float(df_top + df_mid))
            t_lmm = grand_diff / np.sqrt(np.maximum(se2, 1e-30))
            p_reml = _two_sided_t_pvals(t_lmm, df_lmm)
        elif K >= 2:
            p_reml = p_top
        elif K * P >= 2:
            p_reml = p_plate
        else:
            p_reml = np.full(n_sims, np.nan)
    else:
        raise ValueError(f"Unknown design: {design!r}. Choose 'within_plate', 'between_plate', or 'unpaired_top'.")

    def rej(pvals: np.ndarray) -> float:
        valid = np.isfinite(pvals)
        return float(np.mean(pvals[valid] < alpha)) if np.any(valid) else float("nan")

    return {
        "n_top": K,
        "n_mid_per_top": P,
        "plates_per_cond_per_top": P,
        "total_plates": total_plates,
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
        "reject_reml_lmm": rej(p_reml),
    }


def simulate_multisite_power_cell(
    n_sites: int,
    n_top_per_site: int | Sequence[int],
    n_mid_per_top: int | Sequence[int],
    n_wells_per_cond_per_mid: int,
    var_site: float,
    var_top: float,
    var_mid: float,
    var_resid: float,
    effect_sd: float,
    design: str = "within_plate",
    var_site_x_trt: float = 0.0,
    var_top_x_trt: float = 0.0,
    n_sims: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Monte Carlo power & Type-I error simulation for a 4-level multi-site MEA study.

    Hierarchy: ``n_sites (L) x n_top_per_site (K or [K_1..K_L]) x n_mid_per_top (P or [P_1..P_L]) x W``.
    Both balanced designs (scalar ``K``, ``P``) and arbitrarily unbalanced multi-lab designs
    (per-site sequences ``n_top_per_site`` and/or ``n_mid_per_top`` of length ``n_sites``) are supported.
    Effect size ``effect_sd`` is in units of baseline total SD ``sqrt(var_site + var_top + var_mid + var_resid)``.

    Designs:
      - ``'within_plate'``: drug & vehicle share each plate within every site/donor
        (``total_plates = sum_l K_l * P_l``). Site main effect cancels, while ``var_site_x_trt``
        (inter-lab reproducibility heterogeneity of the drug response) does NOT cancel.
      - ``'between_plate'``: drug & vehicle on separate plates paired within each site/donor
        (``total_plates = 2 * sum_l K_l * P_l``).
      - ``'unpaired_site'``: L labs test vehicle and L distinct labs test drug with matching
        per-site schedule ``(K_l, P_l)`` (``total_plates = 2 * sum_l K_l * P_l``), exposing full
        ``var_site`` main-effect variance.

    Inference methods returned:
      - ``reject_naive_well``: Well-level Welch t-test ignoring all clustering.
      - ``reject_donor_pooled``: Donor-level paired/Welch t-test pooling all ``sum_l K_l`` donors across sites
        while ignoring site clustering — exposes multi-site false-positive inflation (which worsens further
        when lab donor counts are unbalanced).
      - ``reject_site_level``: Unweighted laboratory-level t-test (df = L - 1 paired, or Welch across L vs L
        sites), strictly calibrated at or below alpha regardless of ``var_site_x_trt``.
      - ``reject_reml_lmm``: Exact closed-form balanced 4-level REML LMM when balanced; hierarchical
        DerSimonian-Laird precision-weighted REML with Röver-Knapp-Hartung (modified HKSJ) variance
        estimation when unbalanced across labs.
    """
    if n_sites < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}")
    if n_wells_per_cond_per_mid < 1:
        raise ValueError(f"n_wells_per_cond_per_mid must be >= 1, got {n_wells_per_cond_per_mid}")

    def _expand_per_site(val: int | Sequence[int], name: str) -> List[int]:
        if isinstance(val, (int, np.integer)):
            iv = int(val)
            if iv < 1:
                raise ValueError(f"{name} must be >= 1, got {iv}")
            return [iv] * n_sites
        seq = [int(v) for v in val]
        if len(seq) != n_sites:
            raise ValueError(f"{name} length ({len(seq)}) must equal n_sites ({n_sites})")
        if any(v < 1 for v in seq):
            raise ValueError(f"All entries of {name} must be >= 1, got {seq}")
        return seq

    K_list = _expand_per_site(n_top_per_site, "n_top_per_site")
    P_list = _expand_per_site(n_mid_per_top, "n_mid_per_top")
    is_balanced = (len(set(K_list)) == 1) and (len(set(P_list)) == 1)

    rng = np.random.default_rng(seed)
    sd_site = np.sqrt(max(var_site, 0.0))
    sd_top = np.sqrt(max(var_top, 0.0))
    sd_mid = np.sqrt(max(var_mid, 0.0))
    sd_res = np.sqrt(max(var_resid, 1e-12))
    sd_st = np.sqrt(max(var_site_x_trt, 0.0))
    sd_tt = np.sqrt(max(var_top_x_trt, 0.0))
    total_sd = np.sqrt(max(var_site + var_top + var_mid + var_resid, 1e-12))
    delta = effect_sd * total_sd

    L = n_sites
    W = n_wells_per_cond_per_mid
    K_arr = np.asarray(K_list, dtype=int)
    P_arr = np.asarray(P_list, dtype=int)
    K_tot = int(np.sum(K_arr))
    plates_per_arm = int(np.sum(K_arr * P_arr))
    wells_per_arm = plates_per_arm * W

    if is_balanced:
        K, P = K_list[0], P_list[0]
        if design in ("within_plate", "between_plate"):
            total_plates = plates_per_arm if design == "within_plate" else 2 * plates_per_arm
            u_site = rng.normal(0.0, sd_site, size=(n_sims, L, 1, 1, 1))
            u_top = rng.normal(0.0, sd_top, size=(n_sims, L, K, 1, 1))
            u_st = rng.normal(0.0, sd_st, size=(n_sims, L, 1, 1, 1))
            u_tt = rng.normal(0.0, sd_tt, size=(n_sims, L, K, 1, 1))

            if design == "within_plate":
                u_mid = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
                y_veh = u_site + u_top + u_mid + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W))
                y_trt = u_site + u_top + u_mid + delta + u_st + u_tt + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W))
            else:
                u_mid_v = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
                u_mid_t = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
                y_veh = u_site + u_top + u_mid_v + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W))
                y_trt = u_site + u_top + u_mid_t + delta + u_st + u_tt + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W))

            _, p_naive = stats.ttest_ind(y_trt.reshape(n_sims, -1), y_veh.reshape(n_sims, -1), axis=1, equal_var=False)

            diff_lk = y_trt.mean(axis=(3, 4)) - y_veh.mean(axis=(3, 4))  # (n_sims, L, K)
            diff_pool = diff_lk.reshape(n_sims, L * K)
            p_donor_pool = stats.ttest_1samp(diff_pool, 0.0, axis=1)[1] if L * K >= 2 else np.full(n_sims, np.nan)

            diff_l = diff_lk.mean(axis=2)  # (n_sims, L)
            p_site = stats.ttest_1samp(diff_l, 0.0, axis=1)[1] if L >= 2 else np.full(n_sims, np.nan)

            if L >= 2 and K >= 2:
                grand = diff_lk.mean(axis=(1, 2))
                ms_site = K * np.sum((diff_l - grand[:, None]) ** 2, axis=1) / (L - 1)
                ms_don = np.sum((diff_lk - diff_l[:, :, None]) ** 2, axis=(1, 2)) / (L * (K - 1))
                use_site = ms_site >= ms_don
                ms_pool = ((L - 1) * ms_site + L * (K - 1) * ms_don) / (L * K - 1)
                se2 = np.where(use_site, ms_site / (L * K), ms_pool / (L * K))
                df_lmm = np.where(use_site, float(L - 1), float(L * K - 1))
                t_lmm = grand / np.sqrt(np.maximum(se2, 1e-30))
                p_reml = _two_sided_t_pvals(t_lmm, df_lmm)
            elif L >= 2:
                p_reml = p_site
            elif L * K >= 2:
                p_reml = p_donor_pool
            else:
                p_reml = np.full(n_sims, np.nan)

        elif design == "unpaired_site":
            total_plates = 2 * plates_per_arm
            u_site_v = rng.normal(0.0, sd_site, size=(n_sims, L, 1, 1, 1))
            u_site_t = rng.normal(0.0, sd_site, size=(n_sims, L, 1, 1, 1))
            u_top_v = rng.normal(0.0, sd_top, size=(n_sims, L, K, 1, 1))
            u_top_t = rng.normal(0.0, sd_top, size=(n_sims, L, K, 1, 1))
            u_mid_v = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
            u_mid_t = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
            u_st = rng.normal(0.0, sd_st, size=(n_sims, L, 1, 1, 1))
            u_tt = rng.normal(0.0, sd_tt, size=(n_sims, L, K, 1, 1))

            y_veh = u_site_v + u_top_v + u_mid_v + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W))
            y_trt = u_site_t + u_top_t + u_mid_t + delta + u_st + u_tt + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W))

            _, p_naive = stats.ttest_ind(y_trt.reshape(n_sims, -1), y_veh.reshape(n_sims, -1), axis=1, equal_var=False)

            dm_v = y_veh.mean(axis=(3, 4))  # (n_sims, L, K)
            dm_t = y_trt.mean(axis=(3, 4))
            p_donor_pool = (
                stats.ttest_ind(dm_t.reshape(n_sims, L * K), dm_v.reshape(n_sims, L * K), axis=1, equal_var=False)[1]
                if L * K >= 2 else np.full(n_sims, np.nan)
            )

            sm_v = dm_v.mean(axis=2)  # (n_sims, L)
            sm_t = dm_t.mean(axis=2)
            p_site = stats.ttest_ind(sm_t, sm_v, axis=1, equal_var=False)[1] if L >= 2 else np.full(n_sims, np.nan)

            if L >= 2 and K >= 2:
                grand_diff = sm_t.mean(axis=1) - sm_v.mean(axis=1)
                ss_site = K * (
                    np.sum((sm_v - sm_v.mean(axis=1, keepdims=True)) ** 2, axis=1)
                    + np.sum((sm_t - sm_t.mean(axis=1, keepdims=True)) ** 2, axis=1)
                )
                df_s = 2 * (L - 1)
                ms_site = ss_site / df_s
                ss_don = (
                    np.sum((dm_v - sm_v[:, :, None]) ** 2, axis=(1, 2))
                    + np.sum((dm_t - sm_t[:, :, None]) ** 2, axis=(1, 2))
                )
                df_d = 2 * L * (K - 1)
                ms_don = ss_don / df_d
                use_site = ms_site >= ms_don
                ms_pool = (ss_site + ss_don) / (df_s + df_d)
                se2 = np.where(use_site, 2.0 * ms_site / (L * K), 2.0 * ms_pool / (L * K))
                df_lmm = np.where(use_site, float(df_s), float(df_s + df_d))
                t_lmm = grand_diff / np.sqrt(np.maximum(se2, 1e-30))
                p_reml = _two_sided_t_pvals(t_lmm, df_lmm)
            elif L >= 2:
                p_reml = p_site
            elif L * K >= 2:
                p_reml = p_donor_pool
            else:
                p_reml = np.full(n_sims, np.nan)
        else:
            raise ValueError(f"Unknown design: {design!r}. Choose 'within_plate', 'between_plate', or 'unpaired_site'.")
    else:
        # Unbalanced 4-level multi-site DGP (unequal donors K_l and/or plates P_l across sites)
        df_don = K_tot - L

        def _hkt_precision_summary(
            site_means: np.ndarray,
            ss_don_arm: np.ndarray,
            ss_pl_arm: np.ndarray,
            df_pl_arm: int,
            plate_scale: float = 1.0,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """Hierarchical DerSimonian-Laird + Röver-Knapp-Hartung (modified HKSJ) mean & variance."""
            ms_p = ((ss_pl_arm / df_pl_arm) * plate_scale) if df_pl_arm >= 1 else None
            if df_don >= 1:
                if ms_p is not None:
                    coef_p = float(np.sum((K_arr - 1.0) / P_arr))
                    tau2_d = np.maximum(0.0, (ss_don_arm - ms_p * coef_p) / df_don)
                    s2_l = (tau2_d[:, None] + ms_p[:, None] / P_arr[None, :]) / K_arr[None, :]
                else:
                    s2_l = (ss_don_arm / df_don)[:, None] / K_arr[None, :]
            elif ms_p is not None:
                s2_l = (ms_p[:, None] / P_arr[None, :]) / K_arr[None, :]
            else:
                return site_means.mean(axis=1), np.var(site_means, axis=1, ddof=1) / L

            w0 = 1.0 / np.maximum(s2_l, 1e-30)
            W0 = np.sum(w0, axis=1)
            est0 = np.sum(w0 * site_means, axis=1) / W0
            Q = np.sum(w0 * (site_means - est0[:, None]) ** 2, axis=1)
            C = W0 - np.sum(w0 ** 2, axis=1) / W0
            tau2_s = np.maximum(0.0, (Q - (L - 1.0)) / np.maximum(C, 1e-30))
            w = 1.0 / np.maximum(tau2_s[:, None] + s2_l, 1e-30)
            W_sum = np.sum(w, axis=1)
            est = np.sum(w * site_means, axis=1) / W_sum
            q_hk = np.sum(w * (site_means - est[:, None]) ** 2, axis=1) / (L - 1.0)
            return est, np.maximum(q_hk, 1.0) / W_sum

        if design in ("within_plate", "between_plate"):
            total_plates = plates_per_arm if design == "within_plate" else 2 * plates_per_arm
            veh_wells_list, trt_wells_list, diff_don_list = [], [], []
            diff_l = np.zeros((n_sims, L), dtype=np.float64)
            ss_don = np.zeros(n_sims, dtype=np.float64)
            ss_plate = np.zeros(n_sims, dtype=np.float64)
            df_plate = 0

            for l_idx in range(L):
                Kl, Pl = K_list[l_idx], P_list[l_idx]
                u_site = rng.normal(0.0, sd_site, size=(n_sims, 1, 1, 1))
                u_top = rng.normal(0.0, sd_top, size=(n_sims, Kl, 1, 1))
                u_st = rng.normal(0.0, sd_st, size=(n_sims, 1, 1, 1))
                u_tt = rng.normal(0.0, sd_tt, size=(n_sims, Kl, 1, 1))
                if design == "within_plate":
                    u_mid = rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                    yv = u_site + u_top + u_mid + rng.normal(0.0, sd_res, size=(n_sims, Kl, Pl, W))
                    yt = u_site + u_top + u_mid + delta + u_st + u_tt + rng.normal(0.0, sd_res, size=(n_sims, Kl, Pl, W))
                    d_kp = yt.mean(axis=3) - yv.mean(axis=3)
                    d_k = d_kp.mean(axis=2)
                    if Pl >= 2:
                        ss_plate += np.sum((d_kp - d_k[:, :, None]) ** 2, axis=(1, 2))
                        df_plate += Kl * (Pl - 1)
                else:
                    u_mv = rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                    u_mt = rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                    yv = u_site + u_top + u_mv + rng.normal(0.0, sd_res, size=(n_sims, Kl, Pl, W))
                    yt = u_site + u_top + u_mt + delta + u_st + u_tt + rng.normal(0.0, sd_res, size=(n_sims, Kl, Pl, W))
                    mv, mt = yv.mean(axis=3), yt.mean(axis=3)
                    kmv, kmt = mv.mean(axis=2), mt.mean(axis=2)
                    d_k = kmt - kmv
                    if Pl >= 2:
                        ss_plate += (
                            np.sum((mv - kmv[:, :, None]) ** 2, axis=(1, 2))
                            + np.sum((mt - kmt[:, :, None]) ** 2, axis=(1, 2))
                        )
                        df_plate += 2 * Kl * (Pl - 1)

                veh_wells_list.append(yv.reshape(n_sims, -1))
                trt_wells_list.append(yt.reshape(n_sims, -1))
                diff_don_list.append(d_k)
                diff_l[:, l_idx] = d_k.mean(axis=1)
                if Kl >= 2:
                    ss_don += np.sum((d_k - diff_l[:, l_idx : l_idx + 1]) ** 2, axis=1)

            _, p_naive = stats.ttest_ind(
                np.concatenate(trt_wells_list, axis=1),
                np.concatenate(veh_wells_list, axis=1),
                axis=1,
                equal_var=False,
            )
            diff_pool = np.concatenate(diff_don_list, axis=1)
            p_donor_pool = stats.ttest_1samp(diff_pool, 0.0, axis=1)[1] if K_tot >= 2 else np.full(n_sims, np.nan)
            p_site = stats.ttest_1samp(diff_l, 0.0, axis=1)[1] if L >= 2 else np.full(n_sims, np.nan)

            if L >= 2 and (df_don >= 1 or df_plate >= 1):
                plate_scale = 1.0 if design == "within_plate" else 2.0
                est_re, se2_re = _hkt_precision_summary(diff_l, ss_don, ss_plate, df_plate, plate_scale=plate_scale)
                t_lmm = est_re / np.sqrt(np.maximum(se2_re, 1e-30))
                p_reml = _two_sided_t_pvals(t_lmm, float(L - 1))
            elif L >= 2:
                p_reml = p_site
            elif K_tot >= 2:
                p_reml = p_donor_pool
            else:
                p_reml = np.full(n_sims, np.nan)

        elif design == "unpaired_site":
            total_plates = 2 * plates_per_arm
            veh_wells_list, trt_wells_list, dm_v_list, dm_t_list = [], [], [], []
            sm_v = np.zeros((n_sims, L), dtype=np.float64)
            sm_t = np.zeros((n_sims, L), dtype=np.float64)
            ss_don_v = np.zeros(n_sims, dtype=np.float64)
            ss_don_t = np.zeros(n_sims, dtype=np.float64)
            ss_pl_v = np.zeros(n_sims, dtype=np.float64)
            ss_pl_t = np.zeros(n_sims, dtype=np.float64)
            df_pl = 0

            for l_idx in range(L):
                Kl, Pl = K_list[l_idx], P_list[l_idx]
                yv = (
                    rng.normal(0.0, sd_site, size=(n_sims, 1, 1, 1))
                    + rng.normal(0.0, sd_top, size=(n_sims, Kl, 1, 1))
                    + rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                    + rng.normal(0.0, sd_res, size=(n_sims, Kl, Pl, W))
                )
                yt = (
                    delta
                    + rng.normal(0.0, sd_site, size=(n_sims, 1, 1, 1))
                    + rng.normal(0.0, sd_st, size=(n_sims, 1, 1, 1))
                    + rng.normal(0.0, sd_top, size=(n_sims, Kl, 1, 1))
                    + rng.normal(0.0, sd_tt, size=(n_sims, Kl, 1, 1))
                    + rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                    + rng.normal(0.0, sd_res, size=(n_sims, Kl, Pl, W))
                )
                mv, mt = yv.mean(axis=3), yt.mean(axis=3)
                dv, dt = mv.mean(axis=2), mt.mean(axis=2)
                veh_wells_list.append(yv.reshape(n_sims, -1))
                trt_wells_list.append(yt.reshape(n_sims, -1))
                dm_v_list.append(dv)
                dm_t_list.append(dt)
                sm_v[:, l_idx] = dv.mean(axis=1)
                sm_t[:, l_idx] = dt.mean(axis=1)
                if Kl >= 2:
                    ss_don_v += np.sum((dv - sm_v[:, l_idx : l_idx + 1]) ** 2, axis=1)
                    ss_don_t += np.sum((dt - sm_t[:, l_idx : l_idx + 1]) ** 2, axis=1)
                if Pl >= 2:
                    ss_pl_v += np.sum((mv - dv[:, :, None]) ** 2, axis=(1, 2))
                    ss_pl_t += np.sum((mt - dt[:, :, None]) ** 2, axis=(1, 2))
                    df_pl += Kl * (Pl - 1)

            _, p_naive = stats.ttest_ind(
                np.concatenate(trt_wells_list, axis=1),
                np.concatenate(veh_wells_list, axis=1),
                axis=1,
                equal_var=False,
            )
            p_donor_pool = (
                stats.ttest_ind(
                    np.concatenate(dm_t_list, axis=1),
                    np.concatenate(dm_v_list, axis=1),
                    axis=1,
                    equal_var=False,
                )[1]
                if K_tot >= 2 else np.full(n_sims, np.nan)
            )
            p_site = stats.ttest_ind(sm_t, sm_v, axis=1, equal_var=False)[1] if L >= 2 else np.full(n_sims, np.nan)

            if L >= 2 and (df_don >= 1 or df_pl >= 1):
                e0, v0 = _hkt_precision_summary(sm_v, ss_don_v, ss_pl_v, df_pl, plate_scale=1.0)
                e1, v1 = _hkt_precision_summary(sm_t, ss_don_t, ss_pl_t, df_pl, plate_scale=1.0)
                df_w = ((v0 + v1) ** 2) / np.maximum((v0 ** 2 + v1 ** 2) / (L - 1.0), 1e-30)
                t_lmm = (e1 - e0) / np.sqrt(np.maximum(v0 + v1, 1e-30))
                p_reml = _two_sided_t_pvals(t_lmm, df_w)
            elif L >= 2:
                p_reml = p_site
            elif K_tot >= 2:
                p_reml = p_donor_pool
            else:
                p_reml = np.full(n_sims, np.nan)
        else:
            raise ValueError(f"Unknown design: {design!r}. Choose 'within_plate', 'between_plate', or 'unpaired_site'.")

    def rej(pvals: np.ndarray) -> float:
        valid = np.isfinite(pvals)
        return float(np.mean(pvals[valid] < alpha)) if np.any(valid) else float("nan")

    return {
        "n_sites": L,
        "n_top_per_site": K_list[0] if is_balanced else K_list,
        "n_mid_per_top": P_list[0] if is_balanced else P_list,
        "is_balanced": is_balanced,
        "n_wells_per_cond_per_mid": W,
        "total_top_units": K_tot,
        "total_plates": total_plates,
        "total_wells_per_cond": wells_per_arm,
        "design": design,
        "effect_sd": effect_sd,
        "var_site": var_site,
        "var_site_x_trt": var_site_x_trt,
        "var_top": var_top,
        "var_top_x_trt": var_top_x_trt,
        "var_mid": var_mid,
        "var_resid": var_resid,
        "reject_naive_well": rej(p_naive),
        "reject_donor_pooled": rej(p_donor_pool),
        "reject_site_level": rej(p_site),
        "reject_reml_lmm": rej(p_reml),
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
    """Exact Clopper-Pearson and Wilson 95% CI widths for reference-compound panels (FDA §III.C–D).

    Uses standard round-half-up (floor(rate * n + 0.5)) so Python and JS calculators match
    identically at half-integer boundaries (e.g., 0.90 * 5 = 4.5 -> 5).
    """
    rows = []
    for n in panel_sizes:
        for rate in rates:
            k = int(math.floor(rate * n + 0.5))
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
