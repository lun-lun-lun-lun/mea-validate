"""Concentration-Response Hill Fitting & Hierarchical Cluster-Bootstrap BMC/AC50 Uncertainty.

Addresses a core regulatory gap in US EPA ``tcplfit2`` and standard MEA pharmacology pipelines:
standard nonlinear least-squares / profile-likelihood confidence intervals for Benchmark
Concentrations (``BMC`` / ``BMD``) and ``AC50`` / ``EC50`` treat wells on the same plate, donor,
or culture date as independent replicates—dramatically under-estimating uncertainty when 50–65%
of neural MEA variance sits above the well.

``fit_hill_bmc`` fits a 3- or 4-parameter Hill model with AICc hit-call comparison against a
constant null model, computes ``BMC`` under standard toxicological Benchmark Response (BMR)
definitions (``1 SD``, ``1.349 SD``, custom SD, relative %, or absolute shift), and computes
**hierarchical cluster-bootstrap 95% CIs** resampling top-level biological/experimental clusters
(e.g., plates, donors, or culture dates) with replacement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.optimize as sopt


def hill_curve(conc: np.ndarray, e0: float, emax: float, ac50: float, hill_slope: float) -> np.ndarray:
    """Evaluate 4-parameter Hill concentration-response curve (exact at ``conc == 0``)."""
    c = np.asarray(conc, dtype=np.float64)
    out = np.full_like(c, float(e0), dtype=np.float64)
    pos = c > 0.0
    if np.any(pos):
        ratio = np.clip(float(ac50) / np.maximum(c[pos], 1e-300), 1e-300, 1e300)
        pow_term = np.power(ratio, float(hill_slope))
        out[pos] = float(e0) + (float(emax) - float(e0)) / (1.0 + pow_term)
    return out


def _compute_bmc_from_params(
    e0: float,
    emax: float,
    ac50: float,
    hill_slope: float,
    bmr_delta: float,
) -> float:
    """Analytically invert the Hill equation for ``|f(BMC) - e0| == bmr_delta``."""
    span = abs(emax - e0)
    if bmr_delta <= 0.0 or span <= bmr_delta or ac50 <= 0.0 or hill_slope <= 0.0:
        return float("nan")
    # |f(c) - e0| = span / (1 + (ac50/c)^h) = bmr_delta  =>  (ac50/c)^h = span/bmr_delta - 1
    ratio = span / bmr_delta - 1.0
    if ratio <= 0.0:
        return float("nan")
    return float(ac50 / (ratio ** (1.0 / hill_slope)))


def _fit_hill_single(
    conc: np.ndarray,
    y: np.ndarray,
    *,
    direction: str = "auto",
    fix_baseline_to_vehicle: bool = False,
    hill_bounds: Tuple[float, float] = (0.3, 8.0),
) -> Tuple[float, float, float, float, float, float, bool]:
    """Fit 3-/4-parameter Hill model via multi-start bounded TRF least squares.

    Returns ``(e0, emax, ac50, hill_slope, rss_hill, rss_null, converged)``.
    """
    c = np.asarray(conc, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = len(yv)
    rss_null = float(np.sum((yv - np.mean(yv)) ** 2))

    pos_c = c[c > 0.0]
    if len(pos_c) == 0:
        return float(np.mean(yv)), float(np.mean(yv)), float("nan"), 1.0, rss_null, rss_null, False

    c_min = float(np.min(pos_c))
    c_max = float(np.max(pos_c))
    log_lo = math.log10(c_min) - 1.5
    log_hi = math.log10(c_max) + 1.5

    veh_mask = c <= 0.0
    if np.any(veh_mask):
        e0_init = float(np.mean(yv[veh_mask]))
    else:
        low_mask = c <= np.percentile(pos_c, 20.0)
        e0_init = float(np.mean(yv[low_mask]))

    high_mask = c >= np.percentile(pos_c, 80.0)
    ehi_init = float(np.mean(yv[high_mask]))
    y_span = max(float(np.ptp(yv)), 1e-6)

    if direction == "auto":
        sgn = 1.0 if (ehi_init >= e0_init) else -1.0
    elif direction == "up":
        sgn = 1.0
    elif direction == "down":
        sgn = -1.0
    else:
        raise ValueError(f"direction must be 'auto', 'up', or 'down', got {direction!r}")

    log_ac50_grid = np.linspace(math.log10(c_min), math.log10(c_max), 4)
    best_cost = float("inf")
    best_theta: Optional[np.ndarray] = None
    best_ok = False

    if fix_baseline_to_vehicle:
        # 3-parameter Hill: [delta_e, log10_ac50, hill_slope] where emax = e0_init + delta_e
        d_lo = 0.0 if direction == "up" else (-3.0 * y_span if direction == "down" else -3.0 * y_span)
        d_hi = 0.0 if direction == "down" else 3.0 * y_span
        lb = np.array([d_lo, log_lo, hill_bounds[0]], dtype=np.float64)
        ub = np.array([d_hi, log_hi, hill_bounds[1]], dtype=np.float64)

        def _res3(th: np.ndarray) -> np.ndarray:
            return hill_curve(c, e0_init, e0_init + th[0], 10.0 ** th[1], th[2]) - yv

        d0 = float(np.clip(ehi_init - e0_init, lb[0] + 1e-6, ub[0] - 1e-6))
        if abs(d0) < 1e-6:
            d0 = float(np.clip(sgn * 0.5 * y_span, lb[0], ub[0]))
        for lac in log_ac50_grid:
            for h0 in (1.0, 2.5):
                x0 = np.array([d0, float(np.clip(lac, log_lo + 1e-4, log_hi - 1e-4)), h0], dtype=np.float64)
                res = sopt.least_squares(_res3, x0, bounds=(lb, ub), method="trf", ftol=1e-11, xtol=1e-11, max_nfev=400)
                if res.cost < best_cost:
                    best_cost = float(res.cost)
                    best_theta = res.x.copy()
                    best_ok = bool(res.success)
        assert best_theta is not None
        e0_hat = e0_init
        emax_hat = e0_init + float(best_theta[0])
        ac50_hat = float(10.0 ** best_theta[1])
        h_hat = float(best_theta[2])
    else:
        # 4-parameter Hill: [e0, delta_e, log10_ac50, hill_slope]
        e0_lo = float(np.min(yv)) - 0.5 * y_span
        e0_hi = float(np.max(yv)) + 0.5 * y_span
        d_lo = 0.0 if direction == "up" else -3.0 * y_span
        d_hi = 0.0 if direction == "down" else 3.0 * y_span
        lb = np.array([e0_lo, d_lo, log_lo, hill_bounds[0]], dtype=np.float64)
        ub = np.array([e0_hi, d_hi, log_hi, hill_bounds[1]], dtype=np.float64)

        def _res4(th: np.ndarray) -> np.ndarray:
            return hill_curve(c, th[0], th[0] + th[1], 10.0 ** th[2], th[3]) - yv

        d0 = float(np.clip(ehi_init - e0_init, lb[1] + 1e-6, ub[1] - 1e-6))
        if abs(d0) < 1e-6:
            d0 = float(np.clip(sgn * 0.5 * y_span, lb[1], ub[1]))
        for lac in log_ac50_grid:
            for h0 in (1.0, 2.5):
                x0 = np.array([
                    float(np.clip(e0_init, e0_lo + 1e-4, e0_hi - 1e-4)),
                    d0,
                    float(np.clip(lac, log_lo + 1e-4, log_hi - 1e-4)),
                    h0,
                ], dtype=np.float64)
                res = sopt.least_squares(_res4, x0, bounds=(lb, ub), method="trf", ftol=1e-11, xtol=1e-11, max_nfev=400)
                if res.cost < best_cost:
                    best_cost = float(res.cost)
                    best_theta = res.x.copy()
                    best_ok = bool(res.success)
        assert best_theta is not None
        e0_hat = float(best_theta[0])
        emax_hat = e0_hat + float(best_theta[1])
        ac50_hat = float(10.0 ** best_theta[2])
        h_hat = float(best_theta[3])

    rss_hill = 2.0 * best_cost
    return e0_hat, emax_hat, ac50_hat, h_hat, rss_hill, rss_null, best_ok


@dataclass
class HillBMCResult:
    """Result of 3-/4-parameter Hill concentration-response fit & hierarchical cluster-bootstrap BMC."""

    endpoint: str
    conc_col: str
    cluster_col: Optional[str]
    n_obs: int
    n_clusters: int
    n_params: int
    e0: float
    emax: float
    ac50: float
    hill_slope: float
    bmr_mode: str
    bmr_value: float
    bmr_delta: float
    bmc: float
    bmc_ci95: Tuple[float, float]
    ac50_ci95: Tuple[float, float]
    naive_bmc_ci95: Optional[Tuple[float, float]]
    naive_ac50_ci95: Optional[Tuple[float, float]]
    aicc_hill: float
    aicc_null: float
    delta_aicc: float
    hit_call: bool
    r_squared: float
    converged: bool
    n_boot_valid: int

    def to_dict(self) -> Dict[str, Any]:
        def _clean(val: float) -> Optional[float]:
            fv = float(val)
            return fv if math.isfinite(fv) else None

        def _clean_pair(pair: Optional[Tuple[float, float]]) -> Optional[List[Optional[float]]]:
            if pair is None:
                return None
            return [_clean(pair[0]), _clean(pair[1])]

        return {
            "endpoint": self.endpoint,
            "conc_col": self.conc_col,
            "cluster_col": self.cluster_col,
            "n_obs": self.n_obs,
            "n_clusters": self.n_clusters,
            "n_params": self.n_params,
            "e0": _clean(self.e0),
            "emax": _clean(self.emax),
            "ac50": _clean(self.ac50),
            "hill_slope": _clean(self.hill_slope),
            "bmr_mode": self.bmr_mode,
            "bmr_value": _clean(self.bmr_value),
            "bmr_delta": _clean(self.bmr_delta),
            "bmc": _clean(self.bmc),
            "bmc_ci95": _clean_pair(self.bmc_ci95),
            "ac50_ci95": _clean_pair(self.ac50_ci95),
            "naive_bmc_ci95": _clean_pair(self.naive_bmc_ci95),
            "naive_ac50_ci95": _clean_pair(self.naive_ac50_ci95),
            "aicc_hill": _clean(self.aicc_hill),
            "aicc_null": _clean(self.aicc_null),
            "delta_aicc": _clean(self.delta_aicc),
            "hit_call": self.hit_call,
            "r_squared": _clean(self.r_squared),
            "converged": self.converged,
            "n_boot_valid": self.n_boot_valid,
        }


def _aicc(n: int, rss: float, k_params: int) -> float:
    sigma2 = max(rss / max(n, 1), 1e-30)
    aic = n * math.log(sigma2) + 2.0 * k_params
    denom = max(n - k_params - 1, 1)
    return float(aic + (2.0 * k_params * (k_params + 1)) / denom)


def fit_hill_bmc(
    df: pd.DataFrame,
    conc_col: str,
    y_col: str,
    *,
    cluster_col: Optional[str] = None,
    bmr_mode: str = "sd",
    bmr_value: float = 1.0,
    direction: str = "auto",
    fix_baseline_to_vehicle: bool = False,
    n_boot: int = 300,
    compare_naive_ci: bool = False,
    seed: int = 20261230,
    endpoint_label: Optional[str] = None,
) -> HillBMCResult:
    """Fit US EPA ``tcplfit2``-style Hill concentration-response curve with hierarchical cluster-bootstrap CIs.

    Parameters
    ----------
    df : DataFrame
        Observation-level table with concentration (0 = vehicle) and response column.
    conc_col : str
        Numeric concentration column (non-negative; 0 indicates vehicle controls).
    y_col : str
        Numeric response endpoint column.
    cluster_col : str, optional
        Top-level cluster identifier (e.g., ``plate_id``, ``donor_line``, ``date``) for
        hierarchical cluster-bootstrap 95% CIs on ``BMC`` and ``AC50``. When ``None``,
        resamples observations directly.
    bmr_mode : {'sd', 'rel_pct', 'abs'}, default 'sd'
        Benchmark Response definition:
          - ``'sd'``: ``bmr_value * baseline_sd`` (US EPA default: ``1.0`` or ``1.349`` SD)
          - ``'rel_pct'``: ``(bmr_value / 100) * |baseline_mean|`` (e.g. 20% or 50% shift)
          - ``'abs'``: fixed absolute response shift ``bmr_value``
    bmr_value : float, default 1.0
    direction : {'auto', 'up', 'down'}, default 'auto'
    fix_baseline_to_vehicle : bool, default False
        If True, fixes ``E0`` to the observed vehicle mean (3-parameter Hill); otherwise fits
        4-parameter Hill.
    n_boot : int, default 300
        Number of bootstrap replicates for 95% percentile CIs (set 0 to skip bootstrapping).
    compare_naive_ci : bool, default False
        When ``cluster_col`` is given and ``compare_naive_ci=True``, also computes well-level
        naive bootstrap CIs so sponsors can directly report how much cluster-level uncertainty
        widens ``[BMC_L, BMC_U]`` compared to naive well-level analysis.
    """
    if bmr_mode not in ("sd", "rel_pct", "abs"):
        raise ValueError(f"bmr_mode must be 'sd', 'rel_pct', or 'abs', got {bmr_mode!r}")
    cols = [conc_col, y_col] + ([cluster_col] if cluster_col is not None else [])
    sub = df[cols].dropna().copy()
    conc = pd.to_numeric(sub[conc_col], errors="coerce").to_numpy(dtype=np.float64)
    yv = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(conc) & np.isfinite(yv) & (conc >= 0.0)
    sub = sub.loc[ok].copy()
    conc = conc[ok]
    yv = yv[ok]
    n = len(yv)
    if n < 6:
        raise ValueError(f"Need at least 6 valid concentration-response observations, got {n}.")

    e0, emax, ac50, h_slp, rss_hill, rss_null, conv = _fit_hill_single(
        conc, yv, direction=direction, fix_baseline_to_vehicle=fix_baseline_to_vehicle
    )
    k_hill = (3 if fix_baseline_to_vehicle else 4) + 1  # incl. residual variance parameter
    k_null = 2
    aicc_h = _aicc(n, rss_hill, k_hill)
    aicc_0 = _aicc(n, rss_null, k_null)
    delta_aicc = aicc_0 - aicc_h

    # Baseline SD / mean for BMR
    veh_mask = conc <= 0.0
    if np.sum(veh_mask) >= 2:
        bl_vals = yv[veh_mask]
    else:
        pos_c = conc[conc > 0.0]
        bl_vals = yv[conc <= np.percentile(pos_c, 25.0)]
    bl_sd = float(np.std(bl_vals, ddof=1)) if len(bl_vals) >= 2 else float(np.std(yv, ddof=1))
    bl_mean = float(np.mean(bl_vals))

    if bmr_mode == "sd":
        bmr_delta = float(bmr_value) * max(bl_sd, 1e-12)
    elif bmr_mode == "rel_pct":
        bmr_delta = (float(bmr_value) / 100.0) * max(abs(bl_mean), 1e-12)
    else:
        bmr_delta = float(bmr_value)

    bmc = _compute_bmc_from_params(e0, emax, ac50, h_slp, bmr_delta)
    r2 = float(1.0 - rss_hill / max(rss_null, 1e-30)) if rss_null > 0 else 0.0
    hit_call = bool(delta_aicc > 2.0 and math.isfinite(bmc) and abs(emax - e0) > bmr_delta)

    # Lock direction for bootstrap replicates so CIs reflect the fitted response polarity
    boot_dir = ("up" if emax >= e0 else "down") if direction == "auto" else direction

    def _run_bootstrap(use_clusters: bool, rng_seed: int) -> Tuple[Tuple[float, float], Tuple[float, float], int]:
        if n_boot <= 0:
            return (float("nan"), float("nan")), (float("nan"), float("nan")), 0
        rng = np.random.default_rng(rng_seed)
        bmcs: List[float] = []
        ac50s: List[float] = []

        if use_clusters and cluster_col is not None:
            cl_vals = sub[cluster_col].astype(str).to_numpy()
            uniq_cl = np.unique(cl_vals)
            cl_indices = [np.where(cl_vals == c_id)[0] for c_id in uniq_cl]
            n_cl = len(cl_indices)
            for _ in range(n_boot):
                picks = rng.integers(0, n_cl, size=n_cl)
                idx = np.concatenate([cl_indices[p] for p in picks])
                cb, yb = conc[idx], yv[idx]
                if len(np.unique(cb[cb > 0.0])) < 2:
                    continue
                be0, bemax, bac50, bh, _, _, bok = _fit_hill_single(
                    cb, yb, direction=boot_dir, fix_baseline_to_vehicle=fix_baseline_to_vehicle
                )
                if not bok:
                    continue
                # Recompute BMR delta on resampled baseline for full uncertainty propagation
                vm = cb <= 0.0
                bv = yb[vm] if np.sum(vm) >= 2 else yb[cb <= np.percentile(cb[cb > 0.0], 25.0)]
                if bmr_mode == "sd":
                    b_delta = float(bmr_value) * (float(np.std(bv, ddof=1)) if len(bv) >= 2 else bl_sd)
                elif bmr_mode == "rel_pct":
                    b_delta = (float(bmr_value) / 100.0) * max(abs(float(np.mean(bv))), 1e-12)
                else:
                    b_delta = float(bmr_value)
                bbmc = _compute_bmc_from_params(be0, bemax, bac50, bh, b_delta)
                if math.isfinite(bbmc) and bbmc > 0.0:
                    bmcs.append(bbmc)
                if math.isfinite(bac50) and bac50 > 0.0:
                    ac50s.append(bac50)
        else:
            for _ in range(n_boot):
                idx = rng.integers(0, n, size=n)
                cb, yb = conc[idx], yv[idx]
                if len(np.unique(cb[cb > 0.0])) < 2:
                    continue
                be0, bemax, bac50, bh, _, _, bok = _fit_hill_single(
                    cb, yb, direction=boot_dir, fix_baseline_to_vehicle=fix_baseline_to_vehicle
                )
                if not bok:
                    continue
                vm = cb <= 0.0
                bv = yb[vm] if np.sum(vm) >= 2 else yb[cb <= np.percentile(cb[cb > 0.0], 25.0)]
                if bmr_mode == "sd":
                    b_delta = float(bmr_value) * (float(np.std(bv, ddof=1)) if len(bv) >= 2 else bl_sd)
                elif bmr_mode == "rel_pct":
                    b_delta = (float(bmr_value) / 100.0) * max(abs(float(np.mean(bv))), 1e-12)
                else:
                    b_delta = float(bmr_value)
                bbmc = _compute_bmc_from_params(be0, bemax, bac50, bh, b_delta)
                if math.isfinite(bbmc) and bbmc > 0.0:
                    bmcs.append(bbmc)
                if math.isfinite(bac50) and bac50 > 0.0:
                    ac50s.append(bac50)

        bmc_ci = (float(np.percentile(bmcs, 2.5)), float(np.percentile(bmcs, 97.5))) if len(bmcs) >= 10 else (float("nan"), float("nan"))
        ac50_ci = (float(np.percentile(ac50s, 2.5)), float(np.percentile(ac50s, 97.5))) if len(ac50s) >= 10 else (float("nan"), float("nan"))
        return bmc_ci, ac50_ci, len(bmcs)

    n_clusters = int(sub[cluster_col].astype(str).nunique()) if cluster_col is not None else n
    bmc_ci, ac50_ci, n_valid = _run_bootstrap(use_clusters=(cluster_col is not None), rng_seed=seed)

    naive_bmc_ci: Optional[Tuple[float, float]] = None
    naive_ac50_ci: Optional[Tuple[float, float]] = None
    if compare_naive_ci and cluster_col is not None and n_boot > 0:
        naive_bmc_ci, naive_ac50_ci, _ = _run_bootstrap(use_clusters=False, rng_seed=seed + 1)

    return HillBMCResult(
        endpoint=endpoint_label or y_col,
        conc_col=conc_col,
        cluster_col=cluster_col,
        n_obs=n,
        n_clusters=n_clusters,
        n_params=3 if fix_baseline_to_vehicle else 4,
        e0=float(e0),
        emax=float(emax),
        ac50=float(ac50),
        hill_slope=float(h_slp),
        bmr_mode=bmr_mode,
        bmr_value=float(bmr_value),
        bmr_delta=float(bmr_delta),
        bmc=float(bmc),
        bmc_ci95=bmc_ci,
        ac50_ci95=ac50_ci,
        naive_bmc_ci95=naive_bmc_ci,
        naive_ac50_ci95=naive_ac50_ci,
        aicc_hill=float(aicc_h),
        aicc_null=float(aicc_0),
        delta_aicc=float(delta_aicc),
        hit_call=hit_call,
        r_squared=r2,
        converged=bool(conv),
        n_boot_valid=int(n_valid),
    )
