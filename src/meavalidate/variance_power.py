"""Part 1: Crossed/nested REML variance-component estimation (Woodbury O(q^3) / block-Cholesky
exact analytical-gradient REML with exact REML Fisher information & Satterthwaite fixed-effect
inference), parametric bootstrap CIs, 3-level & 4-level (balanced/unbalanced) nested Monte Carlo
power & Type-I error simulations (supporting asymmetric vehicle/drug well layouts, well QC
dropout, and multi-concentration Dunnett multiplicity), and exact binomial reference-panel
precision tables mapped to the March 2026 FDA CDER NAMs Draft Guidance (FDA-2025-D-6131) and
ISTAND DDT-IST-000074.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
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
    # Fixed-effect inference (exact REML covariance + Satterthwaite & Kenward-Roger)
    fixed_effect_se: Dict[str, float] = field(default_factory=dict)
    fixed_effect_df: Dict[str, float] = field(default_factory=dict)
    fixed_effect_t: Dict[str, float] = field(default_factory=dict)
    fixed_effect_p: Dict[str, float] = field(default_factory=dict)
    fixed_effect_ci95: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    fixed_effect_cov: Optional[np.ndarray] = None
    fixed_effect_se_kr: Dict[str, float] = field(default_factory=dict)
    fixed_effect_t_kr: Dict[str, float] = field(default_factory=dict)
    fixed_effect_p_kr: Dict[str, float] = field(default_factory=dict)
    fixed_effect_ci95_kr: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    fixed_effect_cov_kr: Optional[np.ndarray] = None
    reml_fisher_info: Optional[np.ndarray] = None
    # Internal exact operators for multi-df Satterthwaite & Kenward-Roger contrasts / ANOVA
    _term_col_indices: Dict[str, List[int]] = field(default_factory=dict, repr=False)
    _type3_contrast_mats: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _dphi_active: Optional[List[np.ndarray]] = field(default=None, repr=False)
    _fisher_active_inv: Optional[np.ndarray] = field(default=None, repr=False)
    _df_reml: float = field(default=float("nan"), repr=False)
    _x_transform_A_inv: Optional[np.ndarray] = field(default=None, repr=False)
    _beta_std: Optional[np.ndarray] = field(default=None, repr=False)
    _phi_std: Optional[np.ndarray] = field(default=None, repr=False)
    _phi_kr_std: Optional[np.ndarray] = field(default=None, repr=False)
    _dphi_active_std: Optional[List[np.ndarray]] = field(default=None, repr=False)
    is_singular: bool = False
    boundary_zero_vcs: List[str] = field(default_factory=list)
    dropped_fixed_cols: List[str] = field(default_factory=list)
    fixed_col_types: Dict[str, str] = field(default_factory=dict)
    _obs_index: Optional[pd.Index] = field(default=None, repr=False)
    fitted_marginal: Optional[np.ndarray] = field(default=None, repr=False)
    fitted_conditional: Optional[np.ndarray] = field(default=None, repr=False)
    residuals_marginal: Optional[np.ndarray] = field(default=None, repr=False)
    residuals_conditional: Optional[np.ndarray] = field(default=None, repr=False)
    blups: Dict[str, Dict[str, float]] = field(default_factory=dict, repr=False)
    statsmodels_variances: Optional[Dict[str, float]] = None
    statsmodels_converged: Optional[bool] = None
    statsmodels_loglik: Optional[float] = None
    statsmodels_warnings: Optional[List[str]] = None

    def diagnostics(self) -> pd.DataFrame:
        """Return observation-level LMM residual diagnostics aligned to the surviving input row index."""
        if self.fitted_marginal is None or self.residuals_conditional is None:
            raise RuntimeError("Diagnostics unavailable on this VarianceComponentResult.")
        sd_e = math.sqrt(max(float(self.variances.get("residual", 0.0)), 1e-30))
        y_obs = self.fitted_marginal + self.residuals_marginal
        return pd.DataFrame(
            {
                "y": y_obs,
                "fitted_marginal": self.fitted_marginal,
                "fitted_conditional": self.fitted_conditional,
                "resid_marginal": self.residuals_marginal,
                "resid_conditional": self.residuals_conditional,
                "std_resid_conditional": self.residuals_conditional / sd_e,
            },
            index=self._obs_index,
        )

    def fixed_effects_summary(
        self,
        method: str = "satterthwaite",
        warn_singular: bool = True,
    ) -> pd.DataFrame:
        """Return a publication/regulatory-ready fixed-effects table (estimate, SE, df, t, p, 95% CI).

        Parameters
        ----------
        method : {'satterthwaite', 'kenward_roger'}, default 'satterthwaite'
            Choose standard REML asymptotic SE with Satterthwaite df, or exact Kenward-Roger (1997)
            small-sample covariance inflation ``Phi_KR = Phi + 2 * Lambda`` (recommended for small-K
            unbalanced MEA designs; for 1-df tests under linear variance components, KR df equals
            Satterthwaite df algebraically with scale factor lambda = 1). Both methods use the exact
            Expected REML Fisher Information (matching ``SAS PROC MIXED`` and ``pbkrtest``; R's
            ``lmerTest`` uses the Observed REML Hessian, which is identical on balanced designs and
            may differ slightly on small unbalanced designs).
        warn_singular : bool, default True
            Emit a ``UserWarning`` if any variance component hit the zero boundary (singular fit),
            because boundary-dropped Satterthwaite/KR df can revert toward residual ``n - p``.
        """
        if method not in ("satterthwaite", "kenward_roger"):
            raise ValueError(f"Unsupported method={method!r}; choose 'satterthwaite' or 'kenward_roger'.")
        if self.is_singular and warn_singular:
            warnings.warn(
                f"Singular REML fit on '{self.endpoint}' (boundary-zero VCs: {self.boundary_zero_vcs}). "
                "Satterthwaite/Kenward-Roger df drops zero-boundary VCs and may be anti-conservative; "
                "cross-check against top-level cluster inference.",
                UserWarning,
                stacklevel=2,
            )
        use_kr = method == "kenward_roger" and bool(self.fixed_effect_se_kr)
        se_src = self.fixed_effect_se_kr if use_kr else self.fixed_effect_se
        t_src = self.fixed_effect_t_kr if use_kr else self.fixed_effect_t
        p_src = self.fixed_effect_p_kr if use_kr else self.fixed_effect_p
        ci_src = self.fixed_effect_ci95_kr if use_kr else self.fixed_effect_ci95

        rows = []
        for nm, est in self.fixed_effects.items():
            ci_lo, ci_hi = ci_src.get(nm, (float("nan"), float("nan")))
            rows.append({
                "term": nm,
                "estimate": est,
                "se": se_src.get(nm, float("nan")),
                "df_satterthwaite": self.fixed_effect_df.get(nm, float("nan")),
                "t_value": t_src.get(nm, float("nan")),
                "p_value": p_src.get(nm, float("nan")),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
            })
        return pd.DataFrame(rows)

    def contrast(
        self,
        L: np.ndarray | Sequence[float] | Dict[str, float],
        method: str = "kenward_roger",
        alpha: float = 0.05,
        warn_singular: bool = True,
    ) -> Dict[str, Any]:
        """Test an arbitrary 1-df or multi-df linear contrast ``H0: L @ beta = 0``.

        Implements exact Fai & Cornelius (1996) Satterthwaite multi-df F-tests (matching
        ``lmerTest::contest``) and exact Kenward & Roger (1997) scaled F-tests
        ``F* = lambda * F_KR`` with exact ``(A1, A2, m_KR, lambda)`` (matching
        ``pbkrtest::KRmodcomp`` and ``SAS PROC MIXED DDFM=KR``).

        Parameters
        ----------
        L : array-like of shape (p,) or (l, p), or dict mapping fixed-effect name -> weight
            Linear contrast vector (1-df) or full-row-rank contrast matrix (l-df).
        method : {'kenward_roger', 'satterthwaite'}, default 'kenward_roger'
        alpha : float, default 0.05
        warn_singular : bool, default True
        """
        if method not in ("satterthwaite", "kenward_roger"):
            raise ValueError(f"Unsupported method={method!r}; choose 'satterthwaite' or 'kenward_roger'.")
        if self.fixed_effect_cov is None or self._dphi_active is None or self._fisher_active_inv is None:
            raise RuntimeError("Contrast inference requires REML covariance operators from fit_reml_variance_components.")
        if self.is_singular and warn_singular:
            warnings.warn(
                f"Singular REML fit on '{self.endpoint}' (boundary-zero VCs: {self.boundary_zero_vcs}). "
                "Contrast df may be anti-conservative.",
                UserWarning,
                stacklevel=2,
            )

        names = list(self.fixed_effects.keys())
        p = len(names)
        beta = np.array([self.fixed_effects[nm] for nm in names], dtype=np.float64)

        if isinstance(L, dict):
            vec = np.zeros(p, dtype=np.float64)
            for k, w in L.items():
                if k not in self.fixed_effects:
                    raise ValueError(f"Unknown fixed-effect term {k!r}; valid terms: {names}")
                vec[names.index(k)] = float(w)
            L_mat = vec.reshape(1, p)
        else:
            arr = np.asarray(L, dtype=np.float64)
            L_mat = arr.reshape(1, -1) if arr.ndim == 1 else arr
            if L_mat.ndim != 2 or L_mat.shape[1] != p:
                raise ValueError(f"Contrast L must have {p} columns, got shape {L_mat.shape}")

        row_norms = np.linalg.norm(L_mat, axis=1)
        nonzero_rows = row_norms > 0.0
        if not np.any(nonzero_rows):
            raise ValueError("Contrast matrix L is identically zero.")
        L_unit = L_mat[nonzero_rows] / row_norms[nonzero_rows, None]
        rank = int(np.linalg.matrix_rank(L_unit))
        if rank == 0:
            raise ValueError("Contrast matrix L is identically zero.")
        if rank < L_mat.shape[0]:
            # Orthonormalize to full row rank via SVD
            _, _, vt_sv = sla.svd(L_unit, full_matrices=False)
            L_mat = vt_sv[:rank]

        l = int(L_mat.shape[0])
        W = self._fisher_active_inv
        df_max = float(self._df_reml) if np.isfinite(self._df_reml) else float(max(self.n_obs - p, 1))

        # Evaluate in internally conditioned standardized coordinates when available so
        # contrasts over huge-offset continuous covariates (e.g. raw Unix timestamps) suffer
        # zero catastrophic cancellation while remaining algebraically identical in original units.
        if (
            self._x_transform_A_inv is not None
            and self._beta_std is not None
            and self._phi_std is not None
            and self._dphi_active_std is not None
        ):
            L_eval = L_mat @ self._x_transform_A_inv
            beta_eval = self._beta_std
            Phi = self._phi_std
            Phi_kr = self._phi_kr_std if self._phi_kr_std is not None else Phi
            dPhi = self._dphi_active_std
            if l >= 2:
                C_chk = L_eval @ Phi @ L_eval.T
                C_chk = 0.5 * (C_chk + C_chk.T)
                eigs_chk = sla.eigvalsh(C_chk)
                if eigs_chk.size > 0 and (eigs_chk[-1] <= 0.0 or eigs_chk[0] <= 1e-12 * eigs_chk[-1]):
                    # Multi-df contrast spans wildly disparate raw scales (e.g. Intercept + 1e9 slope):
                    # switch to an orthonormal basis of rowspace(L_eval) so F/KR/Satterthwaite stays exact.
                    rn_e = np.linalg.norm(L_eval, axis=1)
                    L_e_unit = L_eval[rn_e > 0.0] / rn_e[rn_e > 0.0, None]
                    _, s_e, vt_e = sla.svd(L_e_unit, full_matrices=False)
                    r_e = min(l, int(np.sum(s_e > 1e-14 * s_e[0]))) if s_e.size > 0 and s_e[0] > 0.0 else 0
                    if r_e > 0:
                        L_eval = vt_e[:r_e]
                        l = int(L_eval.shape[0])
        else:
            L_eval = L_mat
            beta_eval = beta
            Phi = self.fixed_effect_cov
            Phi_kr = self.fixed_effect_cov_kr if self.fixed_effect_cov_kr is not None else Phi
            dPhi = self._dphi_active

        Lb = L_eval @ beta_eval
        C = L_eval @ Phi @ L_eval.T
        C = 0.5 * (C + C.T)
        # Scale C and W to O(1) so contrast inference is invariant across physical y-scales (1e-12..1e+12)
        s_ref = max(float(np.max(np.abs(np.diag(C)))), float(np.finfo(np.float64).tiny))
        C_sc = C / s_ref
        W_sc = W / (s_ref * s_ref)
        Lb_sc = Lb / math.sqrt(s_ref)

        if method == "satterthwaite":
            eigvals, eigvecs = sla.eigh(C_sc)
            eigvals = np.maximum(eigvals, 1e-30)
            C_inv_sc = (eigvecs * (1.0 / eigvals)[None, :]) @ eigvecs.T
            f_val = float((Lb_sc @ (C_inv_sc @ Lb_sc)) / l)
            # Fai & Cornelius (1996) eigenmode Satterthwaite df
            nu_modes = []
            for a in range(l):
                la = eigvecs[:, a] @ L_eval  # (p,)
                g_a = np.array([float(la @ (dp @ la)) for dp in dPhi], dtype=np.float64)
                denom_a = float(g_a @ (W_sc @ g_a))
                if denom_a > 1e-30 and eigvals[a] > 0.0:
                    nu_a = float(np.clip((2.0 * eigvals[a] * eigvals[a]) / denom_a, 1.0, df_max))
                else:
                    nu_a = df_max
                nu_modes.append(nu_a)
            if l == 1:
                ddf = nu_modes[0]
            else:
                if any(nv <= 2.0 for nv in nu_modes):
                    ddf = float(np.clip(min(nu_modes), 1.0, df_max))
                else:
                    E_fc = float(sum(nv / (nv - 2.0) for nv in nu_modes))
                    ddf = float(np.clip((2.0 * E_fc) / (E_fc - l), 1.0, df_max)) if E_fc > l + 1e-12 else df_max
            scale_factor = 1.0
            p_val = float(stats.f.sf(max(f_val, 0.0), l, ddf))
            est_1 = float(Lb[0]) if l == 1 else float("nan")
            se_1 = float(math.sqrt(max(C[0, 0], 0.0))) if l == 1 else float("nan")
        else:
            # Exact Kenward & Roger (1997) scaled F-test (eqs. 3-6)
            C_kr = L_eval @ Phi_kr @ L_eval.T
            C_kr = 0.5 * (C_kr + C_kr.T)
            # Ensure C_kr >= C in Loewner sense on 1-df edge cases
            if l == 1:
                C_kr[0, 0] = max(C_kr[0, 0], C[0, 0])
            C_kr_sc = C_kr / s_ref
            C_inv_sc = sla.pinvh(C_sc)
            C_kr_inv_sc = sla.pinvh(C_kr_sc)
            f_unscaled = float((Lb_sc @ (C_kr_inv_sc @ Lb_sc)) / l)

            Theta_sc = L_eval.T @ C_inv_sc @ L_eval
            n_act = len(dPhi)
            M_list = [Theta_sc @ dp for dp in dPhi]
            tr_M = np.array([float(np.trace(M_i)) for M_i in M_list], dtype=np.float64)
            A1 = float(tr_M @ (W_sc @ tr_M))
            A2 = 0.0
            for i in range(n_act):
                for j in range(i, n_act):
                    tr_ij = float(np.sum(M_list[i] * M_list[j].T))
                    if i == j:
                        A2 += float(W_sc[i, i]) * tr_ij
                    else:
                        A2 += 2.0 * float(W_sc[i, j]) * tr_ij

            if l == 1:
                # For 1-df tests under linear variance components, Kenward-Roger (1997) simplifies
                # algebraically to exact Satterthwaite df = 2 / A2 with scale_factor = 1.0,
                # avoiding the multi-df F-variance pole at m <= 4 (1 - 2*A2 <= 0 for small K <= 5).
                if A2 <= 1e-15:
                    ddf = df_max
                else:
                    ddf = float(np.clip(2.0 / A2, 1.0, df_max))
                scale_factor = 1.0
            elif A2 <= 1e-15:
                ddf = df_max
                scale_factor = 1.0
            else:
                B = (A1 + 6.0 * A2) / (2.0 * l)
                g_kr = ((l + 1.0) * A1 - (l + 4.0) * A2) / ((l + 2.0) * A2)
                denom_c = 3.0 * l + 2.0 * (1.0 - g_kr)
                c1 = g_kr / denom_c
                c2 = (l - g_kr) / denom_c
                c3 = (l + 2.0 - g_kr) / denom_c
                e_denom = 1.0 - A2 / l
                d_v1 = 1.0 + c1 * B
                d_v2 = 1.0 - c2 * B
                d_v3 = 1.0 - c3 * B

                if e_denom <= 1e-6 or d_v1 <= 1e-6 or d_v2 <= 1e-6 or d_v3 <= 1e-6:
                    # Multi-df KR F-variance expansion has hit its m <= 4 pole (small cluster count);
                    # fall back smoothly to exact Fai & Cornelius (1996) eigenmode Satterthwaite df
                    # (which has no pole at m <= 4) instead of clamping upward to 4.0 or down to 1.0.
                    eigvals_fc, eigvecs_fc = sla.eigh(C_sc)
                    eigvals_fc = np.maximum(eigvals_fc, 1e-30)
                    nu_modes = []
                    for a in range(l):
                        la = eigvecs_fc[:, a] @ L_eval
                        g_a = np.array([float(la @ (dp @ la)) for dp in dPhi], dtype=np.float64)
                        denom_a = float(g_a @ (W_sc @ g_a))
                        if denom_a > 1e-30 and eigvals_fc[a] > 0.0:
                            nu_a = float(np.clip((2.0 * eigvals_fc[a] * eigvals_fc[a]) / denom_a, 1.0, df_max))
                        else:
                            nu_a = df_max
                        nu_modes.append(nu_a)
                    if any(nv <= 2.0 for nv in nu_modes):
                        ddf = float(np.clip(min(nu_modes), 1.0, df_max))
                    else:
                        E_fc = float(sum(nv / (nv - 2.0) for nv in nu_modes))
                        ddf = float(np.clip((2.0 * E_fc) / (E_fc - l), 1.0, df_max)) if E_fc > l + 1e-12 else df_max
                    scale_factor = 1.0
                else:
                    E_star = 1.0 / e_denom
                    V_star = (2.0 / l) * d_v1 / (d_v2 * d_v2 * d_v3)
                    rho_kr = V_star / (2.0 * E_star * E_star)
                    if l * rho_kr > 1.0 + 1e-12:
                        m_kr = 4.0 + (l + 2.0) / (l * rho_kr - 1.0)
                    else:
                        m_kr = df_max
                    ddf = float(np.clip(m_kr, 1.0, df_max))
                    if ddf > 2.001:
                        scale_factor = float(np.clip(ddf / (E_star * (ddf - 2.0)), 1e-6, 1.5))
                    else:
                        scale_factor = 1.0

            f_val = float(scale_factor * f_unscaled)
            p_val = float(stats.f.sf(max(f_val, 0.0), l, ddf))
            est_1 = float(Lb[0]) if l == 1 else float("nan")
            se_1 = float(math.sqrt(max(C_kr[0, 0], 0.0))) if l == 1 else float("nan")

        out: Dict[str, Any] = {
            "method": method,
            "num_df": l,
            "den_df": ddf,
            "f_value": f_val,
            "scale_factor": scale_factor,
            "p_value": p_val,
        }
        if l == 1:
            t_val = float(est_1 / se_1) if se_1 > 0 else float("nan")
            tc = float(stats.t.ppf(1.0 - alpha / 2.0, ddf))
            out.update({
                "estimate": est_1,
                "se": se_1,
                "t_value": t_val,
                "ci_low": float(est_1 - tc * se_1),
                "ci_high": float(est_1 + tc * se_1),
            })
        return out

    def anova(
        self,
        method: str = "kenward_roger",
        warn_singular: bool = True,
    ) -> pd.DataFrame:
        """Return a Type-III omnibus ANOVA F-table across all fixed-effect terms (including multi-level
        factors and interactions), matching ``SAS PROC MIXED`` / ``lmerTest::anova`` / ``pbkrtest``.
        """
        if not self._term_col_indices:
            return pd.DataFrame(columns=["term", "num_df", "den_df", "f_value", "scale_factor", "p_value"])
        if self.is_singular and warn_singular:
            warnings.warn(
                f"Singular REML fit on '{self.endpoint}' (boundary-zero VCs: {self.boundary_zero_vcs}). "
                "ANOVA denominator df may be anti-conservative.",
                UserWarning,
                stacklevel=2,
            )
        p = len(self.fixed_effects)
        rows = []
        non_est_terms: List[str] = []
        partial_est_terms: List[str] = []
        for term, idxs in self._term_col_indices.items():
            if not idxs:
                continue
            if term in self._type3_contrast_mats:
                L_term = self._type3_contrast_mats[term]
                if L_term.shape[0] == 0:
                    non_est_terms.append(term)
                    rows.append({
                        "term": term,
                        "num_df": 0,
                        "den_df": float("nan"),
                        "f_value": float("nan"),
                        "scale_factor": float("nan"),
                        "p_value": float("nan"),
                    })
                    continue
                if L_term.shape[0] < len(idxs):
                    partial_est_terms.append(f"{term} ({L_term.shape[0]}/{len(idxs)} df)")
            else:
                L_term = np.zeros((len(idxs), p), dtype=np.float64)
                for row_i, col_j in enumerate(idxs):
                    L_term[row_i, col_j] = 1.0
            res_c = self.contrast(L_term, method=method, warn_singular=False)
            rows.append({
                "term": term,
                "num_df": res_c["num_df"],
                "den_df": res_c["den_df"],
                "f_value": res_c["f_value"],
                "scale_factor": res_c["scale_factor"],
                "p_value": res_c["p_value"],
            })
        if non_est_terms or partial_est_terms:
            msg_parts = []
            if non_est_terms:
                msg_parts.append(f"non-estimable Type-III terms (num_df=0): {non_est_terms}")
            if partial_est_terms:
                msg_parts.append(f"reduced estimable Type-III subspace: {partial_est_terms}")
            warnings.warn(
                f"Rank-deficient / missing-cell design on '{self.endpoint}' — " + "; ".join(msg_parts) + ".",
                UserWarning,
                stacklevel=2,
            )
        return pd.DataFrame(rows)


@dataclass
class _WoodburyBlock:
    """Precomputed O(q_b^2) sufficient statistics for one connected component.

    Avoids O(n_b^2) memory and O(n_b^3) Cholesky factorizations on large crossed datasets
    when total random-effect levels q_b < n_b, and falls back to exact dense n_b x n_b only
    when n_b <= q_b (e.g., singleton/near-singleton groups).
    """
    row_idx: np.ndarray
    n_b: int
    q_b: int
    q_sizes: List[int]
    q_offsets: List[int]
    X_b: np.ndarray
    XtX_b: np.ndarray
    Z_sparse: sp.csc_matrix          # (n_b, q_b) sparse 0/1 indicator matrix
    ZtZ_b: np.ndarray                # (q_b, q_b) exact Gram matrix
    ZtX_b: np.ndarray                # (q_b, p)
    codes_b: List[np.ndarray]        # per-VC 0..q_k-1 integer codes of length n_b
    use_woodbury: bool
    K_dense: Optional[List[np.ndarray]] = None  # only allocated if not use_woodbury
    Z_dense: Optional[List[np.ndarray]] = None  # only allocated if not use_woodbury


@dataclass
class _BlockStructure:
    """Precomputed block-diagonal design structure for fast exact REML + analytical gradients."""
    n: int
    p: int
    x_names: List[str]
    vc_cols: List[str]
    counts: Dict[str, int]
    X_full: np.ndarray
    codes_full: List[np.ndarray]
    blocks: List[_WoodburyBlock]
    vc_level_labels: List[List[str]] = field(default_factory=list)
    dropped_fixed_cols: List[str] = field(default_factory=list)
    fixed_col_types: Dict[str, str] = field(default_factory=dict)
    obs_index: Optional[pd.Index] = None
    term_col_indices: Dict[str, List[int]] = field(default_factory=dict)
    type3_contrast_mats: Dict[str, np.ndarray] = field(default_factory=dict)
    x_transform_A: Optional[np.ndarray] = None
    x_transform_A_inv: Optional[np.ndarray] = None
    x_transform_logdet: float = 0.0


def _expand_fixed_terms(fixed_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Expand optional interaction syntax ``'a*b'`` -> ``['a', 'b', 'a:b']`` and ``'a:b'``."""
    terms: List[str] = []
    raw_cols: List[str] = []

    def _add_term(t: str) -> None:
        if t not in terms:
            terms.append(t)

    def _add_raw(c: str) -> None:
        if c not in raw_cols:
            raw_cols.append(c)

    for fc in fixed_cols:
        s = fc.strip()
        if "*" in s:
            parts = [p.strip() for p in s.split("*") if p.strip()]
            if len(parts) < 2:
                raise ValueError(f"Invalid interaction specification: {fc!r}")
            for p_name in parts:
                _add_raw(p_name)
                _add_term(p_name)
            # Add all 2-way up to k-way interactions in order
            import itertools as _it
            for r_len in range(2, len(parts) + 1):
                for comb in _it.combinations(parts, r_len):
                    _add_term(":".join(comb))
        elif ":" in s:
            parts = [p.strip() for p in s.split(":") if p.strip()]
            if len(parts) < 2:
                raise ValueError(f"Invalid interaction specification: {fc!r}")
            for p_name in parts:
                _add_raw(p_name)
            _add_term(":".join(parts))
        else:
            _add_raw(s)
            _add_term(s)
    return terms, raw_cols


def _is_categorical_fixed(
    s: pd.Series,
    col_name: str,
    categorical_fixed_cols: Optional[Sequence[str]],
    continuous_fixed_cols: Optional[Sequence[str]] = None,
) -> bool:
    if (
        categorical_fixed_cols is not None
        and continuous_fixed_cols is not None
        and col_name in categorical_fixed_cols
        and col_name in continuous_fixed_cols
    ):
        raise ValueError(f"Column {col_name!r} cannot appear in both categorical_fixed_cols and continuous_fixed_cols.")
    if continuous_fixed_cols is not None and col_name in continuous_fixed_cols:
        return False
    if categorical_fixed_cols is not None:
        return col_name in categorical_fixed_cols
    return not (pd.api.types.is_numeric_dtype(s) and s.nunique() > 10)


_NESTING_HINT_TOKENS = ("well", "electrode", "channel", "site_well", "organoid")


def _expand_nested_vc_frame(
    df: pd.DataFrame,
    vc_cols: Sequence[str],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Resolve optional nested ``'parent/child'`` syntax in ``vc_cols`` into explicit columns.

    Supports arbitrary depth (e.g. ``'plate/well'`` or ``'donor/batch/plate/well'``).
    Returns ``(work_df, resolved_vc_names, raw_source_cols)``.
    """
    raw_cols: List[str] = []
    has_slash = any("/" in vc for vc in vc_cols)
    for vc in vc_cols:
        if "/" in vc:
            parts = [p.strip() for p in vc.split("/") if p.strip()]
            if len(parts) < 2:
                raise ValueError(f"Invalid nested VC specification: {vc!r}")
            for p in parts:
                if p not in raw_cols:
                    raw_cols.append(p)
        else:
            if vc not in raw_cols:
                raw_cols.append(vc)
    if not has_slash:
        return df, list(vc_cols), raw_cols

    work = df.copy()
    resolved: List[str] = []
    for vc in vc_cols:
        if "/" in vc:
            parts = [p.strip() for p in vc.split("/") if p.strip()]
            # Preserve NaNs if any component is missing so dropna() behaves identically
            missing_mask = work[parts].isna().any(axis=1)
            combined = work[parts[0]].astype(str)
            for p in parts[1:]:
                combined = combined + "__" + work[p].astype(str)
            work[vc] = combined.where(~missing_mask, np.nan)
        resolved.append(vc)
    return work, resolved, raw_cols


def _encode_categorical_levels(
    s: pd.Series,
    col_name: str,
    reference_level: Any = None,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Encode a categorical fixed-effect column using both treatment coding (drop_first=True,
    sorted numerically for numeric dtypes and lexicographically for strings, with optional
    explicit ``reference_level``) and sum-to-zero (``contr.sum``) coding for exact Type-III ANOVA.

    Returns ``(X_trt, trt_col_names, X_sum)``.
    """
    if pd.api.types.is_numeric_dtype(s):
        uniq_vals = sorted(s.dropna().unique().tolist())
        key_series = s
        fmt = lambda v: str(int(v)) if (isinstance(v, (int, np.integer)) or (isinstance(v, (float, np.floating)) and float(v).is_integer() and pd.api.types.is_integer_dtype(s))) else str(v)
    else:
        key_series = s.astype(str)
        uniq_vals = sorted(key_series.dropna().unique().tolist())
        fmt = str

    if reference_level is not None:
        if reference_level in uniq_vals:
            uniq_vals = [reference_level] + [v for v in uniq_vals if v != reference_level]
        elif str(reference_level) in [fmt(v) for v in uniq_vals]:
            target_s = str(reference_level)
            uniq_vals = [v for v in uniq_vals if fmt(v) == target_s] + [v for v in uniq_vals if fmt(v) != target_s]
        else:
            raise ValueError(
                f"reference_level={reference_level!r} not found in column {col_name!r}; valid levels: {uniq_vals}"
            )

    k_levels = len(uniq_vals)
    n = len(s)
    if k_levels <= 1:
        empty = np.empty((n, 0), dtype=np.float64)
        return empty, [], empty

    cat = pd.Categorical(key_series, categories=uniq_vals, ordered=True)
    codes = np.asarray(cat.codes, dtype=np.int64)
    # Treatment coding: reference = uniq_vals[0], indicators for uniq_vals[1..k-1]
    X_trt = np.zeros((n, k_levels - 1), dtype=np.float64)
    names_trt: List[str] = []
    for j in range(1, k_levels):
        X_trt[codes == j, j - 1] = 1.0
        names_trt.append(f"{col_name}_{fmt(uniq_vals[j])}")

    # Sum-to-zero (contr.sum) coding: reference = uniq_vals[0] gets -1 on all (k-1) columns
    X_sum = X_trt.copy()
    X_sum[codes == 0, :] = -1.0
    return X_trt, names_trt, X_sum


def _build_block_structure(
    df: pd.DataFrame,
    y_col: str,
    fixed_cols: Sequence[str],
    vc_cols: Sequence[str],
    categorical_fixed_cols: Optional[Sequence[str]] = None,
    continuous_fixed_cols: Optional[Sequence[str]] = None,
    warn_unnested: bool = True,
    reference_levels: Optional[Dict[str, Any]] = None,
    drop_rank_deficient: bool = False,
) -> Tuple[np.ndarray, _BlockStructure]:
    """Build fixed-effect design matrix X and partition observations into disjoint
    connected components induced by the random-effect grouping factors.

    Supports nested random-effect syntax using ``'/'`` (e.g. ``vc_cols=['plate', 'plate/well']``
    constructs unique plate-nested well IDs automatically). Emits a ``UserWarning`` if a
    well/electrode-like column appears un-nested with repeated coordinates across parent groups,
    and raises ``ValueError`` if any random effect has 1 observation per level (unidentifiable
    from residual error).

    Fixed-effect typing rule when `categorical_fixed_cols` and `continuous_fixed_cols` are None:
      - Numeric columns with > 10 unique values are treated as continuous linear covariates.
      - Non-numeric columns or numeric columns with <= 10 unique values are dummy-encoded
        (numeric categories sorted in true numerical order; pass ``reference_levels`` to pick
        an explicit reference level such as ``{'treatment': 'DMSO'}``).
    Pass `categorical_fixed_cols` or `continuous_fixed_cols` explicitly to override this heuristic.
    """
    work_df, resolved_vcs, raw_vc_cols = _expand_nested_vc_frame(df, vc_cols)
    expanded_terms, raw_fixed_cols = _expand_fixed_terms(fixed_cols)
    cols_needed = list(dict.fromkeys([y_col] + raw_fixed_cols + list(resolved_vcs) + raw_vc_cols))
    sub = work_df[cols_needed].dropna().copy()
    y_num = pd.to_numeric(sub[y_col], errors="coerce")
    finite_mask = np.isfinite(y_num.to_numpy(dtype=np.float64))

    for fc in raw_fixed_cols:
        if not _is_categorical_fixed(sub[fc], fc, categorical_fixed_cols, continuous_fixed_cols):
            fc_num = pd.to_numeric(sub[fc], errors="coerce")
            finite_mask &= np.isfinite(fc_num.to_numpy(dtype=np.float64))

    sub = sub.loc[finite_mask].copy()
    y = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=np.float64)
    n = len(y)

    # Pre-encode base fixed columns in BOTH treatment coding (human-readable contrasts)
    # and sum-to-zero (contr.sum) coding (exact invariant SAS/lmerTest Type-III ANOVA).
    # Continuous covariates are internally centered and scaled into well-conditioned X_std
    # with an exact invertible affine map X_orig = X_std @ A so arbitrarily scaled or
    # large-offset predictors (e.g., raw Unix timestamps 1.7e9 + t) never cause false rank
    # deficiency or X^T X ill-conditioning, while all outputs back-transform identically
    # to the original user parameterization.
    ref_map = reference_levels or {}
    term_sets = {frozenset(t.split(":")) for t in expanded_terms}
    fixed_col_types: Dict[str, str] = {}
    has_continuous = False
    for fc in raw_fixed_cols:
        s = sub[fc]
        if not _is_categorical_fixed(s, fc, categorical_fixed_cols, continuous_fixed_cols):
            fixed_col_types[fc] = "continuous"
            has_continuous = True
        else:
            fixed_col_types[fc] = "categorical"

    def _invert_affine_transform(A_mat: np.ndarray, orders: Sequence[int]) -> Tuple[np.ndarray, float]:
        p_dim = A_mat.shape[0]
        perm = np.argsort(np.asarray(orders, dtype=np.int64), kind="stable")
        A_p = A_mat[np.ix_(perm, perm)]
        if np.allclose(np.tril(A_p, k=-1), 0.0, atol=1e-14):
            A_p_inv = sla.solve_triangular(A_p, np.eye(p_dim, dtype=np.float64), lower=False, check_finite=False)
            inv_perm = np.empty(p_dim, dtype=np.int64)
            inv_perm[perm] = np.arange(p_dim, dtype=np.int64)
            return A_p_inv[np.ix_(inv_perm, inv_perm)], float(np.sum(np.log(np.abs(np.diag(A_p)))))
        A_inv_gen = sla.inv(A_mat)
        _, ld_gen = np.linalg.slogdet(A_mat)
        return A_inv_gen, float(ld_gen)

    def _assemble_design(allow_centering: bool) -> Tuple[
        np.ndarray, np.ndarray, List[str], Dict[str, List[int]], Optional[np.ndarray], List[int]
    ]:
        # Each column carries a canonical factor-key tuple and an exact linear expansion
        # expressing the original-scale column in terms of standardized factor keys.
        base_enc: Dict[
            str,
            Tuple[np.ndarray, List[str], np.ndarray, List[Tuple[Tuple[str, int], ...]], List[Dict[Tuple[Tuple[str, int], ...], float]]],
        ] = {}
        for fc in raw_fixed_cols:
            s = sub[fc]
            if fixed_col_types[fc] == "continuous":
                x_raw = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
                can_center = allow_centering and all(
                    (len(ts) == 1 or (ts - {fc}) in term_sets)
                    for ts in term_sets
                    if fc in ts
                )
                mu = float(np.mean(x_raw)) if n > 0 else 0.0
                sd = float(np.std(x_raw)) if n > 0 else 0.0
                if can_center and sd > 0.0:
                    x_std_col = ((x_raw - mu) / sd).reshape(-1, 1)
                    expr: Dict[Tuple[Tuple[str, int], ...], float] = {((fc, 0),): sd}
                    if mu != 0.0:
                        expr[()] = mu
                else:
                    rms = float(np.sqrt(np.mean(x_raw * x_raw))) if n > 0 else 1.0
                    sc = rms if rms > 0.0 else 1.0
                    x_std_col = (x_raw / sc).reshape(-1, 1)
                    expr = {((fc, 0),): sc}
                base_enc[fc] = (x_std_col, [fc], x_std_col, [((fc, 0),)], [expr])
            else:
                x_t, nms_t, x_s = _encode_categorical_levels(s, fc, reference_level=ref_map.get(fc))
                k_c = x_t.shape[1]
                keys_c = [((fc, i_c),) for i_c in range(k_c)]
                exprs_c = [{((fc, i_c),): 1.0} for i_c in range(k_c)]
                base_enc[fc] = (x_t, nms_t, x_s, keys_c, exprs_c)

        x_parts_l = [np.ones((n, 1), dtype=np.float64)]
        x_sum_parts_l = [np.ones((n, 1), dtype=np.float64)]
        x_names_l = ["Intercept"]
        col_keys_l: List[Tuple[Tuple[str, int], ...]] = [()]
        col_exprs_l: List[Dict[Tuple[Tuple[str, int], ...], float]] = [{(): 1.0}]
        term_idxs_l: Dict[str, List[int]] = {}

        for term in expanded_terms:
            start_col = len(x_names_l)
            if ":" not in term:
                mat_t, names_t, mat_s, keys_t, exprs_t = base_enc[term]
                if mat_t.shape[1] > 0:
                    x_parts_l.append(mat_t)
                    x_sum_parts_l.append(mat_s)
                    x_names_l.extend(names_t)
                    col_keys_l.extend(keys_t)
                    col_exprs_l.extend(exprs_t)
            else:
                parts = term.split(":")
                cur_mat, cur_names, cur_sum, cur_keys, cur_exprs = base_enc[parts[0]]
                for nxt in parts[1:]:
                    nxt_mat, nxt_names, nxt_sum, nxt_keys, nxt_exprs = base_enc[nxt]
                    if cur_mat.shape[1] == 0 or nxt_mat.shape[1] == 0:
                        cur_mat = np.empty((n, 0), dtype=np.float64)
                        cur_sum = np.empty((n, 0), dtype=np.float64)
                        cur_names, cur_keys, cur_exprs = [], [], []
                        break
                    prod_cols = []
                    prod_sum_cols = []
                    prod_names = []
                    prod_keys = []
                    prod_exprs = []
                    for i_c, nm_a in enumerate(cur_names):
                        for j_c, nm_b in enumerate(nxt_names):
                            prod_cols.append(cur_mat[:, i_c] * nxt_mat[:, j_c])
                            prod_sum_cols.append(cur_sum[:, i_c] * nxt_sum[:, j_c])
                            prod_names.append(f"{nm_a}:{nm_b}")
                            prod_keys.append(tuple(sorted(cur_keys[i_c] + nxt_keys[j_c])))
                            expr_p: Dict[Tuple[Tuple[str, int], ...], float] = {}
                            for ka, va in cur_exprs[i_c].items():
                                for kb, vb in nxt_exprs[j_c].items():
                                    kp = tuple(sorted(ka + kb))
                                    expr_p[kp] = expr_p.get(kp, 0.0) + va * vb
                            prod_exprs.append(expr_p)
                    cur_mat = np.column_stack(prod_cols)
                    cur_sum = np.column_stack(prod_sum_cols)
                    cur_names, cur_keys, cur_exprs = prod_names, prod_keys, prod_exprs
                if cur_mat.shape[1] > 0:
                    x_parts_l.append(cur_mat)
                    x_sum_parts_l.append(cur_sum)
                    x_names_l.extend(cur_names)
                    col_keys_l.extend(cur_keys)
                    col_exprs_l.extend(cur_exprs)
            term_idxs_l[term] = list(range(start_col, len(x_names_l)))

        X_m = np.hstack(x_parts_l)
        X_sum_m = np.hstack(x_sum_parts_l)
        p_m = X_m.shape[1]
        col_orders_l = [len(k) for k in col_keys_l]
        if not has_continuous:
            return X_m, X_sum_m, x_names_l, term_idxs_l, None, col_orders_l

        key_to_idx = {k: i for i, k in enumerate(col_keys_l)}
        A_m = np.zeros((p_m, p_m), dtype=np.float64)
        for j_col, expr_j in enumerate(col_exprs_l):
            for k_dep, coef_dep in expr_j.items():
                A_m[key_to_idx[k_dep], j_col] += coef_dep
        return X_m, X_sum_m, x_names_l, term_idxs_l, A_m, col_orders_l

    X, X_sum, x_names, term_col_indices, A_raw, col_orders_raw = _assemble_design(allow_centering=True)
    p = X.shape[1]

    if n <= p:
        raise ValueError(
            f"Insufficient observations (n={n}) for p={p} fixed-effect parameters in REML fit."
        )
    X_sum_raw = X_sum
    term_col_indices_raw = {t: list(idxs) for t, idxs in term_col_indices.items()}
    dropped_fixed_cols: List[str] = []
    kept_indices = list(range(p))
    rank_x = int(np.linalg.matrix_rank(X))
    if rank_x < p:
        if not drop_rank_deficient:
            raise ValueError(
                f"Fixed-effect design matrix X is rank-deficient (rank={rank_x} < p={p}). "
                "Pass drop_rank_deficient=True to drop aliased columns automatically (e.g., missing interaction cells)."
            )
        # Sequential full-rank column selection preserving Intercept -> main effects -> interactions
        kept_indices = []
        dropped_indices: List[int] = []
        for col_j in range(p):
            cand = kept_indices + [col_j]
            if int(np.linalg.matrix_rank(X[:, cand])) > len(kept_indices):
                kept_indices.append(col_j)
            else:
                dropped_indices.append(col_j)
                dropped_fixed_cols.append(x_names[col_j])

        # If a kept interaction references a dropped lower-order centered column (possible only
        # under reordered interaction-first fixed_cols), fall back to scale-only diagonal A_raw.
        if (
            A_raw is not None
            and dropped_indices
            and not np.allclose(A_raw[np.ix_(dropped_indices, kept_indices)], 0.0, atol=1e-12)
        ):
            X, X_sum, x_names, term_col_indices, A_raw, col_orders_raw = _assemble_design(allow_centering=False)
            X_sum_raw = X_sum
            term_col_indices_raw = {t: list(idxs) for t, idxs in term_col_indices.items()}
            kept_indices = []
            dropped_fixed_cols = []
            for col_j in range(X.shape[1]):
                cand = kept_indices + [col_j]
                if int(np.linalg.matrix_rank(X[:, cand])) > len(kept_indices):
                    kept_indices.append(col_j)
                else:
                    dropped_fixed_cols.append(x_names[col_j])

        old_to_new = {old_j: new_j for new_j, old_j in enumerate(kept_indices)}
        X = X[:, kept_indices]
        x_names = [x_names[j] for j in kept_indices]
        term_col_indices = {
            t: [old_to_new[j] for j in idxs if j in old_to_new]
            for t, idxs in term_col_indices.items()
        }
        p = X.shape[1]
        if n <= p:
            raise ValueError(
                f"Insufficient observations (n={n}) for p={p} fixed-effect parameters after dropping aliased columns."
            )
        warnings.warn(
            f"Fixed-effect design matrix X was rank-deficient; dropped {len(dropped_fixed_cols)} aliased "
            f"column(s): {dropped_fixed_cols}.",
            UserWarning,
            stacklevel=3,
        )

    if A_raw is not None:
        x_transform_A = A_raw[np.ix_(kept_indices, kept_indices)]
        kept_orders = [col_orders_raw[j] for j in kept_indices]
        if np.allclose(x_transform_A, np.eye(p, dtype=np.float64), atol=1e-14, rtol=0.0):
            x_transform_A = None
            x_transform_A_inv = None
            x_transform_logdet = 0.0
        else:
            x_transform_A_inv, x_transform_logdet = _invert_affine_transform(x_transform_A, kept_orders)
    else:
        x_transform_A = None
        x_transform_A_inv = None
        x_transform_logdet = 0.0

    # Exact Type-III contrast matrices in the original treatment-coded beta basis via X_sum_model.
    # Because categorical coding transforms commute with continuous covariate standardization,
    # X_std = X_sum_std @ T_std yields exact noise-free original-basis contrasts without forming
    # ill-conditioned raw X matrices. For partially rank-deficient interaction models (p_sum > p),
    # we project each term's contr.sum basis strictly onto the estimable rowspace of X_sum_orig.
    type3_contrast_mats: Dict[str, np.ndarray] = {}
    sum_cols_keep: List[int] = [0]
    sum_term_slices: Dict[str, List[int]] = {}
    for term, idxs in term_col_indices.items():
        if not idxs:
            continue
        raw_idxs = term_col_indices_raw[term]
        start_s = len(sum_cols_keep)
        sum_cols_keep.extend(raw_idxs)
        sum_term_slices[term] = list(range(start_s, len(sum_cols_keep)))
    X_sum_model = X_sum_raw[:, sum_cols_keep]
    p_sum = X_sum_model.shape[1]
    A_sum_model = A_raw[np.ix_(sum_cols_keep, sum_cols_keep)] if A_raw is not None else None
    sum_orders = [col_orders_raw[j] for j in sum_cols_keep]

    if p_sum == p and int(np.linalg.matrix_rank(X_sum_model)) == p:
        T_std, _, _, _ = sla.lstsq(X_sum_model, X)
        if float(np.max(np.abs(X_sum_model @ T_std - X))) < 1e-8:
            if A_sum_model is not None and x_transform_A is not None:
                a_scale = max(1.0, float(np.max(np.abs(x_transform_A))))
                if float(np.max(np.abs(A_sum_model @ T_std - T_std @ x_transform_A))) <= 1e-10 * a_scale:
                    T_orig = T_std
                else:
                    A_sum_inv_tmp, _ = _invert_affine_transform(A_sum_model, sum_orders)
                    T_orig = A_sum_inv_tmp @ (T_std @ x_transform_A)
            else:
                T_orig = T_std
            for term, s_idxs in sum_term_slices.items():
                type3_contrast_mats[term] = np.asarray(T_orig[s_idxs, :], dtype=np.float64)
    elif p_sum > p:
        _, s_sv, vt_sv = sla.svd(X_sum_model, full_matrices=False)
        r_sv = int(np.sum(s_sv > 1e-10 * s_sv[0])) if s_sv.size > 0 and s_sv[0] > 0 else 0
        if r_sv == p:
            N_null_std = vt_sv[r_sv:, :]
            pinv_Xs = sla.pinv(X_sum_model)
            # Confirm X and X_sum_model span the exact same column space before projecting
            if float(np.max(np.abs(X_sum_model @ (pinv_Xs @ X) - X))) < 1e-8:
                A_sum_inv = _invert_affine_transform(A_sum_model, sum_orders)[0] if A_sum_model is not None else None
                N_null_orig = (N_null_std @ A_sum_inv.T) if A_sum_inv is not None else N_null_std
                for term, s_idxs in sum_term_slices.items():
                    K_est = sla.null_space(N_null_orig[:, s_idxs]).T  # (d_est, len(s_idxs))
                    if K_est.shape[0] == 0:
                        type3_contrast_mats[term] = np.empty((0, p), dtype=np.float64)
                    else:
                        L_sum = np.zeros((K_est.shape[0], p_sum), dtype=np.float64)
                        L_sum[:, s_idxs] = K_est
                        L_sum_std = (L_sum @ A_sum_inv) if A_sum_inv is not None else L_sum
                        L_red_std = (L_sum_std @ pinv_Xs) @ X
                        L_red = (L_red_std @ x_transform_A) if x_transform_A is not None else L_red_std
                        type3_contrast_mats[term] = np.asarray(L_red, dtype=np.float64)

    L_x_ols = sla.cholesky(X.T @ X, lower=True, check_finite=False)
    codes_list: List[np.ndarray] = []
    vc_level_labels: List[List[str]] = []
    counts: Dict[str, int] = {}
    adj_rows: List[int] = []
    adj_cols: List[int] = []
    for vc in resolved_vcs:
        codes, uniques = pd.factorize(sub[vc].astype(str), sort=True)
        n_uniq = len(uniques)
        if n_uniq < 2:
            raise ValueError(
                f"Random effect '{vc}' has only {n_uniq} unique level(s); "
                "grouping factors must have at least 2 unique levels."
            )
        if n_uniq >= n:
            raise ValueError(
                f"Random effect '{vc}' has {n_uniq} unique levels for {n} observations "
                "(1 observation per level; completely unidentifiable from residual error). "
                "Remove it for cross-sectional single-observation-per-unit data."
            )
        # Reject random effects completely collinear with fixed effects (col(Z_k) <= col(X) -> P Z_k == 0)
        ZtX_k = np.zeros((n_uniq, p), dtype=np.float64)
        np.add.at(ZtX_k, codes, X)
        W_k = sla.solve_triangular(L_x_ols, ZtX_k.T, lower=True, check_finite=False)
        orth_norm_sq = float(n) - float(np.sum(W_k * W_k))
        if orth_norm_sq <= 1e-10 * float(n):
            raise ValueError(
                f"Random effect '{vc}' is completely collinear with fixed effects (REML likelihood is flat "
                f"and variance is unidentifiable). Do not include '{vc}' in both fixed_cols and vc_cols."
            )
        # Reject duplicate/identical random-effect partitions (e.g. ['plate', 'plate_copy'])
        for prev_vc, prev_codes in zip(resolved_vcs[: len(codes_list)], codes_list):
            if counts[prev_vc] == n_uniq:
                pair_keys = prev_codes.astype(np.int64) * n_uniq + codes.astype(np.int64)
                if int(np.unique(pair_keys).size) == n_uniq:
                    raise ValueError(
                        f"Random effect '{vc}' defines the exact same grouping partition as '{prev_vc}' "
                        "(their separate variances are unidentifiable)."
                    )
        codes_list.append(codes)
        vc_level_labels.append([str(u) for u in uniques])
        counts[vc] = n_uniq
        first_idx = np.full(n_uniq, -1, dtype=np.int64)
        for obs_i, g in enumerate(codes):
            if first_idx[g] == -1:
                first_idx[g] = obs_i
            else:
                adj_rows.append(first_idx[g])
                adj_cols.append(obs_i)

    # Heuristic guard against the common MEA footgun: vc_cols=['plate', 'well'] where 'well' is 'A1'..'H12'
    if warn_unnested and len(resolved_vcs) >= 2:
        for idx_c in range(1, len(resolved_vcs)):
            vc_child = resolved_vcs[idx_c]
            if "/" in vc_child or vc_child.lower().endswith("_uid"):
                continue
            low = vc_child.lower()
            if any(tok in low for tok in _NESTING_HINT_TOKENS):
                n_child = counts[vc_child]
                for parent_vc in reversed(resolved_vcs[:idx_c]):
                    n_pairs = int(sub.groupby([parent_vc, vc_child], observed=True).ngroups)
                    if n_pairs > n_child:
                        warnings.warn(
                            f"Random effect '{vc_child}' ({n_child} unique levels) repeats across '{parent_vc}' "
                            f"({n_pairs} unique {parent_vc}x{vc_child} combinations) and is being fit as CROSSED. "
                            f"If '{vc_child}' is nested within '{parent_vc}' (e.g. well labels A1..H12 reused on "
                            f"every plate), pass '{parent_vc}/{vc_child}' instead.",
                            UserWarning,
                            stacklevel=3,
                        )
                        break

    blocks: List[_WoodburyBlock] = []
    if len(vc_cols) == 0:
        blocks.append(
            _WoodburyBlock(
                row_idx=np.arange(n, dtype=np.int64),
                n_b=n,
                q_b=0,
                q_sizes=[],
                q_offsets=[],
                X_b=X,
                XtX_b=X.T @ X,
                Z_sparse=sp.csc_matrix((n, 0), dtype=np.float64),
                ZtZ_b=np.zeros((0, 0), dtype=np.float64),
                ZtX_b=np.zeros((0, p), dtype=np.float64),
                codes_b=[],
                use_woodbury=True,
            )
        )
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

        for c_id in range(n_comp):
            idx = np.where(comp_labels == c_id)[0]
            nb = len(idx)
            X_b = X[idx]
            q_sizes: List[int] = []
            q_offsets: List[int] = []
            codes_b: List[np.ndarray] = []
            row_sp: List[np.ndarray] = []
            col_sp: List[np.ndarray] = []
            offset = 0
            obs_range = np.arange(nb, dtype=np.int64)
            for codes in codes_list:
                c_sub = codes[idx]
                _, inv = np.unique(c_sub, return_inverse=True)
                qk = int(inv.max()) + 1
                q_offsets.append(offset)
                q_sizes.append(qk)
                codes_b.append(inv.astype(np.int64, copy=False))
                row_sp.append(obs_range)
                col_sp.append(inv.astype(np.int64) + offset)
                offset += qk
            qb = offset
            rows_all = np.concatenate(row_sp)
            cols_all = np.concatenate(col_sp)
            Z_sp = sp.csc_matrix(
                (np.ones(len(rows_all), dtype=np.float64), (rows_all, cols_all)),
                shape=(nb, qb),
            )
            use_woodbury = qb < nb
            ZtZ_b = (Z_sp.T @ Z_sp).toarray()
            ZtX_b = np.asarray(Z_sp.T @ X_b, dtype=np.float64)
            K_dense = None
            Z_dense = None
            if not use_woodbury:
                Z_dense = []
                K_dense = []
                for inv, qk in zip(codes_b, q_sizes):
                    Z_bm = np.zeros((nb, qk), dtype=np.float64)
                    Z_bm[obs_range, inv] = 1.0
                    Z_dense.append(Z_bm)
                    K_dense.append(Z_bm @ Z_bm.T)

            blocks.append(
                _WoodburyBlock(
                    row_idx=idx,
                    n_b=nb,
                    q_b=qb,
                    q_sizes=q_sizes,
                    q_offsets=q_offsets,
                    X_b=X_b,
                    XtX_b=X_b.T @ X_b,
                    Z_sparse=Z_sp,
                    ZtZ_b=ZtZ_b,
                    ZtX_b=ZtX_b,
                    codes_b=codes_b,
                    use_woodbury=use_woodbury,
                    K_dense=K_dense,
                    Z_dense=Z_dense,
                )
            )

    struct = _BlockStructure(
        n=n,
        p=p,
        x_names=x_names,
        vc_cols=list(resolved_vcs),
        counts=counts,
        X_full=X,
        codes_full=codes_list,
        blocks=blocks,
        vc_level_labels=vc_level_labels,
        dropped_fixed_cols=dropped_fixed_cols,
        fixed_col_types=fixed_col_types,
        obs_index=sub.index.copy(),
        term_col_indices=term_col_indices,
        type3_contrast_mats=type3_contrast_mats,
        x_transform_A=x_transform_A,
        x_transform_A_inv=x_transform_A_inv,
        x_transform_logdet=x_transform_logdet,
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

    Uses exact Woodbury / Bates-DebRoy penalized least squares (O(q_b^3)) whenever q_b < n_b,
    eliminating O(n_b^2) memory and O(n_b^3) bottlenecks on large crossed designs while
    remaining algebraically identical to dense block Cholesky (<1e-13).
    """
    m = len(struct.vc_cols)
    p = struct.p
    df_reml = struct.n - p

    y_msq = float(y @ y) / max(df_reml, 1)
    sigma_floor = max(float(np.finfo(np.float64).tiny), 1e-30 * max(y_msq, 1e-30))

    if m == 0:
        XtX = struct.X_full.T @ struct.X_full
        L_x = sla.cholesky(XtX, lower=True, check_finite=False)
        logdet_XtX = 2.0 * float(np.sum(np.log(np.diag(L_x))))
        beta = sla.cho_solve((L_x, True), struct.X_full.T @ y, check_finite=False)
        resid = y - struct.X_full @ beta
        quad = float(resid @ resid)
        sigma_e2 = max(quad / df_reml, sigma_floor)
        nll = 0.5 * (logdet_XtX + df_reml * (np.log(sigma_e2) + 1.0 + np.log(2.0 * np.pi)))
        return float(nll), np.zeros(0, dtype=np.float64), float(sigma_e2), beta

    ratios_pos = np.maximum(np.asarray(ratios, dtype=np.float64), 0.0)
    active_ks = [k for k in range(m) if ratios_pos[k] > 0.0]

    logdet_H = 0.0
    XtHinvX = np.zeros((p, p), dtype=np.float64)
    XtHinvy = np.zeros(p, dtype=np.float64)
    block_cache = []

    for blk in struct.blocks:
        y_b = y[blk.row_idx]
        if blk.use_woodbury:
            if not active_ks:
                XtHinvX += blk.XtX_b
                XtHinvy += blk.X_b.T @ y_b
                block_cache.append(("wb_zero", blk, y_b, None))
                continue

            act_idx_parts = []
            sqrt_r_parts = []
            act_slices: Dict[int, Tuple[int, int]] = {}
            pos = 0
            for k in active_ks:
                off, qk = blk.q_offsets[k], blk.q_sizes[k]
                act_idx_parts.append(np.arange(off, off + qk, dtype=np.int64))
                sqrt_r_parts.append(np.full(qk, math.sqrt(ratios_pos[k]), dtype=np.float64))
                act_slices[k] = (pos, pos + qk)
                pos += qk
            act_idx = np.concatenate(act_idx_parts)
            d_half = np.concatenate(sqrt_r_parts)
            qa = len(act_idx)

            ZtZ_aa = blk.ZtZ_b[np.ix_(act_idx, act_idx)]
            M_b = (ZtZ_aa * d_half[:, None]) * d_half[None, :]
            M_b[np.diag_indices(qa)] += 1.0
            try:
                L_M = sla.cholesky(M_b, lower=True, check_finite=False)
            except sla.LinAlgError:
                return 1e18, np.zeros(m), np.nan, np.full(p, np.nan)

            logdet_H += 2.0 * float(np.sum(np.log(np.diag(L_M))))
            UtX = d_half[:, None] * blk.ZtX_b[act_idx]
            Zty_b = np.asarray(blk.Z_sparse.T @ y_b, dtype=np.float64)
            Uty = d_half * Zty_b[act_idx]
            A_X = sla.solve_triangular(L_M, UtX, lower=True, check_finite=False)
            a_y = sla.solve_triangular(L_M, Uty, lower=True, check_finite=False)
            XtHinvX += blk.XtX_b - A_X.T @ A_X
            XtHinvy += blk.X_b.T @ y_b - A_X.T @ a_y
            block_cache.append(("wb", blk, y_b, (act_idx, d_half, act_slices, L_M, A_X, Zty_b)))
        else:
            nb = blk.n_b
            H_b = np.eye(nb, dtype=np.float64)
            for k in active_ks:
                H_b += ratios_pos[k] * blk.K_dense[k]
            try:
                L_b = sla.cholesky(H_b, lower=True, check_finite=False)
            except sla.LinAlgError:
                return 1e18, np.zeros(m), np.nan, np.full(p, np.nan)
            logdet_H += 2.0 * float(np.sum(np.log(np.diag(L_b))))
            Linv_X = sla.solve_triangular(L_b, blk.X_b, lower=True, check_finite=False)
            Linv_y = sla.solve_triangular(L_b, y_b, lower=True, check_finite=False)
            XtHinvX += Linv_X.T @ Linv_X
            XtHinvy += Linv_X.T @ Linv_y
            block_cache.append(("dense", blk, y_b, (L_b, Linv_X, Linv_y)))

    try:
        L_x = sla.cholesky(XtHinvX, lower=True, check_finite=False)
    except sla.LinAlgError:
        return 1e18, np.zeros(m), np.nan, np.full(p, np.nan)

    logdet_XtHinvX = 2.0 * float(np.sum(np.log(np.diag(L_x))))
    beta = sla.cho_solve((L_x, True), XtHinvy, check_finite=False)

    quad = 0.0
    tr_P_K = np.zeros(m, dtype=np.float64)
    quad_K = np.zeros(m, dtype=np.float64)

    for mode, blk, y_b, cache in block_cache:
        if mode == "wb_zero":
            r_b = y_b - blk.X_b @ beta
            quad += float(r_b @ r_b)
            if need_grad:
                Ztr_b = np.asarray(blk.Z_sparse.T @ r_b, dtype=np.float64)
                W_Z = sla.solve_triangular(L_x, blk.ZtX_b.T, lower=True, check_finite=False)
                w_col_sq = np.sum(W_Z * W_Z, axis=0)
                diag_ZtZ = np.diag(blk.ZtZ_b)
                for k in range(m):
                    off, qk = blk.q_offsets[k], blk.q_sizes[k]
                    tr_P_K[k] += float(np.sum(diag_ZtZ[off : off + qk]) - np.sum(w_col_sq[off : off + qk]))
                    z_r = Ztr_b[off : off + qk]
                    quad_K[k] += float(z_r @ z_r)
        elif mode == "wb":
            act_idx, d_half, act_slices, L_M, A_X, Zty_b = cache
            r_b = y_b - blk.X_b @ beta
            Ztr_b = Zty_b - blk.ZtX_b @ beta
            Utr = d_half * Ztr_b[act_idx]
            u_hat = sla.cho_solve((L_M, True), Utr, check_finite=False)
            v_hat = d_half * u_hat
            # Cancellation-free Penalized Least Squares identity: r^T H^-1 r = ||e_b||^2 + ||u_hat||^2
            e_b = r_b.copy()
            for k in active_ks:
                a0, a1 = act_slices[k]
                e_b -= v_hat[a0:a1][blk.codes_b[k]]
            quad += float(e_b @ e_b) + float(u_hat @ u_hat)

            if need_grad:
                # Z^T (H^-1 r) = Z^T e_b = Z^T r - (Z^T Z_a) v_hat
                Zt_Py = Ztr_b - blk.ZtZ_b[:, act_idx] @ v_hat
                qa = len(act_idx)
                UtZ = d_half[:, None] * blk.ZtZ_b[act_idx, :]
                A_Z = sla.solve_triangular(L_M, UtZ, lower=True, check_finite=False)
                XtHinvZ = blk.ZtX_b.T - A_X.T @ A_Z  # (p, q_b)
                W_Z = sla.solve_triangular(L_x, XtHinvZ, lower=True, check_finite=False)
                w_col_sq = np.sum(W_Z * W_Z, axis=0)

                # Exact cancellation-free tr(Z_k^T H^-1 Z_k) = (q_k - ||L_M^-1[:, s_k]||_F^2) / r_k for active k
                L_M_inv = sla.solve_triangular(L_M, np.eye(qa, dtype=np.float64), lower=True, check_finite=False)
                lminv_col_sq = np.sum(L_M_inv * L_M_inv, axis=0)
                az_col_sq = np.sum(A_Z * A_Z, axis=0)
                diag_ZtZ = np.diag(blk.ZtZ_b)

                for k in range(m):
                    off, qk = blk.q_offsets[k], blk.q_sizes[k]
                    if k in act_slices:
                        a0, a1 = act_slices[k]
                        tr_Hinv_K = (qk - float(np.sum(lminv_col_sq[a0:a1]))) / ratios_pos[k]
                    else:
                        tr_Hinv_K = float(np.sum(diag_ZtZ[off : off + qk]) - np.sum(az_col_sq[off : off + qk]))
                    tr_P_K[k] += tr_Hinv_K - float(np.sum(w_col_sq[off : off + qk]))
                    z_py = Zt_Py[off : off + qk]
                    quad_K[k] += float(z_py @ z_py)
        else:
            L_b, Linv_X, Linv_y = cache
            Linv_r = Linv_y - Linv_X @ beta
            quad += float(Linv_r @ Linv_r)
            if need_grad:
                Py_b = sla.solve_triangular(L_b, Linv_r, lower=True, trans="T", check_finite=False)
                W_b = sla.solve_triangular(L_x, Linv_X.T, lower=True, check_finite=False).T
                Z_cat = np.hstack(blk.Z_dense)
                A_cat = sla.solve_triangular(L_b, Z_cat, lower=True, check_finite=False)
                B_cat = W_b.T @ A_cat
                a_col_sq = np.sum(A_cat * A_cat, axis=0)
                b_col_sq = np.sum(B_cat * B_cat, axis=0)
                offset = 0
                for k, Z_bm in enumerate(blk.Z_dense):
                    qk = Z_bm.shape[1]
                    tr_P_K[k] += float(np.sum(a_col_sq[offset : offset + qk]) - np.sum(b_col_sq[offset : offset + qk]))
                    offset += qk
                    z_py = Z_bm.T @ Py_b
                    quad_K[k] += float(z_py @ z_py)

    sigma_e2 = max(quad / df_reml, sigma_floor)
    nll = 0.5 * (logdet_H + logdet_XtHinvX + df_reml * (np.log(sigma_e2) + 1.0 + np.log(2.0 * np.pi)))
    grad = 0.5 * (tr_P_K - quad_K / sigma_e2) if need_grad else np.zeros(m)
    return float(nll), grad, float(sigma_e2), beta


def _compute_blups_and_residuals(
    ratios: np.ndarray,
    beta: np.ndarray,
    y: np.ndarray,
    struct: _BlockStructure,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Dict[str, float]]]:
    """Compute exact O(q_b^3) Henderson/empirical-Bayes BLUPs u_hat = G Z^T V^-1 (y - X beta),
    marginal/conditional fitted values, and marginal/conditional residuals.
    """
    m = len(struct.vc_cols)
    fitted_marg = struct.X_full @ beta
    resid_marg = y - fitted_marg
    if m == 0:
        return fitted_marg, fitted_marg.copy(), resid_marg, resid_marg.copy(), {}

    ratios_pos = np.maximum(np.asarray(ratios, dtype=np.float64), 0.0)
    active_ks = [k for k in range(m) if ratios_pos[k] > 0.0]
    u_global = [np.zeros(struct.counts[vc], dtype=np.float64) for vc in struct.vc_cols]
    resid_cond = resid_marg.copy()

    if active_ks:
        for blk in struct.blocks:
            r_b = resid_marg[blk.row_idx]
            if blk.use_woodbury:
                act_idx_parts = []
                sqrt_r_parts = []
                act_slices: Dict[int, Tuple[int, int]] = {}
                pos = 0
                for k in active_ks:
                    off, qk = blk.q_offsets[k], blk.q_sizes[k]
                    act_idx_parts.append(np.arange(off, off + qk, dtype=np.int64))
                    sqrt_r_parts.append(np.full(qk, math.sqrt(ratios_pos[k]), dtype=np.float64))
                    act_slices[k] = (pos, pos + qk)
                    pos += qk
                act_idx = np.concatenate(act_idx_parts)
                d_half = np.concatenate(sqrt_r_parts)
                qa = len(act_idx)
                ZtZ_aa = blk.ZtZ_b[np.ix_(act_idx, act_idx)]
                M_b = (ZtZ_aa * d_half[:, None]) * d_half[None, :]
                M_b[np.diag_indices(qa)] += 1.0
                L_M = sla.cholesky(M_b, lower=True, check_finite=False)
                Ztr_b = np.asarray(blk.Z_sparse.T @ r_b, dtype=np.float64)
                u_tilde = sla.cho_solve((L_M, True), d_half * Ztr_b[act_idx], check_finite=False)
                v_hat = d_half * u_tilde  # Exact BLUP vector u_hat_a = D^1/2 M^-1 D^1/2 Z_a^T r_b
                e_b = r_b.copy()
                for k in active_ks:
                    a0, a1 = act_slices[k]
                    uk_loc = v_hat[a0:a1]
                    e_b -= uk_loc[blk.codes_b[k]]
                    uniq_g = np.unique(struct.codes_full[k][blk.row_idx])
                    u_global[k][uniq_g] = uk_loc
                resid_cond[blk.row_idx] = e_b
            else:
                nb = blk.n_b
                H_b = np.eye(nb, dtype=np.float64)
                for k in active_ks:
                    H_b += ratios_pos[k] * blk.K_dense[k]
                L_b = sla.cholesky(H_b, lower=True, check_finite=False)
                w_b = sla.cho_solve((L_b, True), r_b, check_finite=False)
                e_b = r_b.copy()
                for k in active_ks:
                    uk_loc = ratios_pos[k] * (blk.Z_dense[k].T @ w_b)
                    e_b -= blk.Z_dense[k] @ uk_loc
                    uniq_g = np.unique(struct.codes_full[k][blk.row_idx])
                    u_global[k][uniq_g] = uk_loc
                resid_cond[blk.row_idx] = e_b

    fitted_cond = y - resid_cond
    blups: Dict[str, Dict[str, float]] = {}
    for k, vc in enumerate(struct.vc_cols):
        labels = struct.vc_level_labels[k] if k < len(struct.vc_level_labels) else [str(i) for i in range(len(u_global[k]))]
        blups[vc] = {lbl: float(val) for lbl, val in zip(labels, u_global[k])}
    return fitted_marg, fitted_cond, resid_marg, resid_cond, blups


def _compute_reml_inference(
    ratios: np.ndarray,
    sigma_e2: float,
    beta: np.ndarray,
    struct: _BlockStructure,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Dict[str, float],
    Dict[str, float],
    Dict[str, float],
    Dict[str, float],
    Dict[str, Tuple[float, float]],
    bool,
    List[str],
]:
    """Compute exact REML fixed-effect covariance Phi = sigma_e2 * (X^T H^-1 X)^-1,
    exact REML expected Fisher Information Matrix I(theta) in O(q_b^3), and exact
    Satterthwaite degrees of freedom (Fai & Cornelius 1996 / lmerTest Kuznetsova et al. 2017)
    with boundary-zero variance-component handling.
    """
    m = len(struct.vc_cols)
    p = struct.p
    df_reml = float(struct.n - p)
    ratios_pos = np.maximum(np.asarray(ratios, dtype=np.float64), 0.0)
    total_ratio = 1.0 + float(np.sum(ratios_pos))
    boundary_zero_vcs = [
        struct.vc_cols[k] for k in range(m) if ratios_pos[k] <= 1e-10 * total_ratio
    ]
    is_singular = len(boundary_zero_vcs) > 0
    active_ks = [k for k in range(m) if ratios_pos[k] > 1e-10 * total_ratio]

    A_inv = struct.x_transform_A_inv
    beta_orig = (A_inv @ beta) if A_inv is not None else beta

    if m == 0:
        XtX = struct.X_full.T @ struct.X_full
        L_x = sla.cholesky(XtX, lower=True, check_finite=False)
        Phi_std = sigma_e2 * sla.cho_solve((L_x, True), np.eye(p, dtype=np.float64), check_finite=False)
        if A_inv is not None:
            Phi = A_inv @ Phi_std @ A_inv.T
            Phi = 0.5 * (Phi + Phi.T)
        else:
            Phi = Phi_std
        fisher = np.array([[df_reml / (2.0 * sigma_e2 * sigma_e2)]], dtype=np.float64)
        se_d, df_d, t_d, p_d, ci_d = {}, {}, {}, {}, {}
        tc = float(stats.t.ppf(0.975, df_reml))
        for j, nm in enumerate(struct.x_names):
            se = float(np.sqrt(max(Phi[j, j], 0.0)))
            tval = float(beta_orig[j] / se) if se > 0 else float("nan")
            pval = float(2.0 * stats.t.sf(abs(tval), df=df_reml)) if np.isfinite(tval) else float("nan")
            se_d[nm], df_d[nm], t_d[nm], p_d[nm] = se, df_reml, tval, pval
            ci_d[nm] = (float(beta_orig[j] - tc * se), float(beta_orig[j] + tc * se))
        dphi_ols_std = [Phi_std / max(sigma_e2, 1e-30)]
        dphi_ols = [Phi / max(sigma_e2, 1e-30)]
        fisher_inv_ols = np.array([[2.0 * sigma_e2 * sigma_e2 / max(df_reml, 1.0)]], dtype=np.float64)
        return (
            Phi, Phi.copy(), fisher,
            se_d, df_d, t_d, p_d, ci_d,
            dict(se_d), dict(t_d), dict(p_d), dict(ci_d),
            False, [],
            dphi_ols, fisher_inv_ols,
            Phi_std, Phi_std.copy(), dphi_ols_std,
        )

    # Pass 1: accumulate X^T H^-1 X, X^T H^-2 X, X^T H^-3 X, tr(H^-2), and per-block operators
    XtHinvX = np.zeros((p, p), dtype=np.float64)
    XtH2X = np.zeros((p, p), dtype=np.float64)
    XtH3X = np.zeros((p, p), dtype=np.float64)
    tr_Hinv2_total = 0.0
    blk_ops = []

    for blk in struct.blocks:
        if not active_ks:
            XtHinvX += blk.XtX_b
            XtH2X += blk.XtX_b
            XtH3X += blk.XtX_b
            tr_Hinv2_total += float(blk.n_b)
            blk_ops.append(("zero", blk, None))
        elif blk.use_woodbury:
            act_idx_parts = []
            sqrt_r_parts = []
            act_slices: Dict[int, Tuple[int, int]] = {}
            pos = 0
            for k in active_ks:
                off, qk = blk.q_offsets[k], blk.q_sizes[k]
                act_idx_parts.append(np.arange(off, off + qk, dtype=np.int64))
                sqrt_r_parts.append(np.full(qk, math.sqrt(ratios_pos[k]), dtype=np.float64))
                act_slices[k] = (pos, pos + qk)
                pos += qk
            act_idx = np.concatenate(act_idx_parts)
            d_half = np.concatenate(sqrt_r_parts)
            qa = len(act_idx)

            ZtZ_aa = blk.ZtZ_b[np.ix_(act_idx, act_idx)]
            M_b = (ZtZ_aa * d_half[:, None]) * d_half[None, :]
            M_b[np.diag_indices(qa)] += 1.0
            L_M = sla.cholesky(M_b, lower=True, check_finite=False)
            L_M_inv = sla.solve_triangular(L_M, np.eye(qa, dtype=np.float64), lower=True, check_finite=False)
            M_inv = L_M_inv.T @ L_M_inv
            M_inv2 = M_inv @ M_inv
            M_inv3 = M_inv2 @ M_inv

            UtX = d_half[:, None] * blk.ZtX_b[act_idx]
            A_X = L_M_inv @ UtX
            XtHinvX += blk.XtX_b - A_X.T @ A_X
            XtH2X += blk.XtX_b - UtX.T @ ((M_inv + M_inv2) @ UtX)
            XtH3X += blk.XtX_b - UtX.T @ ((M_inv + M_inv2 + M_inv3) @ UtX)
            tr_Hinv2_total += float(blk.n_b - qa) + float(np.trace(M_inv2))

            # C_b = Z^T H^-1 Z, XtHinvZ = X^T H^-1 Z, XtH2Z = X^T H^-2 Z
            UtZ = d_half[:, None] * blk.ZtZ_b[act_idx, :]
            A_Z = L_M_inv @ UtZ
            C_b = blk.ZtZ_b - A_Z.T @ A_Z
            # Overwrite active-active subblock with cancellation-free D^-1/2 (I - M^-1) D^-1/2
            inv_d = 1.0 / d_half
            C_aa = ((np.eye(qa, dtype=np.float64) - M_inv) * inv_d[:, None]) * inv_d[None, :]
            C_b[np.ix_(act_idx, act_idx)] = C_aa

            XtHinvZ = blk.ZtX_b.T - A_X.T @ A_Z
            XtH2Z = blk.ZtX_b.T - UtX.T @ ((M_inv + M_inv2) @ UtZ)

            # tr(Z_k^T H^-2 Z_k) per VC k
            tr_ZH2Z = np.zeros(m, dtype=np.float64)
            M_diff = M_inv - M_inv2
            M_sum2 = M_inv + M_inv2
            diag_ZtZ = np.diag(blk.ZtZ_b)
            for k in range(m):
                off, qk = blk.q_offsets[k], blk.q_sizes[k]
                if k in act_slices:
                    a0, a1 = act_slices[k]
                    tr_ZH2Z[k] = float(np.trace(M_diff[a0:a1, a0:a1])) / ratios_pos[k]
                else:
                    UtZk = UtZ[:, off : off + qk]
                    tr_ZH2Z[k] = float(np.sum(diag_ZtZ[off : off + qk]) - np.sum(UtZk * (M_sum2 @ UtZk)))

            blk_ops.append(("wb", blk, (C_b, XtHinvZ, XtH2Z, tr_ZH2Z)))
        else:
            nb = blk.n_b
            H_b = np.eye(nb, dtype=np.float64)
            for k in active_ks:
                H_b += ratios_pos[k] * blk.K_dense[k]
            L_b = sla.cholesky(H_b, lower=True, check_finite=False)
            H_inv = sla.cho_solve((L_b, True), np.eye(nb, dtype=np.float64), check_finite=False)
            H_inv2 = H_inv @ H_inv
            HinvX = H_inv @ blk.X_b
            H2X = H_inv2 @ blk.X_b
            XtHinvX += blk.X_b.T @ HinvX
            XtH2X += blk.X_b.T @ H2X
            XtH3X += HinvX.T @ H2X
            tr_Hinv2_total += float(np.trace(H_inv2))
            Z_cat = np.hstack(blk.Z_dense)
            HinvZ = H_inv @ Z_cat
            C_b = Z_cat.T @ HinvZ
            XtHinvZ = blk.X_b.T @ HinvZ
            XtH2Z = H2X.T @ Z_cat
            tr_ZH2Z = np.zeros(m, dtype=np.float64)
            for k in range(m):
                off, qk = blk.q_offsets[k], blk.q_sizes[k]
                tr_ZH2Z[k] = float(np.sum(HinvZ[:, off : off + qk] ** 2))
            blk_ops.append(("dense", blk, (C_b, XtHinvZ, XtH2Z, tr_ZH2Z)))

    L_x = sla.cholesky(XtHinvX, lower=True, check_finite=False)
    Psi = sla.cho_solve((L_x, True), np.eye(p, dtype=np.float64), check_finite=False)
    Phi = sigma_e2 * Psi

    # Exact REML Expected Fisher Information Matrix I(theta) for theta = (sigma_1^2..sigma_m^2, sigma_e^2)
    G = sla.solve_triangular(L_x, sla.solve_triangular(L_x, XtH2X, lower=True, check_finite=False).T, lower=True, check_finite=False).T
    G3 = sla.solve_triangular(L_x, sla.solve_triangular(L_x, XtH3X, lower=True, check_finite=False).T, lower=True, check_finite=False).T

    # S_k = sum_b Q_{b,k} Q_{b,k}^T  (p x p)
    S_list = [np.zeros((p, p), dtype=np.float64) for _ in range(m)]
    Q_blocks: List[np.ndarray] = []
    T_blocks: List[np.ndarray] = []

    for mode, blk, op in blk_ops:
        if mode == "zero":
            Q_b = sla.solve_triangular(L_x, blk.ZtX_b.T, lower=True, check_finite=False)
            T_b = Q_b
        else:
            _, XtHinvZ, XtH2Z, _ = op
            Q_b = sla.solve_triangular(L_x, XtHinvZ, lower=True, check_finite=False)
            T_b = sla.solve_triangular(L_x, XtH2Z, lower=True, check_finite=False)
        Q_blocks.append(Q_b)
        T_blocks.append(T_b)
        for k in range(m):
            off, qk = blk.q_offsets[k], blk.q_sizes[k]
            Qk = Q_b[:, off : off + qk]
            S_list[k] += Qk @ Qk.T

    tr_mat = np.zeros((m + 1, m + 1), dtype=np.float64)
    # (k, l) for k, l in 0..m-1
    for k in range(m):
        for l in range(k, m):
            acc = float(np.sum(S_list[k] * S_list[l]))
            for b_i, (mode, blk, op) in enumerate(blk_ops):
                ok, qk = blk.q_offsets[k], blk.q_sizes[k]
                ol, ql = blk.q_offsets[l], blk.q_sizes[l]
                C_kl = blk.ZtZ_b[ok : ok + qk, ol : ol + ql] if mode == "zero" else op[0][ok : ok + qk, ol : ol + ql]
                Qk = Q_blocks[b_i][:, ok : ok + qk]
                Ql = Q_blocks[b_i][:, ol : ol + ql]
                acc += float(np.sum(C_kl * C_kl)) - 2.0 * float(np.sum((Qk @ C_kl) * Ql))
            tr_mat[k, l] = acc
            tr_mat[l, k] = acc

    # (k, m) residual cross-terms: tr(P_H K_k P_H)
    for k in range(m):
        acc = float(np.sum(G * S_list[k]))
        for b_i, (mode, blk, op) in enumerate(blk_ops):
            ok, qk = blk.q_offsets[k], blk.q_sizes[k]
            tr_z2 = float(np.sum(np.diag(blk.ZtZ_b)[ok : ok + qk])) if mode == "zero" else float(op[3][k])
            Qk = Q_blocks[b_i][:, ok : ok + qk]
            Tk = T_blocks[b_i][:, ok : ok + qk]
            acc += tr_z2 - 2.0 * float(np.sum(Qk * Tk))
        tr_mat[k, m] = acc
        tr_mat[m, k] = acc

    # (m, m) residual-residual term: tr(P_H^2)
    tr_mat[m, m] = tr_Hinv2_total - 2.0 * float(np.trace(G3)) + float(np.sum(G * G))

    fisher = tr_mat / (2.0 * sigma_e2 * sigma_e2)
    fisher = 0.5 * (fisher + fisher.T)

    # Exact Satterthwaite df + Kenward-Roger (1997) small-sample covariance Phi_KR = Phi + 2*Lambda
    # (dropping boundary-zero VCs per SAS/lmerTest/pbkrtest)
    L_x_inv = sla.solve_triangular(L_x, np.eye(p, dtype=np.float64), lower=True, check_finite=False)

    active_theta_idx = active_ks + [m]
    # Perform eigendecomposition in dimensionless H-units (0.5 * tr_mat) so KR/Satterthwaite
    # inference is strictly invariant across physical y-scales (1e-12 .. 1e+12).
    I_act_H = 0.5 * tr_mat[np.ix_(active_theta_idx, active_theta_idx)]
    I_act_H = 0.5 * (I_act_H + I_act_H.T)
    eigvals, eigvecs = sla.eigh(I_act_H)
    tol = max(float(np.max(eigvals)) * 1e-10, 1e-14) if len(eigvals) else 1e-14
    inv_eigs = np.where(eigvals > tol, 1.0 / np.maximum(eigvals, tol), 0.0)
    I_act_H_inv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T
    I_act_inv = (sigma_e2 * sigma_e2) * I_act_H_inv

    # Exact O(q_b^3) Kenward-Roger Lambda in dimensionless H-units:
    # Lambda = sigma_e^2 * L_x^-T * [sum_{r,s in act} W_H_rs * (Q_tilde[r,s] - P_tilde[r] @ P_tilde[s])] * L_x^-1
    P_tilde = S_list + [G]
    n_act = len(active_theta_idx)
    inner_kr_H = np.zeros((p, p), dtype=np.float64)
    for ia in range(n_act):
        r = active_theta_idx[ia]
        for ja in range(ia, n_act):
            s = active_theta_idx[ja]
            w_rs = float(I_act_H_inv[ia, ja])
            if abs(w_rs) < 1e-30:
                continue
            if r < m and s < m:
                Q_rs = np.zeros((p, p), dtype=np.float64)
                for b_i, (mode, blk, op) in enumerate(blk_ops):
                    or_, qr = blk.q_offsets[r], blk.q_sizes[r]
                    os_, qs = blk.q_offsets[s], blk.q_sizes[s]
                    C_rs = blk.ZtZ_b[or_ : or_ + qr, os_ : os_ + qs] if mode == "zero" else op[0][or_ : or_ + qr, os_ : os_ + qs]
                    Qr = Q_blocks[b_i][:, or_ : or_ + qr]
                    Qs = Q_blocks[b_i][:, os_ : os_ + qs]
                    Q_rs += (Qr @ C_rs) @ Qs.T
            elif r < m and s == m:
                Q_rs = np.zeros((p, p), dtype=np.float64)
                for b_i, (mode, blk, op) in enumerate(blk_ops):
                    or_, qr = blk.q_offsets[r], blk.q_sizes[r]
                    Qr = Q_blocks[b_i][:, or_ : or_ + qr]
                    Tr = T_blocks[b_i][:, or_ : or_ + qr]
                    Q_rs += Qr @ Tr.T
            else:
                Q_rs = G3
            term = Q_rs - P_tilde[r] @ P_tilde[s]
            if ia == ja:
                inner_kr_H += w_rs * term
            else:
                inner_kr_H += w_rs * (term + term.T)

    Lambda_kr = sigma_e2 * (L_x_inv.T @ inner_kr_H @ L_x_inv)
    Lambda_kr = 0.5 * (Lambda_kr + Lambda_kr.T)
    Phi_std = Phi
    Phi_kr_std = Phi_std + 2.0 * Lambda_kr
    Phi_kr_std = 0.5 * (Phi_kr_std + Phi_kr_std.T)

    dphi_active_std = [
        0.5 * ((L_x_inv.T @ P_tilde[r] @ L_x_inv) + (L_x_inv.T @ P_tilde[r] @ L_x_inv).T)
        for r in active_theta_idx
    ]
    if A_inv is not None:
        Phi = A_inv @ Phi_std @ A_inv.T
        Phi = 0.5 * (Phi + Phi.T)
        Phi_kr = A_inv @ Phi_kr_std @ A_inv.T
        Phi_kr = 0.5 * (Phi_kr + Phi_kr.T)
        dphi_active = [
            0.5 * ((A_inv @ dp @ A_inv.T) + (A_inv @ dp @ A_inv.T).T)
            for dp in dphi_active_std
        ]
    else:
        Phi = Phi_std
        Phi_kr = Phi_kr_std
        dphi_active = dphi_active_std

    se_d: Dict[str, float] = {}
    df_d: Dict[str, float] = {}
    t_d: Dict[str, float] = {}
    p_d: Dict[str, float] = {}
    ci_d: Dict[str, Tuple[float, float]] = {}
    se_kr_d: Dict[str, float] = {}
    t_kr_d: Dict[str, float] = {}
    p_kr_d: Dict[str, float] = {}
    ci_kr_d: Dict[str, Tuple[float, float]] = {}

    for j, nm in enumerate(struct.x_names):
        if A_inv is not None:
            w_j = A_inv[j, :]
            u_j = L_x_inv @ w_j
            v_j_H = float(max(u_j @ u_j, 0.0))
            v_j = float(max(sigma_e2 * v_j_H, 0.0))
            v_j_kr = float(max(float(w_j @ (Phi_kr_std @ w_j)), v_j))
        else:
            u_j = L_x_inv[:, j]
            v_j_H = float(max(Psi[j, j], 0.0))
            v_j = float(max(Phi[j, j], 0.0))
            v_j_kr = float(max(Phi_kr[j, j], v_j))
        se = float(math.sqrt(v_j))
        se_kr = float(math.sqrt(v_j_kr))
        u_norm = math.sqrt(v_j_H)
        if u_norm > 0.0:
            u_hat = u_j / u_norm
            g_full = np.empty(m + 1, dtype=np.float64)
            for k in range(m):
                g_full[k] = float(u_hat @ (S_list[k] @ u_hat))
            g_full[m] = float(u_hat @ (G @ u_hat))
            g_act = g_full[active_theta_idx]
            denom_H = float(g_act @ (I_act_H_inv @ g_act))
            if denom_H > 1e-30:
                df_satt = float(np.clip(2.0 / denom_H, 1.0, df_reml))
            else:
                df_satt = df_reml
        else:
            df_satt = df_reml

        bj = float(beta_orig[j])
        tval = float(bj / se) if se > 0 else float("nan")
        pval = float(2.0 * stats.t.sf(abs(tval), df=df_satt)) if np.isfinite(tval) else float("nan")
        tval_kr = float(bj / se_kr) if se_kr > 0 else float("nan")
        pval_kr = float(2.0 * stats.t.sf(abs(tval_kr), df=df_satt)) if np.isfinite(tval_kr) else float("nan")
        tc = float(stats.t.ppf(0.975, df_satt))
        se_d[nm] = se
        df_d[nm] = df_satt
        t_d[nm] = tval
        p_d[nm] = pval
        ci_d[nm] = (float(bj - tc * se), float(bj + tc * se))
        se_kr_d[nm] = se_kr
        t_kr_d[nm] = tval_kr
        p_kr_d[nm] = pval_kr
        ci_kr_d[nm] = (float(bj - tc * se_kr), float(bj + tc * se_kr))

    return (
        Phi, Phi_kr, fisher,
        se_d, df_d, t_d, p_d, ci_d,
        se_kr_d, t_kr_d, p_kr_d, ci_kr_d,
        is_singular, boundary_zero_vcs,
        dphi_active, I_act_inv,
        Phi_std, Phi_kr_std, dphi_active_std,
    )


_REML_RATIO_UPPER = 1e9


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

    bounds = [(0.0, _REML_RATIO_UPPER)] * m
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
    cross_check_statsmodels: bool = False,
    categorical_fixed_cols: Optional[Sequence[str]] = None,
    continuous_fixed_cols: Optional[Sequence[str]] = None,
    reference_levels: Optional[Dict[str, Any]] = None,
    drop_rank_deficient: bool = False,
) -> VarianceComponentResult:
    """Fit exact crossed/nested REML variance components & Satterthwaite/KR fixed-effect inference.

    Uses O(q_b^3) Woodbury / penalized-least-squares exact REML whenever q_b < n_b, returning
    variance components, ICCs, fixed-effect estimates, standard errors, Satterthwaite & Kenward-
    Roger degrees of freedom, t-statistics, p-values, 95% CIs, Type-III ANOVA, exact BLUPs,
    marginal/conditional residuals, and singular-fit diagnostics.

    Parameters
    ----------
    cross_check_statsmodels : bool, default False
        If True, additionally fits ``statsmodels.MixedLM`` for external verification (slower on
        large crossed models and prone to statsmodels convergence warnings; intended for audits).
    categorical_fixed_cols : sequence of str, optional
        Explicitly mark which fixed columns are categorical (overrides the default heuristic).
    continuous_fixed_cols : sequence of str, optional
        Explicitly force listed numeric fixed columns to be modeled as continuous linear terms
        even when they have <= 10 unique values (e.g., 5-point ``log_conc`` or ``DIV``).
    reference_levels : dict, optional
        Optional mapping ``{fixed_col: ref_value}`` to set an explicit reference level for
        categorical fixed effects (e.g. ``{'treatment': 'DMSO'}``).
    drop_rank_deficient : bool, default False
        If True, automatically drops aliased/zero columns from rank-deficient fixed-effect
        design matrices (e.g., missing cells in ``a*b`` interactions) with a ``UserWarning``,
        matching ``lme4::lmer`` / ``SAS PROC MIXED``. If False, raises ``ValueError``.

    Notes
    -----
    Satterthwaite and Kenward-Roger degrees of freedom are computed from the exact **Expected**
    REML Fisher Information ``I_ij = 0.5 * tr(P V_i P V_j)`` (matching ``SAS PROC MIXED`` and
    ``pbkrtest::KRmodcomp``). R's ``lmerTest`` uses the Observed REML Hessian, which coincides
    with Expected Information on balanced designs and can differ slightly on small unbalanced
    designs.
    """
    y, struct = _build_block_structure(
        df, y_col, fixed_cols, vc_cols,
        categorical_fixed_cols=categorical_fixed_cols,
        continuous_fixed_cols=continuous_fixed_cols,
        reference_levels=reference_levels,
        drop_rank_deficient=drop_rank_deficient,
    )
    m = len(vc_cols)
    starts = [
        np.full(m, 0.2, dtype=np.float64),
        np.full(m, 1.0, dtype=np.float64),
        np.full(m, 0.02, dtype=np.float64),
    ]
    ratios, nll_std, sigma_e2, beta_std, converged = _fit_from_struct(y, struct, starts)
    upper_capped_vcs = [
        name for name, r_k in zip(vc_cols, ratios) if r_k >= 0.999 * _REML_RATIO_UPPER
    ]
    if upper_capped_vcs:
        warnings.warn(
            f"REML variance ratio(s) for {upper_capped_vcs} hit the upper optimization bound "
            f"({_REML_RATIO_UPPER:.0e} x residual variance); residual variance may be near-zero "
            "or a random effect may be nearly collinear with the response.",
            RuntimeWarning,
            stacklevel=2,
        )

    variances: Dict[str, float] = {}
    for name, r_k in zip(vc_cols, ratios):
        variances[name] = float(r_k * sigma_e2)
    variances["residual"] = float(sigma_e2)
    total_var = float(sum(variances.values()))
    iccs = {k: (v / total_var if total_var > 0 else 0.0) for k, v in variances.items()}
    beta_orig = (struct.x_transform_A_inv @ beta_std) if struct.x_transform_A_inv is not None else beta_std
    fixed_dict = {nm: float(val) for nm, val in zip(struct.x_names, beta_orig)}
    reml_loglik_orig = float(-nll_std - struct.x_transform_logdet)

    (
        Phi, Phi_kr, fisher,
        se_d, df_d, t_d, p_d, ci_d,
        se_kr_d, t_kr_d, p_kr_d, ci_kr_d,
        is_singular, boundary_zero_vcs,
        dphi_active, fisher_active_inv,
        Phi_std, Phi_kr_std, dphi_active_std,
    ) = _compute_reml_inference(ratios, sigma_e2, beta_std, struct)
    fitted_marg, fitted_cond, resid_marg, resid_cond, blups = _compute_blups_and_residuals(
        ratios, beta_std, y, struct
    )

    sm_vars: Optional[Dict[str, float]] = None
    sm_converged: Optional[bool] = None
    sm_loglik: Optional[float] = None
    sm_warnings: Optional[List[str]] = None

    if cross_check_statsmodels and m > 0:
        try:
            import statsmodels.formula.api as smf

            work_df, resolved_vcs, raw_vc_cols = _expand_nested_vc_frame(df, vc_cols)
            expanded_terms, raw_fixed_cols = _expand_fixed_terms(fixed_cols)
            cols_needed = list(dict.fromkeys([y_col] + raw_fixed_cols + list(resolved_vcs) + raw_vc_cols))
            sub = work_df[cols_needed].dropna().copy()
            y_num = pd.to_numeric(sub[y_col], errors="coerce")
            finite_mask = np.isfinite(y_num.to_numpy(dtype=np.float64))
            for fc in raw_fixed_cols:
                if not _is_categorical_fixed(sub[fc], fc, categorical_fixed_cols, continuous_fixed_cols):
                    fc_num = pd.to_numeric(sub[fc], errors="coerce")
                    finite_mask &= np.isfinite(fc_num.to_numpy(dtype=np.float64))
            sub = sub.loc[finite_mask].copy()
            sub["_grp"] = "all"
            sub["_y_val"] = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=np.float64)

            def _patsy_base(fc_name: str) -> str:
                if not _is_categorical_fixed(sub[fc_name], fc_name, categorical_fixed_cols, continuous_fixed_cols):
                    return f"Q('{fc_name}')"
                return f"C(Q('{fc_name}'))"

            rhs_terms = []
            for term in expanded_terms:
                if ":" in term:
                    rhs_terms.append(":".join(_patsy_base(pt) for pt in term.split(":")))
                else:
                    rhs_terms.append(_patsy_base(term))
            rhs = " + ".join(rhs_terms) if rhs_terms else "1"
            vc_form = {vc: f"0 + C(Q('{vc}'))" for vc in resolved_vcs}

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
        reml_loglik=reml_loglik_orig,
        converged=converged,
        method="exact_woodbury_REML_analytical_grad",
        group_counts=struct.counts,
        fixed_effect_se=se_d,
        fixed_effect_df=df_d,
        fixed_effect_t=t_d,
        fixed_effect_p=p_d,
        fixed_effect_ci95=ci_d,
        fixed_effect_cov=Phi,
        fixed_effect_se_kr=se_kr_d,
        fixed_effect_t_kr=t_kr_d,
        fixed_effect_p_kr=p_kr_d,
        fixed_effect_ci95_kr=ci_kr_d,
        fixed_effect_cov_kr=Phi_kr,
        reml_fisher_info=fisher,
        _term_col_indices=struct.term_col_indices,
        _type3_contrast_mats=struct.type3_contrast_mats,
        _dphi_active=dphi_active,
        _fisher_active_inv=fisher_active_inv,
        _df_reml=float(struct.n - struct.p),
        _x_transform_A_inv=struct.x_transform_A_inv,
        _beta_std=beta_std if struct.x_transform_A_inv is not None else None,
        _phi_std=Phi_std if struct.x_transform_A_inv is not None else None,
        _phi_kr_std=Phi_kr_std if struct.x_transform_A_inv is not None else None,
        _dphi_active_std=dphi_active_std if struct.x_transform_A_inv is not None else None,
        is_singular=is_singular,
        boundary_zero_vcs=boundary_zero_vcs,
        dropped_fixed_cols=struct.dropped_fixed_cols,
        fixed_col_types=struct.fixed_col_types,
        _obs_index=struct.obs_index,
        fitted_marginal=fitted_marg,
        fitted_conditional=fitted_cond,
        residuals_marginal=resid_marg,
        residuals_conditional=resid_cond,
        blups=blups,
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
    continuous_fixed_cols: Optional[Sequence[str]] = None,
    composite_sums: Optional[Dict[str, Sequence[str]]] = None,
    reference_levels: Optional[Dict[str, Any]] = None,
    drop_rank_deficient: bool = False,
) -> Dict[str, Tuple[float, float]]:
    """Fast O(n + q^3) exact parametric bootstrap 95% CIs for ICCs respecting empirical block structure.

    Samples y_b directly from the random-effects generative model (O(n), zero n x n Cholesky)
    and refits each replicate via Woodbury O(q_b^3) exact analytical-gradient REML.
    """
    if len(vc_cols) == 0:
        out: Dict[str, Tuple[float, float]] = {"residual": (1.0, 1.0)}
        if composite_sums:
            for cname, members in composite_sums.items():
                val = 1.0 if "residual" in members else 0.0
                out[cname] = (val, val)
        return out

    _, struct = _build_block_structure(
        df, y_col, fixed_cols, vc_cols,
        categorical_fixed_cols=categorical_fixed_cols,
        continuous_fixed_cols=continuous_fixed_cols,
        warn_unnested=False,
        reference_levels=reference_levels,
        drop_rank_deficient=drop_rank_deficient,
    )
    beta_hat = np.array([fit_res.fixed_effects[nm] for nm in struct.x_names], dtype=np.float64)
    if struct.x_transform_A is not None:
        if (
            fit_res._beta_std is not None
            and fit_res._x_transform_A_inv is not None
            and struct.x_transform_A_inv is not None
            and fit_res._x_transform_A_inv.shape == struct.x_transform_A_inv.shape
            and np.allclose(fit_res._x_transform_A_inv, struct.x_transform_A_inv, rtol=1e-12, atol=1e-12)
        ):
            mu_hat = struct.X_full @ fit_res._beta_std
        else:
            mu_hat = struct.X_full @ (struct.x_transform_A @ beta_hat)
    else:
        mu_hat = struct.X_full @ beta_hat

    sig_e2 = float(fit_res.variances["residual"])
    sd_e = math.sqrt(max(sig_e2, 0.0))
    vc_sds = [math.sqrt(max(float(fit_res.variances[vc]), 0.0)) for vc in vc_cols]
    vc_nlevels = [struct.counts[vc] for vc in vc_cols]

    rng = np.random.default_rng(seed)
    r_init = np.array(
        [max(fit_res.variances[vc] / max(sig_e2, 1e-12), 1e-4) for vc in vc_cols],
        dtype=np.float64,
    )
    r_fallback = np.full(len(vc_cols), 0.2, dtype=np.float64)
    bounds = [(0.0, _REML_RATIO_UPPER)] * len(vc_cols)

    boot_iccs: Dict[str, List[float]] = {k: [] for k in fit_res.vc_names}
    if composite_sums:
        for cname, members in composite_sums.items():
            for m_name in members:
                if m_name not in fit_res.vc_names:
                    raise ValueError(f"Unknown VC '{m_name}' in composite_sums['{cname}']; valid: {fit_res.vc_names}")
            boot_iccs[cname] = []

    n_failed = 0
    for _ in range(n_boot):
        y_b = mu_hat + sd_e * rng.standard_normal(struct.n)
        for sd_k, n_lev, codes_k in zip(vc_sds, vc_nlevels, struct.codes_full):
            if sd_k > 0.0:
                y_b += (sd_k * rng.standard_normal(n_lev))[codes_k]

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
                boot_iccs[cname].append(float(sum(rep_icc[m_name] for m_name in members)))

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


# Precomputed Gauss-Hermite nodes & normalized weights for standard Normal expectation
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(32)
_GH_Z = math.sqrt(2.0) * _GH_X
_GH_WN = _GH_W / math.sqrt(math.pi)


def dunnett_critical_value(
    n_doses: int,
    df: float,
    rho: float = 0.5,
    alpha: float = 0.05,
) -> float:
    """Exact two-sided equicorrelated Dunnett critical value controlling FWER at ``alpha``.

    Computes ``c`` such that ``P(max_{1<=d<=D} |T_d| <= c) = 1 - alpha``, where ``(T_1..T_D)``
    follows a D-dimensional multivariate Student-t distribution with ``df`` degrees of freedom
    and common pairwise correlation ``rho in [0, 1)`` (e.g., ``rho = W_trt / (W_veh + W_trt)``
    for D concentrations compared against a shared vehicle control).

    Matches ``scipy.stats.dunnett`` to <1e-5 across balanced and asymmetric group sizes.
    """
    if n_doses < 1:
        raise ValueError(f"n_doses must be >= 1, got {n_doses}")
    if df <= 0:
        return float("nan")
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho must lie in [0, 1), got {rho}")
    if n_doses == 1:
        return float(stats.t.ppf(1.0 - alpha / 2.0, df))

    target = 1.0 - alpha
    sr = math.sqrt(rho)
    s1mr = math.sqrt(1.0 - rho)

    # Log-chi2 quadrature over u = chi2_df / df (exact even at df = 1)
    if df > 5000.0:
        s_nodes = np.array([1.0], dtype=np.float64)
        s_weights = np.array([1.0], dtype=np.float64)
    else:
        n_s = 120
        z_min, z_max = -18.0, 8.0
        h = (z_max - z_min) / n_s
        z_grid = z_min + (np.arange(n_s) + 0.5) * h
        u_grid = np.exp(z_grid)
        half_df = 0.5 * df
        log_norm = half_df * math.log(half_df) - math.lgamma(half_df)
        lp = log_norm + half_df * z_grid - half_df * u_grid
        valid = lp > -700.0
        w_raw = np.exp(lp[valid]) * h
        s_weights = w_raw / np.sum(w_raw)
        s_nodes = np.sqrt(u_grid[valid])

    def _prob_within(c: float) -> float:
        # Broadcast (n_s, 32)
        cs = c * s_nodes[:, None]
        z0 = sr * _GH_Z[None, :]
        hi = stats.norm.cdf((cs - z0) / s1mr)
        lo = stats.norm.cdf((-cs - z0) / s1mr)
        inner = np.maximum(hi - lo, 0.0) ** n_doses
        return float(s_weights @ (inner @ _GH_WN))

    lo_c = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    hi_c = float(stats.t.ppf(1.0 - alpha / (2.0 * n_doses), df)) * 1.05
    while _prob_within(hi_c) < target and hi_c < 1e7:
        hi_c *= 1.5
    for _ in range(55):
        mid = 0.5 * (lo_c + hi_c)
        if _prob_within(mid) < target:
            lo_c = mid
        else:
            hi_c = mid
    return 0.5 * (lo_c + hi_c)


def dunnett_disjunctive_power(
    ncps: Sequence[float],
    df: float,
    rho: float = 0.5,
    alpha: float = 0.05,
    crit_override: Optional[float] = None,
) -> float:
    """Exact two-sided equicorrelated Dunnett disjunctive power ``P(max_{1<=d<=D} |T_d| > c)``.

    Evaluates the multivariate Student-t probability over a length-D vector of noncentrality
    parameters ``ncps = (delta_1 / SE, ..., delta_D / SE)`` via Gauss-Hermite x log-chi2 quadrature.
    """
    ncp_arr = np.asarray(ncps, dtype=np.float64)
    n_doses = int(ncp_arr.size)
    if n_doses < 1 or df <= 0:
        return float("nan")
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho must lie in [0, 1), got {rho}")
    c = float(crit_override) if crit_override is not None else dunnett_critical_value(n_doses, df, rho=rho, alpha=alpha)
    if not np.isfinite(c):
        return float("nan")

    sr = math.sqrt(rho)
    s1mr = math.sqrt(1.0 - rho)
    if df > 5000.0:
        s_nodes = np.array([1.0], dtype=np.float64)
        s_weights = np.array([1.0], dtype=np.float64)
    else:
        n_s = 120
        z_min, z_max = -18.0, 8.0
        h = (z_max - z_min) / n_s
        z_grid = z_min + (np.arange(n_s) + 0.5) * h
        u_grid = np.exp(z_grid)
        half_df = 0.5 * df
        log_norm = half_df * math.log(half_df) - math.lgamma(half_df)
        lp = log_norm + half_df * z_grid - half_df * u_grid
        valid = lp > -700.0
        w_raw = np.exp(lp[valid]) * h
        s_weights = w_raw / np.sum(w_raw)
        s_nodes = np.sqrt(u_grid[valid])

    # Broadcast (n_s, 32, D) -> product across D
    cs = c * s_nodes[:, None, None]
    z0 = sr * _GH_Z[None, :, None]
    mu = ncp_arr[None, None, :]
    hi = stats.norm.cdf((cs - z0 - mu) / s1mr)
    lo = stats.norm.cdf((-cs - z0 - mu) / s1mr)
    prod_within = np.prod(np.maximum(hi - lo, 0.0), axis=2)  # (n_s, 32)
    prob_within = float(s_weights @ (prod_within @ _GH_WN))
    return float(np.clip(1.0 - prob_within, 0.0, 1.0))


def _nanmean_last(arr: np.ndarray) -> np.ndarray:
    """Fast NaN-safe mean along the last axis without emitting empty-slice RuntimeWarnings."""
    valid = np.isfinite(arr)
    cnt = np.sum(valid, axis=-1)
    s = np.sum(np.where(valid, arr, 0.0), axis=-1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def _rowwise_arm_se2_df(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Row-wise NaN-safe single-arm mean variance estimate (s^2 / n) and df (n - 1)."""
    n_obs = np.sum(np.isfinite(arr), axis=1).astype(np.float64)
    mu = _nanmean_last(arr)
    d = np.where(np.isfinite(arr), arr - mu[:, None], 0.0)
    var = np.where(n_obs > 1, np.sum(d * d, axis=1) / np.maximum(n_obs - 1.0, 1.0), np.nan)
    ok = (n_obs >= 2) & np.isfinite(var)
    se2 = np.where(ok, var / np.maximum(n_obs, 1.0), np.nan)
    df = np.where(ok, n_obs - 1.0, np.nan)
    return se2, df


def _rowwise_welch_stats(t_arr: np.ndarray, v_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized NaN-safe row-wise two-sample Welch t-test returning (pvals, t_stat, df, mu, se2)."""
    nt = np.sum(np.isfinite(t_arr), axis=1).astype(np.float64)
    nv = np.sum(np.isfinite(v_arr), axis=1).astype(np.float64)
    mt = _nanmean_last(t_arr)
    mv = _nanmean_last(v_arr)
    mu = mt - mv
    dt = np.where(np.isfinite(t_arr), t_arr - mt[:, None], 0.0)
    dv = np.where(np.isfinite(v_arr), v_arr - mv[:, None], 0.0)
    vt = np.where(nt > 1, np.sum(dt * dt, axis=1) / np.maximum(nt - 1.0, 1.0), np.nan)
    vv = np.where(nv > 1, np.sum(dv * dv, axis=1) / np.maximum(nv - 1.0, 1.0), np.nan)
    s1 = vt / np.maximum(nt, 1.0)
    s2 = vv / np.maximum(nv, 1.0)
    se2 = s1 + s2
    ok = (nt >= 2) & (nv >= 2) & np.isfinite(se2) & (se2 > 0)
    df = np.where(
        ok,
        (se2 * se2) / np.maximum((s1 * s1) / np.maximum(nt - 1.0, 1.0) + (s2 * s2) / np.maximum(nv - 1.0, 1.0), 1e-30),
        np.nan,
    )
    t_stat = np.where(ok, mu / np.sqrt(np.maximum(se2, 1e-30)), np.nan)
    pvals = np.where(ok, 2.0 * stats.t.sf(np.abs(t_stat), df=np.where(ok, df, 1.0)), np.nan)
    return pvals, t_stat, df, np.where(ok, mu, np.nan), np.where(ok, se2, np.nan)


def _rowwise_welch_pvals(t_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
    """Fast vectorized NaN-safe row-wise two-sample Welch t-test p-values."""
    return _rowwise_welch_stats(t_arr, v_arr)[0]


def _rowwise_1samp_stats(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise NaN-safe one-sample t-test returning (pvals, t_stat, df, mean, se2)."""
    n_obs = np.sum(np.isfinite(arr), axis=1).astype(np.float64)
    mu = _nanmean_last(arr)
    d = np.where(np.isfinite(arr), arr - mu[:, None], 0.0)
    var = np.where(n_obs > 1, np.sum(d * d, axis=1) / np.maximum(n_obs - 1.0, 1.0), np.nan)
    se2 = var / np.maximum(n_obs, 1.0)
    ok = (n_obs >= 2) & np.isfinite(var)
    t_stat = np.where(ok, mu / np.sqrt(np.maximum(se2, 1e-30)), np.nan)
    df = np.where(ok, n_obs - 1.0, np.nan)
    pvals = np.where(ok, 2.0 * stats.t.sf(np.abs(t_stat), df=np.where(ok, df, 1.0)), np.nan)
    return pvals, t_stat, df, mu, se2


def _rowwise_1samp_pvals(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Row-wise NaN-safe one-sample t-test returning (pvals, t_stat)."""
    pvals, t_stat, _, _, _ = _rowwise_1samp_stats(arr)
    return pvals, t_stat


def _normalize_effect_schedule(effect_sd: float | Sequence[float], n_doses: int) -> Tuple[List[float], int]:
    """Expand scalar or vector effect_sd into a length-n_doses list and primary (max-effect) arm index."""
    if isinstance(effect_sd, (int, float, np.integer, np.floating)):
        eff0 = float(effect_sd)
        return [eff0] + [0.0] * (n_doses - 1), 0
    seq = [float(v) for v in effect_sd]
    if len(seq) != n_doses:
        raise ValueError(f"effect_sd sequence length ({len(seq)}) must equal n_doses ({n_doses})")
    primary_idx = int(np.argmax(np.abs(seq)))
    return seq, primary_idx


def _normalize_var_scale_schedule(
    trt_resid_var_scale: float | Sequence[float], n_doses: int
) -> List[float]:
    """Expand scalar or length-n_doses residual variance scale schedule into validated positive floats."""
    if isinstance(trt_resid_var_scale, (int, float, np.integer, np.floating)):
        val = float(trt_resid_var_scale)
        if val <= 0.0 or not np.isfinite(val):
            raise ValueError(f"trt_resid_var_scale must be finite and > 0, got {trt_resid_var_scale}")
        return [val] * n_doses
    seq = [float(v) for v in trt_resid_var_scale]
    if len(seq) != n_doses:
        raise ValueError(f"trt_resid_var_scale sequence length ({len(seq)}) must equal n_doses ({n_doses})")
    if any((v <= 0.0 or not np.isfinite(v)) for v in seq):
        raise ValueError(f"All entries of trt_resid_var_scale must be finite and > 0, got {seq}")
    return seq


def _pooled_dunnett_df(df_bar: np.ndarray | float, n_surv: np.ndarray | float, rho: float, paired: bool = True) -> np.ndarray | float:
    """Exact Satterthwaite degrees of freedom for the pooled-SE Dunnett denominator across ``D`` arms.

    - Paired designs (``within_plate``, ``between_plate``):
      ``df_pool = df_bar * D / (1 + (D - 1) * rho^2)`` (exact under equicorrelated ``chi^2`` arm variances).
    - Unpaired designs (``unpaired_top``, ``unpaired_site``):
      Each arm's variance ``s_veh^2/K + s_trt_d^2/K`` shares ``s_veh^2`` across all ``D`` arms while
      ``s_trt_d^2`` are independent, yielding exact Satterthwaite df
      ``df_pool = df_bar * D * (rho^2 + (1 - rho)^2) / (D * rho^2 + (1 - rho)^2)``.
    """
    if paired:
        denom = np.maximum(1.0 + (n_surv - 1.0) * rho * rho, 1.0)
        return df_bar * n_surv / denom
    one_m_r = 1.0 - rho
    num = n_surv * (rho * rho + one_m_r * one_m_r)
    denom = np.maximum(n_surv * rho * rho + one_m_r * one_m_r, 1e-12)
    return df_bar * num / denom


def _pooled_dunnett_reject_matrix(
    mu_mat: np.ndarray,
    se2_mat: np.ndarray,
    df_mat: np.ndarray,
    n_doses: int,
    rho: float,
    alpha: float,
    paired: bool = True,
    se2_veh: Optional[np.ndarray] = None,
    df_veh: Optional[np.ndarray] = None,
    se2_trt_mat: Optional[np.ndarray] = None,
    df_trt_mat: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Homoscedastic pooled-SE Dunnett rejection matrix (n_sims, D) with exact FWER == alpha.

    Pools per-arm variance estimates across the ``D`` doses (matching textbook Dunnett's test
    and SAS/R ``glht(..., linfct=mcp(dose='Dunnett'))``). For unpaired designs where individual
    vehicle/treatment arm variance components are supplied, computes the exact pooled Welch-
    Satterthwaite df combining ``(se2_veh, df_veh)`` with pooled ``(mean(se2_trt), sum(df_trt))``
    to eliminate the Jensen's-inequality downward bias of averaging per-arm random Welch dfs.
    """
    n_sims = mu_mat.shape[0]
    rej_mat = np.zeros_like(mu_mat, dtype=bool)
    if (
        not paired
        and se2_veh is not None
        and df_veh is not None
        and se2_trt_mat is not None
        and df_trt_mat is not None
    ):
        ok_arm = np.isfinite(se2_trt_mat) & np.isfinite(df_trt_mat) & (df_trt_mat >= 1.0)
        se2_t_bar = _nanmean_last(np.where(ok_arm, se2_trt_mat, np.nan))
        df_t_sum = np.sum(np.where(ok_arm, df_trt_mat, 0.0), axis=1)
        ok_v = np.isfinite(se2_veh) & np.isfinite(df_veh) & (df_veh >= 1.0)
        ok_comb = ok_v & np.isfinite(se2_t_bar) & (df_t_sum >= 1.0)
        se2_pool = np.where(ok_comb, se2_veh + se2_t_bar, np.nan)
        df_pool = np.where(
            ok_comb & (se2_pool > 0.0),
            (se2_pool * se2_pool)
            / np.maximum(
                (se2_veh * se2_veh) / np.maximum(df_veh, 1.0)
                + (se2_t_bar * se2_t_bar) / np.maximum(df_t_sum, 1.0),
                1e-30,
            ),
            np.nan,
        )
    else:
        se2_pool = _nanmean_last(se2_mat)
        n_surv = np.sum(np.isfinite(se2_mat) & np.isfinite(df_mat) & (df_mat >= 1.0), axis=1).astype(np.float64)
        df_bar = _nanmean_last(np.where(df_mat >= 1.0, df_mat, np.nan))
        df_pool = np.where(
            (n_surv >= 1.0) & np.isfinite(df_bar),
            _pooled_dunnett_df(df_bar, n_surv, rho, paired=paired),
            np.nan,
        )
    valid_row = np.isfinite(se2_pool) & (se2_pool > 0.0) & np.isfinite(df_pool) & (df_pool >= 1.0) & np.any(np.isfinite(mu_mat), axis=1)
    if not np.any(valid_row):
        return rej_mat, valid_row

    df_round = np.round(df_pool[valid_row] * 2.0) / 2.0
    uniq_d = np.unique(df_round)
    cmap = {float(dv): dunnett_critical_value(n_doses, float(dv), rho=rho, alpha=alpha) for dv in uniq_d}
    c_row = np.full(n_sims, np.nan, dtype=np.float64)
    c_row[valid_row] = np.array([cmap[float(dv)] for dv in df_round], dtype=np.float64)

    t_pool = np.where(
        valid_row[:, None] & np.isfinite(mu_mat),
        np.abs(mu_mat) / np.sqrt(np.maximum(se2_pool[:, None], 1e-30)),
        np.nan,
    )
    rej_mat = np.where(np.isfinite(t_pool) & np.isfinite(c_row[:, None]), t_pool > c_row[:, None], False)
    return rej_mat, valid_row


def simulate_nested_power_cell(
    n_top: int,
    n_mid_per_top: int,
    n_wells_per_cond_per_mid: int,
    var_top: float,
    var_mid: float,
    var_resid: float,
    effect_sd: float | Sequence[float],
    design: str = "between_plate",
    var_top_x_trt: float = 0.0,
    n_sims: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261218,
    n_wells_veh_per_mid: Optional[int] = None,
    well_dropout_rate: float = 0.0,
    n_doses: int = 1,
    dose_interaction_corr: float = 0.0,
    trt_resid_var_scale: float | Sequence[float] = 1.0,
) -> Dict[str, Any]:
    """Monte Carlo power & Type-I error simulation for a 3-level nested MEA experiment.

    Supports realistic MEA assay layouts:
      - Asymmetric vehicle vs. drug-concentration well allocation (``n_wells_veh_per_mid`` vs
        ``n_wells_per_cond_per_mid``, e.g., 8 DMSO wells vs 3 wells per test concentration).
      - Well-level QC attrition (``well_dropout_rate in [0, 0.8)``, e.g., 0.10 for 10% inactive wells)
        with NaN-aware REML pooling (no silent cliff when dropout > 0).
      - True ``D``-arm multi-concentration Dunnett multiplicity (``n_doses >= 2``): simulates all
        ``D`` dose arms sharing the same vehicle wells (accepting either scalar ``effect_sd`` for a
        single active dose or a length-``D`` concentration-response vector, plus optional correlated
        donor/batch x drug sensitivity across doses via ``dose_interaction_corr in [0, 1]``).
        Uses homoscedastic pooled-SE Dunnett (strictly calibrated to global FWER == ``alpha``) for
        ``reject_top_level`` and ``reject_any_dose_top_level`` (the primary calibrated multi-dose
        metrics), alongside ``reject_reml_lmm`` / ``reject_any_dose_reml_lmm`` (closed-form
        variance-pooling REML, which can be mildly conservative at boundary ``var_top_x_trt == 0``
        or mildly anti-conservative at very small ``K`` under pre-test variance pooling) and
        ``reject_unpooled_bonf_any_dose`` as a heteroscedasticity-robust check.

    Designs (with exact physical plate accounting for ``D`` dose arms):
      - 'within_plate': K top units x P plates/top; all D doses & vehicle share each plate
        (``total_plates = K * P``, ``wells_per_plate = W_veh + D * W_trt``).
      - 'between_plate': K top units x P vehicle plates + D * P drug plates per top
        (shared top-level donor/date ``u_top``; ``total_plates = (D + 1) * K * P``).
      - 'unpaired_top': K vehicle top units + D * K drug top units x P plates/top
        (completely unpaired across donors/dates; ``total_plates = (D + 1) * K * P``).
    """
    if not (0.0 <= well_dropout_rate < 0.8):
        raise ValueError(f"well_dropout_rate must be in [0, 0.8), got {well_dropout_rate}")
    if n_doses < 1:
        raise ValueError(f"n_doses must be >= 1, got {n_doses}")
    if not (0.0 <= dose_interaction_corr <= 1.0):
        raise ValueError(f"dose_interaction_corr must be in [0, 1], got {dose_interaction_corr}")

    eff_list, primary_arm = _normalize_effect_schedule(effect_sd, n_doses)
    var_scale_list = _normalize_var_scale_schedule(trt_resid_var_scale, n_doses)
    var_scale_is_scalar = isinstance(trt_resid_var_scale, (int, float, np.integer, np.floating))

    rng = np.random.default_rng(seed)
    sd_top = math.sqrt(max(var_top, 0.0))
    sd_mid = math.sqrt(max(var_mid, 0.0))
    sd_res = math.sqrt(max(var_resid, 1e-12))
    sd_res_trt_list = [sd_res * math.sqrt(sc) for sc in var_scale_list]
    var_resid_trt = var_resid * float(np.mean(var_scale_list))
    sd_int = math.sqrt(max(var_top_x_trt, 0.0))
    r_ic = float(dose_interaction_corr) if n_doses > 1 else 0.0
    sd_int_sh = sd_int * math.sqrt(r_ic)
    sd_int_sp = sd_int * math.sqrt(1.0 - r_ic)
    total_sd = math.sqrt(max(var_top + var_mid + var_resid, 1e-12))
    deltas = [e * total_sd for e in eff_list]

    K = int(n_top)
    P = int(n_mid_per_top)
    W_trt = int(n_wells_per_cond_per_mid)
    W_veh = int(n_wells_veh_per_mid) if n_wells_veh_per_mid is not None else W_trt
    if W_trt < 1 or W_veh < 1:
        raise ValueError(f"Well counts must be >= 1, got W_trt={W_trt}, W_veh={W_veh}")

    has_dropout = well_dropout_rate > 0.0
    is_asymmetric = (W_veh != W_trt) or has_dropout

    def _apply_dropout(arr: np.ndarray) -> np.ndarray:
        if not has_dropout:
            return arr
        drop_mask = rng.random(size=arr.shape) < well_dropout_rate
        return np.where(drop_mask, np.nan, arr)

    # Dunnett equicorrelation rho for n_doses >= 2 sharing vehicle arm (+ shared donor x drug corr)
    if n_doses > 1:
        w_v_eff = max(W_veh * (1.0 - well_dropout_rate), 1.0)
        w_t_eff = max(W_trt * (1.0 - well_dropout_rate), 1.0)
        if design == "within_plate":
            v_sh = r_ic * var_top_x_trt + var_resid / (P * w_v_eff)
            v_tot = var_top_x_trt + var_resid_trt / (P * w_t_eff) + var_resid / (P * w_v_eff)
        elif design == "between_plate":
            v_sh = r_ic * var_top_x_trt + var_mid / P + var_resid / (P * w_v_eff)
            v_tot = var_top_x_trt + 2.0 * var_mid / P + var_resid_trt / (P * w_t_eff) + var_resid / (P * w_v_eff)
        else:
            v_sh = var_top + var_mid / P + var_resid / (P * w_v_eff)
            v_tot = 2.0 * var_top + var_top_x_trt + 2.0 * var_mid / P + var_resid_trt / (P * w_t_eff) + var_resid / (P * w_v_eff)
        rho_dunnett = float(np.clip(v_sh / max(v_tot, 1e-12), 0.0, 0.99))
    else:
        rho_dunnett = 0.5

    # Generate shared vehicle structure once, then evaluate each dose arm d = 0..n_doses-1
    if design == "within_plate":
        total_plates = K * P
        wells_per_plate = W_veh + n_doses * W_trt
        u_top = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_int_shared = rng.normal(0.0, sd_int_sh, size=(n_sims, K, 1, 1)) if sd_int_sh > 0 else 0.0
        y_veh = _apply_dropout(u_top + u_mid + rng.normal(0.0, sd_res, size=(n_sims, K, P, W_veh)))
        v_flat = y_veh.reshape(n_sims, -1)
        m_veh = _nanmean_last(y_veh)
        df_top_nom = float(K - 1) if K >= 2 else float("nan")
    elif design == "between_plate":
        total_plates = (n_doses + 1) * K * P
        wells_per_plate = max(W_veh, W_trt)
        u_top = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid_veh = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        u_int_shared = rng.normal(0.0, sd_int_sh, size=(n_sims, K, 1, 1)) if sd_int_sh > 0 else 0.0
        y_veh = _apply_dropout(u_top + u_mid_veh + rng.normal(0.0, sd_res, size=(n_sims, K, P, W_veh)))
        v_flat = y_veh.reshape(n_sims, -1)
        m_veh = _nanmean_last(y_veh)
        km_veh = _nanmean_last(m_veh)
        df_top_nom = float(K - 1) if K >= 2 else float("nan")
    elif design == "unpaired_top":
        total_plates = (n_doses + 1) * K * P
        wells_per_plate = max(W_veh, W_trt)
        u_top_veh = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
        u_mid_veh = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
        y_veh = _apply_dropout(u_top_veh + u_mid_veh + rng.normal(0.0, sd_res, size=(n_sims, K, P, W_veh)))
        v_flat = y_veh.reshape(n_sims, -1)
        m_veh = _nanmean_last(y_veh)
        pm_veh = m_veh.reshape(n_sims, K * P)
        km_veh = _nanmean_last(m_veh)
        v0_a = var_top + var_mid / P + var_resid / (P * max(W_veh * (1.0 - well_dropout_rate), 1.0))
        v1_a = var_top + var_top_x_trt + var_mid / P + var_resid_trt / (P * max(W_trt * (1.0 - well_dropout_rate), 1.0))
        df_top_nom = (
            ((v0_a + v1_a) ** 2) / ((v0_a ** 2 + v1_a ** 2) / max(K - 1, 1))
            if K >= 2 else float("nan")
        )
    else:
        raise ValueError(f"Unknown design: {design!r}. Choose 'within_plate', 'between_plate', or 'unpaired_top'.")

    t_top_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    df_top_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    p_top_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    mu_top_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    se2_top_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    se2_veh_top: Optional[np.ndarray] = None
    df_veh_top: Optional[np.ndarray] = None
    se2_trt_top_mat: Optional[np.ndarray] = None
    df_trt_top_mat: Optional[np.ndarray] = None
    if design == "unpaired_top":
        se2_veh_top, df_veh_top = _rowwise_arm_se2_df(km_veh)
        se2_trt_top_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
        df_trt_top_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    mu_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    se2_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    t_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    df_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    p_reml_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    p_naive_prim = np.full(n_sims, np.nan, dtype=np.float64)
    p_plate_prim = np.full(n_sims, np.nan, dtype=np.float64)

    for d_idx, delta in enumerate(deltas):
        sd_res_trt_d = sd_res_trt_list[d_idx]
        if design == "within_plate":
            u_int = u_int_shared + (rng.normal(0.0, sd_int_sp, size=(n_sims, K, 1, 1)) if sd_int_sp > 0 else 0.0)
            y_trt = _apply_dropout(u_top + u_mid + delta + u_int + rng.normal(0.0, sd_res_trt_d, size=(n_sims, K, P, W_trt)))
            if d_idx == primary_arm:
                t_flat = y_trt.reshape(n_sims, -1)
                p_naive_prim = _rowwise_welch_pvals(t_flat, v_flat) if has_dropout else stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)[1]

            diff_kp = _nanmean_last(y_trt) - m_veh  # (n_sims, K, P)
            diff_plate = diff_kp.reshape(n_sims, K * P)
            p_plate, t_plate_1, df_plate_1, mu_pl, se2_pl = _rowwise_1samp_stats(diff_plate)
            diff_k = _nanmean_last(diff_kp)
            p_top, t_top_1, df_top_1, mu_k, se2_k = _rowwise_1samp_stats(diff_k)
            if d_idx == primary_arm:
                p_plate_prim = p_plate

            if K >= 2 and P >= 2:
                fin_kp = np.isfinite(diff_kp)
                n_p_k = np.sum(fin_kp, axis=2).astype(np.float64)  # (n_sims, K)
                n_kp = np.sum(n_p_k, axis=1)
                k_surv = np.sum(n_p_k > 0, axis=1).astype(np.float64)
                df_t_r = k_surv - 1.0
                df_m_r = n_kp - k_surv
                grand_w = np.sum(np.where(fin_kp, diff_kp, 0.0), axis=(1, 2)) / np.maximum(n_kp, 1.0)
                ss_top = np.sum(n_p_k * np.where(n_p_k > 0, (diff_k - grand_w[:, None]) ** 2, 0.0), axis=1)
                ss_mid = np.sum(np.where(fin_kp, (diff_kp - diff_k[:, :, None]) ** 2, 0.0), axis=(1, 2))
                ok_reml = (df_t_r >= 1.0) & (df_m_r >= 1.0)
                ms_top = np.where(ok_reml, ss_top / np.maximum(df_t_r, 1.0), np.nan)
                ms_mid = np.where(ok_reml, ss_mid / np.maximum(df_m_r, 1.0), np.nan)
                use_top = ms_top >= ms_mid
                ms_pool = np.where(ok_reml, (ss_top + ss_mid) / np.maximum(df_t_r + df_m_r, 1.0), np.nan)
                se2_r = np.where(use_top, ms_top / np.maximum(n_kp, 1.0), ms_pool / np.maximum(n_kp, 1.0))
                df_r = np.where(use_top, df_t_r, df_t_r + df_m_r)
                t_r = grand_w / np.sqrt(np.maximum(se2_r, 1e-30))
                p_r = np.where(ok_reml, _two_sided_t_pvals(t_r, np.where(ok_reml, df_r, 1.0)), np.nan)
                # Row-wise fallback to top-level when df_mid_r == 0 due to heavy dropout
                mu_lmm = np.where(ok_reml, grand_w, mu_k)
                se2_lmm = np.where(ok_reml, se2_r, se2_k)
                df_lmm = np.where(ok_reml, df_r, df_top_1)
                t_lmm = np.where(ok_reml, t_r, t_top_1)
                p_reml = np.where(ok_reml, p_r, p_top)
            elif K >= 2:
                mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_k, se2_k, p_top, t_top_1, df_top_1
            elif K * P >= 2:
                mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_pl, se2_pl, p_plate, t_plate_1, df_plate_1
            else:
                mu_lmm = se2_lmm = p_reml = t_lmm = df_lmm = np.full(n_sims, np.nan)

        elif design == "between_plate":
            u_mid_trt = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
            u_int = u_int_shared + (rng.normal(0.0, sd_int_sp, size=(n_sims, K, 1, 1)) if sd_int_sp > 0 else 0.0)
            y_trt = _apply_dropout(u_top + u_mid_trt + delta + u_int + rng.normal(0.0, sd_res_trt_d, size=(n_sims, K, P, W_trt)))
            if d_idx == primary_arm:
                t_flat = y_trt.reshape(n_sims, -1)
                p_naive_prim = _rowwise_welch_pvals(t_flat, v_flat) if has_dropout else stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)[1]

            m_trt = _nanmean_last(y_trt)
            km_trt = _nanmean_last(m_trt)
            diff_k = km_trt - km_veh
            grand = _nanmean_last(diff_k)
            p_top, t_top_1, df_top_1, mu_k, se2_k = _rowwise_1samp_stats(diff_k)

            if P >= 2:
                fin_v = np.isfinite(m_veh)
                fin_t = np.isfinite(m_trt)
                nv_k = np.sum(fin_v, axis=2).astype(np.float64)
                nt_k = np.sum(fin_t, axis=2).astype(np.float64)
                ss_plate_within = (
                    np.sum(np.where(fin_v, (m_veh - km_veh[:, :, None]) ** 2, 0.0), axis=(1, 2))
                    + np.sum(np.where(fin_t, (m_trt - km_trt[:, :, None]) ** 2, 0.0), axis=(1, 2))
                )
                df_w = np.sum(np.maximum(nv_k - 1.0, 0.0) + np.maximum(nt_k - 1.0, 0.0), axis=1)
                s2_w = np.where(df_w >= 1.0, ss_plate_within / np.maximum(df_w, 1.0), np.nan)
                if K >= 2:
                    fin_dk = np.isfinite(diff_k)
                    k_surv = np.sum(fin_dk, axis=1).astype(np.float64)
                    df_d = k_surv - 1.0
                    ss_d = np.sum(np.where(fin_dk, (diff_k - grand[:, None]) ** 2, 0.0), axis=1)
                    s2_d = np.where(df_d >= 1.0, ss_d / np.maximum(df_d, 1.0), np.nan)
                    # Effective plate factor per surviving donor: mean(1/nv_k + 1/nt_k)
                    inv_p_sum = np.where(fin_dk, 1.0 / np.maximum(nv_k, 1.0) + 1.0 / np.maximum(nt_k, 1.0), 0.0)
                    p_factor = np.sum(inv_p_sum, axis=1) / np.maximum(k_surv, 1.0)  # == 2/P when balanced
                    ok_reml = (df_d >= 1.0) & (df_w >= 1.0)
                    df_pool = df_d + df_w
                    tau2_pool = np.where(ok_reml, (ss_d / np.maximum(p_factor, 1e-12) + ss_plate_within) / np.maximum(df_pool, 1.0), np.nan)
                    se2_pl = np.where(ok_reml, tau2_pool * p_factor / np.maximum(k_surv, 1.0), np.nan)
                    t_pl = grand / np.sqrt(np.maximum(se2_pl, 1e-30))
                    p_pl = np.where(ok_reml, _two_sided_t_pvals(t_pl, np.where(ok_reml, df_pool, 1.0)), np.nan)

                    use_top = s2_d >= p_factor * s2_w
                    se2_r = np.where(use_top, s2_d / np.maximum(k_surv, 1.0), se2_pl)
                    df_r = np.where(use_top, df_d, df_pool)
                    t_r = grand / np.sqrt(np.maximum(se2_r, 1e-30))
                    p_r = np.where(ok_reml, _two_sided_t_pvals(t_r, np.where(ok_reml, df_r, 1.0)), np.nan)

                    p_plate = np.where(ok_reml, p_pl, p_top)
                    mu_lmm = np.where(ok_reml, grand, mu_k)
                    se2_lmm = np.where(ok_reml, se2_r, se2_k)
                    df_lmm = np.where(ok_reml, df_r, df_top_1)
                    t_lmm = np.where(ok_reml, t_r, t_top_1)
                    p_reml = np.where(ok_reml, p_r, p_top)
                else:
                    ok_w = (df_w >= 1.0) & np.isfinite(grand)
                    inv_p1 = 1.0 / np.maximum(nv_k[:, 0], 1.0) + 1.0 / np.maximum(nt_k[:, 0], 1.0)
                    se2_r = np.where(ok_w, s2_w * inv_p1, np.nan)
                    t_r = grand / np.sqrt(np.maximum(se2_r, 1e-30))
                    p_r = np.where(ok_w, _two_sided_t_pvals(t_r, np.where(ok_w, df_w, 1.0)), np.nan)
                    p_plate = p_r
                    mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = grand, se2_r, p_r, t_r, df_w
            else:
                p_plate = p_top
                mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_k, se2_k, p_top, t_top_1, df_top_1
            if d_idx == primary_arm:
                p_plate_prim = p_plate

        else:  # unpaired_top
            u_top_trt = rng.normal(0.0, sd_top, size=(n_sims, K, 1, 1))
            u_mid_trt = rng.normal(0.0, sd_mid, size=(n_sims, K, P, 1))
            u_int = rng.normal(0.0, sd_int, size=(n_sims, K, 1, 1))
            y_trt = _apply_dropout(u_top_trt + u_mid_trt + delta + u_int + rng.normal(0.0, sd_res_trt_d, size=(n_sims, K, P, W_trt)))
            if d_idx == primary_arm:
                t_flat = y_trt.reshape(n_sims, -1)
                p_naive_prim = _rowwise_welch_pvals(t_flat, v_flat) if has_dropout else stats.ttest_ind(t_flat, v_flat, axis=1, equal_var=False)[1]

            m_trt = _nanmean_last(y_trt)
            pm_trt = m_trt.reshape(n_sims, K * P)
            p_plate, t_plate_1, df_plate_1, mu_pl, se2_pl = _rowwise_welch_stats(pm_trt, pm_veh)
            if d_idx == primary_arm:
                p_plate_prim = p_plate

            km_trt = _nanmean_last(m_trt)
            p_top, t_top_1, df_top_1, mu_k, se2_k = _rowwise_welch_stats(km_trt, km_veh)
            se2_trt_top_mat[:, d_idx], df_trt_top_mat[:, d_idx] = _rowwise_arm_se2_df(km_trt)

            if K >= 2 and P >= 2:
                fin_v, fin_t = np.isfinite(m_veh), np.isfinite(m_trt)
                nv_k = np.sum(fin_v, axis=2).astype(np.float64)
                nt_k = np.sum(fin_t, axis=2).astype(np.float64)
                nv_tot = np.sum(nv_k, axis=1)
                nt_tot = np.sum(nt_k, axis=1)
                kv = np.sum(nv_k > 0, axis=1).astype(np.float64)
                kt = np.sum(nt_k > 0, axis=1).astype(np.float64)
                mv_g = np.sum(np.where(fin_v, m_veh, 0.0), axis=(1, 2)) / np.maximum(nv_tot, 1.0)
                mt_g = np.sum(np.where(fin_t, m_trt, 0.0), axis=(1, 2)) / np.maximum(nt_tot, 1.0)
                grand_diff = mt_g - mv_g
                ss_top = (
                    np.sum(nv_k * np.where(nv_k > 0, (km_veh - mv_g[:, None]) ** 2, 0.0), axis=1)
                    + np.sum(nt_k * np.where(nt_k > 0, (km_trt - mt_g[:, None]) ** 2, 0.0), axis=1)
                )
                df_t_r = (kv - 1.0) + (kt - 1.0)
                ss_mid = (
                    np.sum(np.where(fin_v, (m_veh - km_veh[:, :, None]) ** 2, 0.0), axis=(1, 2))
                    + np.sum(np.where(fin_t, (m_trt - km_trt[:, :, None]) ** 2, 0.0), axis=(1, 2))
                )
                df_m_r = (nv_tot - kv) + (nt_tot - kt)
                ok_reml = (kv >= 2.0) & (kt >= 2.0) & (df_m_r >= 1.0)
                ms_top = np.where(ok_reml, ss_top / np.maximum(df_t_r, 1.0), np.nan)
                ms_mid = np.where(ok_reml, ss_mid / np.maximum(df_m_r, 1.0), np.nan)
                use_top = ms_top >= ms_mid
                ms_pool = np.where(ok_reml, (ss_top + ss_mid) / np.maximum(df_t_r + df_m_r, 1.0), np.nan)
                inv_n = 1.0 / np.maximum(nv_tot, 1.0) + 1.0 / np.maximum(nt_tot, 1.0)
                se2_r = np.where(use_top, ms_top * inv_n, ms_pool * inv_n)
                df_r = np.where(use_top, df_t_r, df_t_r + df_m_r)
                t_r = grand_diff / np.sqrt(np.maximum(se2_r, 1e-30))
                p_r = np.where(ok_reml, _two_sided_t_pvals(t_r, np.where(ok_reml, df_r, 1.0)), np.nan)

                mu_lmm = np.where(ok_reml, grand_diff, mu_k)
                se2_lmm = np.where(ok_reml, se2_r, se2_k)
                df_lmm = np.where(ok_reml, df_r, df_top_1)
                t_lmm = np.where(ok_reml, t_r, t_top_1)
                p_reml = np.where(ok_reml, p_r, p_top)
            elif K >= 2:
                mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_k, se2_k, p_top, t_top_1, df_top_1
            elif K * P >= 2:
                mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_pl, se2_pl, p_plate, t_plate_1, df_plate_1
            else:
                mu_lmm = se2_lmm = p_reml = t_lmm = df_lmm = np.full(n_sims, np.nan)

        t_top_mat[:, d_idx] = t_top_1
        df_top_mat[:, d_idx] = df_top_1
        p_top_mat[:, d_idx] = p_top
        mu_top_mat[:, d_idx] = mu_k
        se2_top_mat[:, d_idx] = se2_k
        mu_lmm_mat[:, d_idx] = mu_lmm
        se2_lmm_mat[:, d_idx] = se2_lmm
        t_lmm_mat[:, d_idx] = t_lmm
        df_lmm_mat[:, d_idx] = df_lmm
        p_reml_mat[:, d_idx] = p_reml

    def rej(pvals: np.ndarray) -> float:
        valid = np.isfinite(pvals)
        return float(np.mean(pvals[valid] < alpha)) if np.any(valid) else float("nan")

    is_paired_dunnett = design != "unpaired_top"
    df_pool_nom = (
        float(_pooled_dunnett_df(df_top_nom, float(n_doses), rho_dunnett, paired=is_paired_dunnett))
        if (n_doses > 1 and np.isfinite(df_top_nom))
        else df_top_nom
    )
    dunnett_crit = (
        dunnett_critical_value(n_doses, df_pool_nom, rho=rho_dunnett, alpha=alpha)
        if np.isfinite(df_pool_nom)
        else float("nan")
    )
    if n_doses == 1:
        rej_top = rej(p_top_mat[:, 0])
        rej_reml = rej(p_reml_mat[:, 0])
        rej_any_top = rej_top
        rej_any_reml = rej_reml
        rej_pooled_any = rej_top
        rej_bonf_any = rej_top
    else:
        # Evaluate top-level and REML independently so K=1, P>=2 still computes valid REML Dunnett power
        rej_mat_top, any_v_top = _pooled_dunnett_reject_matrix(
            mu_top_mat, se2_top_mat, df_top_mat, n_doses, rho_dunnett, alpha,
            paired=is_paired_dunnett,
            se2_veh=se2_veh_top, df_veh=df_veh_top,
            se2_trt_mat=se2_trt_top_mat, df_trt_mat=df_trt_top_mat,
        )
        valid_p = any_v_top & np.isfinite(mu_top_mat[:, primary_arm])
        rej_top = float(np.mean(rej_mat_top[valid_p, primary_arm])) if np.any(valid_p) else float("nan")
        rej_any_top = float(np.mean(np.any(rej_mat_top[any_v_top], axis=1))) if np.any(any_v_top) else float("nan")
        rej_pooled_any = rej_any_top

        rej_mat_lmm, any_v_lmm = _pooled_dunnett_reject_matrix(
            mu_lmm_mat, se2_lmm_mat, df_lmm_mat, n_doses, rho_dunnett, alpha, paired=is_paired_dunnett
        )
        valid_r = any_v_lmm & np.isfinite(mu_lmm_mat[:, primary_arm])
        rej_reml = float(np.mean(rej_mat_lmm[valid_r, primary_arm])) if np.any(valid_r) else float("nan")
        rej_any_reml = float(np.mean(np.any(rej_mat_lmm[any_v_lmm], axis=1))) if np.any(any_v_lmm) else float("nan")

        # Heteroscedasticity-robust unpooled Bonferroni check (strictly <= alpha)
        any_p_ok = np.any(np.isfinite(p_top_mat), axis=1)
        rej_bonf_any = (
            float(np.mean(np.any(np.where(np.isfinite(p_top_mat[any_p_ok]), p_top_mat[any_p_ok] < alpha / n_doses, False), axis=1)))
            if np.any(any_p_ok)
            else float("nan")
        )

    return {
        "n_top": K,
        "n_mid_per_top": P,
        "plates_per_cond_per_top": P,
        "total_plates": total_plates,
        "wells_per_plate": wells_per_plate,
        "n_wells_per_cond_per_mid": W_trt,
        "n_wells_veh_per_mid": W_veh,
        "well_dropout_rate": well_dropout_rate,
        "n_doses": n_doses,
        "dose_interaction_corr": r_ic,
        "dunnett_rho": rho_dunnett if n_doses > 1 else float("nan"),
        "dunnett_df_pooled": df_pool_nom if n_doses > 1 else df_top_nom,
        "dunnett_crit": dunnett_crit,
        "total_wells_per_cond": K * P * W_trt,
        "total_wells_veh": K * P * W_veh,
        "total_wells": K * P * (W_veh + n_doses * W_trt),
        "design": design,
        "effect_sd": effect_sd,
        "var_top": var_top,
        "var_mid": var_mid,
        "var_resid": var_resid,
        "var_top_x_trt": var_top_x_trt,
        "trt_resid_var_scale": float(var_scale_list[0]) if var_scale_is_scalar else var_scale_list,
        "reject_naive_well": rej(p_naive_prim),
        "reject_plate_level": rej(p_plate_prim),
        "reject_top_level": rej_top,
        "reject_reml_lmm": rej_reml,
        "reject_any_dose_top_level": rej_any_top,
        "reject_any_dose_reml_lmm": rej_any_reml,
        "reject_pooled_dunnett_any_dose": rej_pooled_any,
        "reject_unpooled_bonf_any_dose": rej_bonf_any,
        "is_asymmetric": is_asymmetric,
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
    effect_sd: float | Sequence[float],
    design: str = "within_plate",
    var_site_x_trt: float = 0.0,
    var_top_x_trt: float = 0.0,
    n_sims: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261218,
    n_wells_veh_per_mid: Optional[int] = None,
    well_dropout_rate: float = 0.0,
    n_doses: int = 1,
    dose_interaction_corr: float = 0.0,
    trt_resid_var_scale: float | Sequence[float] = 1.0,
) -> Dict[str, Any]:
    """Monte Carlo power & Type-I error simulation for a 4-level multi-site MEA study.

    Hierarchy: ``n_sites (L) x n_top_per_site (K or [K_1..K_L]) x n_mid_per_top (P or [P_1..P_L]) x W``.
    Supports balanced & arbitrarily unbalanced multi-lab designs, asymmetric vehicle/drug well counts
    (``n_wells_veh_per_mid``), well-level QC dropout (``well_dropout_rate``) with NaN-safe Röver-Knapp-
    Hartung precision weighting, true ``D``-arm multi-dose pooled-SE Dunnett multiplicity
    (``n_doses >= 2``, scalar or vector ``effect_sd``), optional cross-dose interaction correlation
    (``dose_interaction_corr in [0, 1]``), and heteroscedastic treated-well residual variance scaling
    (``trt_resid_var_scale > 0``).

    Unbalanced / dropout ``reject_reml_lmm`` inference:
      Uses hierarchical DerSimonian-Laird precision weighting with Röver-Knapp-Hartung
      (modified HKSJ, Röver et al. 2015) variance estimation (``max(q_hk, 1.0) / W_sum``,
      ``df = L_surv - 1``). This preserves Type-I error protection across unknown positive
      ``var_site_x_trt`` at small ``L`` (where untruncated HKSJ or boundary-df pooling
      inflates Type-I to 9–11%), at the known trade-off of conservatism when ``L <= 4``
      and ``var_site_x_trt == 0``. ``reject_site_level`` and ``reject_any_dose_site_level``
      are the primary calibrated site-level metrics (with balanced REML pooling subject to
      small-``L`` pre-test variance pooling effects).
    """
    if n_sites < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}")
    if n_wells_per_cond_per_mid < 1:
        raise ValueError(f"n_wells_per_cond_per_mid must be >= 1, got {n_wells_per_cond_per_mid}")
    if not (0.0 <= well_dropout_rate < 0.8):
        raise ValueError(f"well_dropout_rate must be in [0, 0.8), got {well_dropout_rate}")
    if n_doses < 1:
        raise ValueError(f"n_doses must be >= 1, got {n_doses}")
    if not (0.0 <= dose_interaction_corr <= 1.0):
        raise ValueError(f"dose_interaction_corr must be in [0, 1], got {dose_interaction_corr}")

    eff_list, primary_arm = _normalize_effect_schedule(effect_sd, n_doses)
    var_scale_list = _normalize_var_scale_schedule(trt_resid_var_scale, n_doses)
    var_scale_is_scalar = isinstance(trt_resid_var_scale, (int, float, np.integer, np.floating))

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
    sd_site = math.sqrt(max(var_site, 0.0))
    sd_top = math.sqrt(max(var_top, 0.0))
    sd_mid = math.sqrt(max(var_mid, 0.0))
    sd_res = math.sqrt(max(var_resid, 1e-12))
    sd_res_trt_list = [sd_res * math.sqrt(sc) for sc in var_scale_list]
    var_resid_trt = var_resid * float(np.mean(var_scale_list))
    sd_st = math.sqrt(max(var_site_x_trt, 0.0))
    sd_tt = math.sqrt(max(var_top_x_trt, 0.0))
    r_ic = float(dose_interaction_corr) if n_doses > 1 else 0.0
    sd_st_sh, sd_st_sp = sd_st * math.sqrt(r_ic), sd_st * math.sqrt(1.0 - r_ic)
    sd_tt_sh, sd_tt_sp = sd_tt * math.sqrt(r_ic), sd_tt * math.sqrt(1.0 - r_ic)
    total_sd = math.sqrt(max(var_site + var_top + var_mid + var_resid, 1e-12))
    deltas = [e * total_sd for e in eff_list]

    L = int(n_sites)
    W_trt = int(n_wells_per_cond_per_mid)
    W_veh = int(n_wells_veh_per_mid) if n_wells_veh_per_mid is not None else W_trt
    if W_veh < 1:
        raise ValueError(f"n_wells_veh_per_mid must be >= 1, got {W_veh}")
    has_dropout = well_dropout_rate > 0.0

    K_arr = np.asarray(K_list, dtype=int)
    P_arr = np.asarray(P_list, dtype=int)
    K_tot = int(np.sum(K_arr))
    plates_per_arm = int(np.sum(K_arr * P_arr))
    wells_per_arm = plates_per_arm * W_trt

    def _apply_dropout(arr: np.ndarray) -> np.ndarray:
        if not has_dropout:
            return arr
        return np.where(rng.random(size=arr.shape) < well_dropout_rate, np.nan, arr)

    # Dunnett equicorrelation across n_doses sharing vehicle wells (+ optional shared site/donor x trt)
    # Exact per-site variance/covariance averaging avoids Jensen's inequality bias on unbalanced (K_l, P_l)
    k_f = K_arr.astype(np.float64)
    p_f = P_arr.astype(np.float64)
    w_v_eff = max(W_veh * (1.0 - well_dropout_rate), 1.0)
    w_t_eff = max(W_trt * (1.0 - well_dropout_rate), 1.0)
    if n_doses > 1:
        if design == "within_plate":
            v_sh_l = r_ic * (var_site_x_trt + var_top_x_trt / k_f) + var_resid / (k_f * p_f * w_v_eff)
            v_tot_l = var_site_x_trt + var_top_x_trt / k_f + (var_resid_trt / w_t_eff + var_resid / w_v_eff) / (k_f * p_f)
        elif design == "between_plate":
            v_sh_l = r_ic * (var_site_x_trt + var_top_x_trt / k_f) + (var_mid / p_f + var_resid / (p_f * w_v_eff)) / k_f
            v_tot_l = var_site_x_trt + (var_top_x_trt + 2.0 * var_mid / p_f + (var_resid_trt / w_t_eff + var_resid / w_v_eff) / p_f) / k_f
        else:
            v_sh_l = var_site + (var_top + var_mid / p_f + var_resid / (p_f * w_v_eff)) / k_f
            v_tot_l = 2.0 * var_site + var_site_x_trt + (2.0 * var_top + var_top_x_trt + 2.0 * var_mid / p_f + (var_resid_trt / w_t_eff + var_resid / w_v_eff) / p_f) / k_f
        v_sh = float(np.mean(v_sh_l))
        v_tot = float(np.mean(v_tot_l))
        rho_dunnett = float(np.clip(v_sh / max(v_tot, 1e-12), 0.0, 0.99))
    else:
        rho_dunnett = 0.5

    if design not in ("within_plate", "between_plate", "unpaired_site"):
        raise ValueError(f"Unknown design: {design!r}. Choose 'within_plate', 'between_plate', or 'unpaired_site'.")

    total_plates = plates_per_arm if design == "within_plate" else (n_doses + 1) * plates_per_arm
    wells_per_plate = (W_veh + n_doses * W_trt) if design == "within_plate" else max(W_veh, W_trt)
    if L >= 2 and design != "unpaired_site":
        df_site_nom = float(L - 1)
    elif L >= 2:
        v0_s = float(np.mean(var_site + (var_top + var_mid / p_f + var_resid / (p_f * w_v_eff)) / k_f))
        v1_s = float(np.mean(var_site + var_site_x_trt + (var_top + var_top_x_trt + var_mid / p_f + var_resid_trt / (p_f * w_t_eff)) / k_f))
        df_site_nom = float(((v0_s + v1_s) ** 2) / ((v0_s * v0_s + v1_s * v1_s) / max(L - 1, 1)))
    else:
        df_site_nom = float("nan")

    t_site_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    df_site_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    p_site_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    mu_site_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    se2_site_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    se2_veh_site: Optional[np.ndarray] = None
    df_veh_site: Optional[np.ndarray] = None
    se2_trt_site_mat: Optional[np.ndarray] = (
        np.full((n_sims, n_doses), np.nan, dtype=np.float64) if design == "unpaired_site" else None
    )
    df_trt_site_mat: Optional[np.ndarray] = (
        np.full((n_sims, n_doses), np.nan, dtype=np.float64) if design == "unpaired_site" else None
    )
    mu_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    se2_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    t_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    df_lmm_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    p_reml_mat = np.full((n_sims, n_doses), np.nan, dtype=np.float64)
    p_naive_prim = np.full(n_sims, np.nan, dtype=np.float64)
    p_donor_prim = np.full(n_sims, np.nan, dtype=np.float64)

    if is_balanced and not has_dropout:
        K, P = K_list[0], P_list[0]
        if design in ("within_plate", "between_plate"):
            u_site = rng.normal(0.0, sd_site, size=(n_sims, L, 1, 1, 1))
            u_top = rng.normal(0.0, sd_top, size=(n_sims, L, K, 1, 1))
            u_st_shared = rng.normal(0.0, sd_st_sh, size=(n_sims, L, 1, 1, 1)) if sd_st_sh > 0 else 0.0
            u_tt_shared = rng.normal(0.0, sd_tt_sh, size=(n_sims, L, K, 1, 1)) if sd_tt_sh > 0 else 0.0
            if design == "within_plate":
                u_mid = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
                y_veh = u_site + u_top + u_mid + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W_veh))
            else:
                u_mid_v = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
                y_veh = u_site + u_top + u_mid_v + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W_veh))
            veh_flat = y_veh.reshape(n_sims, -1)
            veh_lk = y_veh.mean(axis=(3, 4))

            for d_idx, delta in enumerate(deltas):
                sd_res_trt_d = sd_res_trt_list[d_idx]
                u_st = u_st_shared + (rng.normal(0.0, sd_st_sp, size=(n_sims, L, 1, 1, 1)) if sd_st_sp > 0 else 0.0)
                u_tt = u_tt_shared + (rng.normal(0.0, sd_tt_sp, size=(n_sims, L, K, 1, 1)) if sd_tt_sp > 0 else 0.0)
                if design == "within_plate":
                    y_trt = u_site + u_top + u_mid + delta + u_st + u_tt + rng.normal(0.0, sd_res_trt_d, size=(n_sims, L, K, P, W_trt))
                else:
                    u_mid_t = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
                    y_trt = u_site + u_top + u_mid_t + delta + u_st + u_tt + rng.normal(0.0, sd_res_trt_d, size=(n_sims, L, K, P, W_trt))

                if d_idx == primary_arm:
                    _, p_naive_prim = stats.ttest_ind(y_trt.reshape(n_sims, -1), veh_flat, axis=1, equal_var=False)

                diff_lk = y_trt.mean(axis=(3, 4)) - veh_lk  # (n_sims, L, K)
                diff_pool = diff_lk.reshape(n_sims, L * K)
                p_donor_pool, t_donor_pool, df_donor_pool, mu_dp, se2_dp = _rowwise_1samp_stats(diff_pool)
                if d_idx == primary_arm:
                    p_donor_prim = p_donor_pool

                diff_l = diff_lk.mean(axis=2)  # (n_sims, L)
                p_site, t_site, df_site, mu_s, se2_s = _rowwise_1samp_stats(diff_l)

                if L >= 2 and K >= 2:
                    grand = diff_lk.mean(axis=(1, 2))
                    ms_site = K * np.sum((diff_l - grand[:, None]) ** 2, axis=1) / (L - 1)
                    ms_don = np.sum((diff_lk - diff_l[:, :, None]) ** 2, axis=(1, 2)) / (L * (K - 1))
                    use_site = ms_site >= ms_don
                    ms_pool = ((L - 1) * ms_site + L * (K - 1) * ms_don) / (L * K - 1)
                    se2_lmm = np.where(use_site, ms_site / (L * K), ms_pool / (L * K))
                    df_lmm = np.where(use_site, float(L - 1), float(L * K - 1))
                    mu_lmm = grand
                    t_lmm = grand / np.sqrt(np.maximum(se2_lmm, 1e-30))
                    p_reml = _two_sided_t_pvals(t_lmm, df_lmm)
                elif L >= 2:
                    mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_s, se2_s, p_site, t_site, df_site
                elif L * K >= 2:
                    mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_dp, se2_dp, p_donor_pool, t_donor_pool, df_donor_pool
                else:
                    mu_lmm = se2_lmm = p_reml = t_lmm = df_lmm = np.full(n_sims, np.nan)

                t_site_mat[:, d_idx] = t_site
                df_site_mat[:, d_idx] = df_site
                p_site_mat[:, d_idx] = p_site
                mu_site_mat[:, d_idx] = mu_s
                se2_site_mat[:, d_idx] = se2_s
                mu_lmm_mat[:, d_idx] = mu_lmm
                se2_lmm_mat[:, d_idx] = se2_lmm
                t_lmm_mat[:, d_idx] = t_lmm
                df_lmm_mat[:, d_idx] = df_lmm
                p_reml_mat[:, d_idx] = p_reml

        else:  # balanced unpaired_site
            u_site_v = rng.normal(0.0, sd_site, size=(n_sims, L, 1, 1, 1))
            u_top_v = rng.normal(0.0, sd_top, size=(n_sims, L, K, 1, 1))
            u_mid_v = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
            y_veh = u_site_v + u_top_v + u_mid_v + rng.normal(0.0, sd_res, size=(n_sims, L, K, P, W_veh))
            veh_flat = y_veh.reshape(n_sims, -1)
            dm_v = y_veh.mean(axis=(3, 4))
            sm_v = dm_v.mean(axis=2)
            se2_veh_site, df_veh_site = _rowwise_arm_se2_df(sm_v)

            for d_idx, delta in enumerate(deltas):
                sd_res_trt_d = sd_res_trt_list[d_idx]
                u_site_t = rng.normal(0.0, sd_site, size=(n_sims, L, 1, 1, 1))
                u_top_t = rng.normal(0.0, sd_top, size=(n_sims, L, K, 1, 1))
                u_mid_t = rng.normal(0.0, sd_mid, size=(n_sims, L, K, P, 1))
                u_st = rng.normal(0.0, sd_st, size=(n_sims, L, 1, 1, 1))
                u_tt = rng.normal(0.0, sd_tt, size=(n_sims, L, K, 1, 1))
                y_trt = u_site_t + u_top_t + u_mid_t + delta + u_st + u_tt + rng.normal(0.0, sd_res_trt_d, size=(n_sims, L, K, P, W_trt))

                if d_idx == primary_arm:
                    _, p_naive_prim = stats.ttest_ind(y_trt.reshape(n_sims, -1), veh_flat, axis=1, equal_var=False)

                dm_t = y_trt.mean(axis=(3, 4))
                p_donor_pool, t_donor_pool, df_donor_pool, mu_dp, se2_dp = _rowwise_welch_stats(
                    dm_t.reshape(n_sims, L * K), dm_v.reshape(n_sims, L * K)
                )
                if d_idx == primary_arm:
                    p_donor_prim = p_donor_pool

                sm_t = dm_t.mean(axis=2)
                p_site, t_site, df_site, mu_s, se2_s = _rowwise_welch_stats(sm_t, sm_v)
                se2_trt_site_mat[:, d_idx], df_trt_site_mat[:, d_idx] = _rowwise_arm_se2_df(sm_t)

                if L >= 2 and K >= 2:
                    grand_diff = mu_s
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
                    se2_lmm = np.where(use_site, 2.0 * ms_site / (L * K), 2.0 * ms_pool / (L * K))
                    df_lmm = np.where(use_site, float(df_s), float(df_s + df_d))
                    mu_lmm = grand_diff
                    t_lmm = grand_diff / np.sqrt(np.maximum(se2_lmm, 1e-30))
                    p_reml = _two_sided_t_pvals(t_lmm, df_lmm)
                elif L >= 2:
                    mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_s, se2_s, p_site, t_site, df_site
                elif L * K >= 2:
                    mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_dp, se2_dp, p_donor_pool, t_donor_pool, df_donor_pool
                else:
                    mu_lmm = se2_lmm = p_reml = t_lmm = df_lmm = np.full(n_sims, np.nan)

                t_site_mat[:, d_idx] = t_site
                df_site_mat[:, d_idx] = df_site
                p_site_mat[:, d_idx] = p_site
                mu_site_mat[:, d_idx] = mu_s
                se2_site_mat[:, d_idx] = se2_s
                mu_lmm_mat[:, d_idx] = mu_lmm
                se2_lmm_mat[:, d_idx] = se2_lmm
                t_lmm_mat[:, d_idx] = t_lmm
                df_lmm_mat[:, d_idx] = df_lmm
                p_reml_mat[:, d_idx] = p_reml
    else:
        # Unbalanced (or dropout) 4-level multi-site DGP with NaN-safe Röver-Knapp-Hartung weighting
        def _hkt_precision_summary(
            site_means: np.ndarray,
            k_surv_mat: np.ndarray,
            p_eff_mat: np.ndarray,
            ss_don_arm: np.ndarray,
            df_don_row: np.ndarray,
            ss_pl_arm: np.ndarray,
            df_pl_row: np.ndarray,
            plate_scale: float = 1.0,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            """NaN-safe hierarchical DerSimonian-Laird + Röver-Knapp-Hartung (modified HKSJ) summary.

            Returns ``(est, se2, df_eff, ok_mask)`` with ``se2 = max(q_hk, 1.0) / W_sum`` and
            ``df_eff = L_surv - 1``, operating smoothly under well QC dropout without collapsing
            precision weighting.
            """
            fin_l = np.isfinite(site_means) & (k_surv_mat >= 1.0)
            L_surv = np.sum(fin_l, axis=1).astype(np.float64)
            has_don = df_don_row >= 1.0
            has_pl = df_pl_row >= 1.0
            ok = (L_surv >= 2.0) & (has_don | has_pl)

            ms_p = np.where(has_pl, (ss_pl_arm / np.maximum(df_pl_row, 1.0)) * plate_scale, 0.0)
            k_safe = np.maximum(k_surv_mat, 1.0)
            p_safe = np.maximum(p_eff_mat, 1.0)
            coef_p = np.sum(np.where(fin_l, np.maximum(k_surv_mat - 1.0, 0.0) / p_safe, 0.0), axis=1)

            tau2_d = np.where(
                has_don & has_pl,
                np.maximum(0.0, (ss_don_arm - ms_p * coef_p) / np.maximum(df_don_row, 1.0)),
                np.where(has_don, ss_don_arm / np.maximum(df_don_row, 1.0), 0.0),
            )
            s2_l = np.where(
                has_don[:, None] & has_pl[:, None],
                (tau2_d[:, None] + ms_p[:, None] / p_safe) / k_safe,
                np.where(
                    has_don[:, None],
                    tau2_d[:, None] / k_safe,
                    (ms_p[:, None] / p_safe) / k_safe,
                ),
            )
            w0 = np.where(fin_l, 1.0 / np.maximum(s2_l, 1e-30), 0.0)
            W0 = np.sum(w0, axis=1)
            sm_zero = np.where(fin_l, site_means, 0.0)
            est0 = np.sum(w0 * sm_zero, axis=1) / np.maximum(W0, 1e-30)
            Q = np.sum(w0 * np.where(fin_l, (sm_zero - est0[:, None]) ** 2, 0.0), axis=1)
            C = W0 - np.sum(w0 * w0, axis=1) / np.maximum(W0, 1e-30)
            tau2_s = np.maximum(0.0, (Q - np.maximum(L_surv - 1.0, 1.0)) / np.maximum(C, 1e-30))
            w = np.where(fin_l, 1.0 / np.maximum(tau2_s[:, None] + s2_l, 1e-30), 0.0)
            W_sum = np.sum(w, axis=1)
            est = np.sum(w * sm_zero, axis=1) / np.maximum(W_sum, 1e-30)
            q_hk = np.sum(w * np.where(fin_l, (sm_zero - est[:, None]) ** 2, 0.0), axis=1) / np.maximum(L_surv - 1.0, 1.0)
            se2 = np.maximum(q_hk, 1.0) / np.maximum(W_sum, 1e-30)
            df_eff = np.maximum(L_surv - 1.0, 1.0)
            ok &= np.isfinite(est) & np.isfinite(se2) & (se2 > 0.0)
            return est, se2, df_eff, ok

        if design in ("within_plate", "between_plate"):
            # Pre-generate shared site/donor/plate/vehicle draws once across all D dose arms
            u_site_l = [rng.normal(0.0, sd_site, size=(n_sims, 1, 1, 1)) for _ in range(L)]
            u_top_l = [rng.normal(0.0, sd_top, size=(n_sims, K_list[l_i], 1, 1)) for l_i in range(L)]
            u_mid_v_l = [rng.normal(0.0, sd_mid, size=(n_sims, K_list[l_i], P_list[l_i], 1)) for l_i in range(L)]
            u_st_sh_l = [rng.normal(0.0, sd_st_sh, size=(n_sims, 1, 1, 1)) if sd_st_sh > 0 else 0.0 for _ in range(L)]
            u_tt_sh_l = [rng.normal(0.0, sd_tt_sh, size=(n_sims, K_list[l_i], 1, 1)) if sd_tt_sh > 0 else 0.0 for l_i in range(L)]
            yv_l = [
                _apply_dropout(u_site_l[l_i] + u_top_l[l_i] + u_mid_v_l[l_i] + rng.normal(0.0, sd_res, size=(n_sims, K_list[l_i], P_list[l_i], W_veh)))
                for l_i in range(L)
            ]
            veh_flat = np.concatenate([yv.reshape(n_sims, -1) for yv in yv_l], axis=1)
            mv_l = [_nanmean_last(yv) for yv in yv_l]
            kmv_l = [_nanmean_last(mv) for mv in mv_l]

            for d_idx, delta in enumerate(deltas):
                sd_res_trt_d = sd_res_trt_list[d_idx]
                trt_wells_list, diff_don_list = [], []
                diff_l = np.full((n_sims, L), np.nan, dtype=np.float64)
                k_surv_mat = np.zeros((n_sims, L), dtype=np.float64)
                p_eff_mat = np.ones((n_sims, L), dtype=np.float64)
                ss_don = np.zeros(n_sims, dtype=np.float64)
                df_don_row = np.zeros(n_sims, dtype=np.float64)
                ss_plate = np.zeros(n_sims, dtype=np.float64)
                df_plate_row = np.zeros(n_sims, dtype=np.float64)

                for l_idx in range(L):
                    Kl, Pl = K_list[l_idx], P_list[l_idx]
                    u_st = u_st_sh_l[l_idx] + (rng.normal(0.0, sd_st_sp, size=(n_sims, 1, 1, 1)) if sd_st_sp > 0 else 0.0)
                    u_tt = u_tt_sh_l[l_idx] + (rng.normal(0.0, sd_tt_sp, size=(n_sims, Kl, 1, 1)) if sd_tt_sp > 0 else 0.0)
                    if design == "within_plate":
                        yt = _apply_dropout(
                            u_site_l[l_idx] + u_top_l[l_idx] + u_mid_v_l[l_idx] + delta + u_st + u_tt
                            + rng.normal(0.0, sd_res_trt_d, size=(n_sims, Kl, Pl, W_trt))
                        )
                        d_kp = _nanmean_last(yt) - mv_l[l_idx]
                        d_k = _nanmean_last(d_kp)
                        fin_p = np.isfinite(d_kp)
                        np_k = np.sum(fin_p, axis=2).astype(np.float64)
                        if Pl >= 2:
                            dev_p = np.where(fin_p, d_kp - d_k[:, :, None], 0.0)
                            ss_plate += np.sum(dev_p * dev_p, axis=(1, 2))
                            df_plate_row += np.sum(np.maximum(np_k - 1.0, 0.0), axis=1)
                        fin_k = np.isfinite(d_k)
                        k_s = np.sum(fin_k, axis=1).astype(np.float64)
                        p_eff_mat[:, l_idx] = np.where(k_s > 0, np.sum(np.where(fin_k, np_k, 0.0), axis=1) / np.maximum(k_s, 1.0), float(Pl))
                    else:
                        u_mt = rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                        yt = _apply_dropout(
                            u_site_l[l_idx] + u_top_l[l_idx] + u_mt + delta + u_st + u_tt
                            + rng.normal(0.0, sd_res_trt_d, size=(n_sims, Kl, Pl, W_trt))
                        )
                        mt = _nanmean_last(yt)
                        kmt = _nanmean_last(mt)
                        d_k = kmt - kmv_l[l_idx]
                        fin_v = np.isfinite(mv_l[l_idx])
                        fin_t = np.isfinite(mt)
                        nv_k = np.sum(fin_v, axis=2).astype(np.float64)
                        nt_k = np.sum(fin_t, axis=2).astype(np.float64)
                        if Pl >= 2:
                            dev_v = np.where(fin_v, mv_l[l_idx] - kmv_l[l_idx][:, :, None], 0.0)
                            dev_t = np.where(fin_t, mt - kmt[:, :, None], 0.0)
                            ss_plate += np.sum(dev_v * dev_v, axis=(1, 2)) + np.sum(dev_t * dev_t, axis=(1, 2))
                            df_plate_row += np.sum(np.maximum(nv_k - 1.0, 0.0) + np.maximum(nt_k - 1.0, 0.0), axis=1)
                        fin_k = np.isfinite(d_k)
                        k_s = np.sum(fin_k, axis=1).astype(np.float64)
                        # Harmonic effective plate count per donor: 2 / (1/nv + 1/nt)
                        p_harm = 2.0 / np.maximum(1.0 / np.maximum(nv_k, 1.0) + 1.0 / np.maximum(nt_k, 1.0), 1e-12)
                        p_eff_mat[:, l_idx] = np.where(k_s > 0, np.sum(np.where(fin_k, p_harm, 0.0), axis=1) / np.maximum(k_s, 1.0), float(Pl))

                    if d_idx == primary_arm:
                        trt_wells_list.append(yt.reshape(n_sims, -1))
                    diff_don_list.append(d_k)
                    diff_l[:, l_idx] = _nanmean_last(d_k)
                    k_surv_mat[:, l_idx] = k_s
                    if Kl >= 2:
                        dev_d = np.where(fin_k, d_k - diff_l[:, l_idx : l_idx + 1], 0.0)
                        ss_don += np.sum(dev_d * dev_d, axis=1)
                        df_don_row += np.maximum(k_s - 1.0, 0.0)

                if d_idx == primary_arm:
                    p_naive_prim = _rowwise_welch_pvals(np.concatenate(trt_wells_list, axis=1), veh_flat)
                diff_pool = np.concatenate(diff_don_list, axis=1)
                p_donor_pool, t_donor_pool, df_donor_pool, mu_dp, se2_dp = _rowwise_1samp_stats(diff_pool)
                if d_idx == primary_arm:
                    p_donor_prim = p_donor_pool

                p_site, t_site, df_site, mu_s, se2_s = _rowwise_1samp_stats(diff_l)

                if L >= 2:
                    plate_scale = 1.0 if design == "within_plate" else 2.0
                    est_re, se2_re, df_re, ok_re = _hkt_precision_summary(
                        diff_l, k_surv_mat, p_eff_mat, ss_don, df_don_row, ss_plate, df_plate_row, plate_scale=plate_scale
                    )
                    t_re = est_re / np.sqrt(np.maximum(se2_re, 1e-30))
                    p_re = np.where(ok_re, _two_sided_t_pvals(t_re, np.where(ok_re, df_re, 1.0)), np.nan)
                    mu_lmm = np.where(ok_re, est_re, mu_s)
                    se2_lmm = np.where(ok_re, se2_re, se2_s)
                    df_lmm = np.where(ok_re, df_re, df_site)
                    t_lmm = np.where(ok_re, t_re, t_site)
                    p_reml = np.where(ok_re, p_re, p_site)
                elif K_tot >= 2:
                    mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_dp, se2_dp, p_donor_pool, t_donor_pool, df_donor_pool
                else:
                    mu_lmm = se2_lmm = p_reml = t_lmm = df_lmm = np.full(n_sims, np.nan)

                t_site_mat[:, d_idx] = t_site
                df_site_mat[:, d_idx] = df_site
                p_site_mat[:, d_idx] = p_site
                mu_site_mat[:, d_idx] = mu_s
                se2_site_mat[:, d_idx] = se2_s
                mu_lmm_mat[:, d_idx] = mu_lmm
                se2_lmm_mat[:, d_idx] = se2_lmm
                t_lmm_mat[:, d_idx] = t_lmm
                df_lmm_mat[:, d_idx] = df_lmm
                p_reml_mat[:, d_idx] = p_reml

        else:  # unbalanced unpaired_site
            veh_wells_list, dm_v_list = [], []
            sm_v = np.full((n_sims, L), np.nan, dtype=np.float64)
            k_surv_v = np.zeros((n_sims, L), dtype=np.float64)
            p_eff_v = np.ones((n_sims, L), dtype=np.float64)
            ss_don_v = np.zeros(n_sims, dtype=np.float64)
            df_don_v = np.zeros(n_sims, dtype=np.float64)
            ss_pl_v = np.zeros(n_sims, dtype=np.float64)
            df_pl_v = np.zeros(n_sims, dtype=np.float64)
            for l_idx in range(L):
                Kl, Pl = K_list[l_idx], P_list[l_idx]
                yv = _apply_dropout(
                    rng.normal(0.0, sd_site, size=(n_sims, 1, 1, 1))
                    + rng.normal(0.0, sd_top, size=(n_sims, Kl, 1, 1))
                    + rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                    + rng.normal(0.0, sd_res, size=(n_sims, Kl, Pl, W_veh))
                )
                mv = _nanmean_last(yv)
                dv = _nanmean_last(mv)
                fin_mv = np.isfinite(mv)
                nv_k = np.sum(fin_mv, axis=2).astype(np.float64)
                fin_dv = np.isfinite(dv)
                k_sv = np.sum(fin_dv, axis=1).astype(np.float64)
                veh_wells_list.append(yv.reshape(n_sims, -1))
                dm_v_list.append(dv)
                sm_v[:, l_idx] = _nanmean_last(dv)
                k_surv_v[:, l_idx] = k_sv
                p_eff_v[:, l_idx] = np.where(k_sv > 0, np.sum(np.where(fin_dv, nv_k, 0.0), axis=1) / np.maximum(k_sv, 1.0), float(Pl))
                if Kl >= 2:
                    ddv = np.where(fin_dv, dv - sm_v[:, l_idx : l_idx + 1], 0.0)
                    ss_don_v += np.sum(ddv * ddv, axis=1)
                    df_don_v += np.maximum(k_sv - 1.0, 0.0)
                if Pl >= 2:
                    dpv = np.where(fin_mv, mv - dv[:, :, None], 0.0)
                    ss_pl_v += np.sum(dpv * dpv, axis=(1, 2))
                    df_pl_v += np.sum(np.maximum(nv_k - 1.0, 0.0), axis=1)
            veh_flat = np.concatenate(veh_wells_list, axis=1)
            dm_v_cat = np.concatenate(dm_v_list, axis=1)
            se2_veh_site, df_veh_site = _rowwise_arm_se2_df(sm_v)

            for d_idx, delta in enumerate(deltas):
                sd_res_trt_d = sd_res_trt_list[d_idx]
                trt_wells_list, dm_t_list = [], []
                sm_t = np.full((n_sims, L), np.nan, dtype=np.float64)
                k_surv_t = np.zeros((n_sims, L), dtype=np.float64)
                p_eff_t = np.ones((n_sims, L), dtype=np.float64)
                ss_don_t = np.zeros(n_sims, dtype=np.float64)
                df_don_t = np.zeros(n_sims, dtype=np.float64)
                ss_pl_t = np.zeros(n_sims, dtype=np.float64)
                df_pl_t = np.zeros(n_sims, dtype=np.float64)
                for l_idx in range(L):
                    Kl, Pl = K_list[l_idx], P_list[l_idx]
                    yt = _apply_dropout(
                        delta
                        + rng.normal(0.0, sd_site, size=(n_sims, 1, 1, 1))
                        + rng.normal(0.0, sd_st, size=(n_sims, 1, 1, 1))
                        + rng.normal(0.0, sd_top, size=(n_sims, Kl, 1, 1))
                        + rng.normal(0.0, sd_tt, size=(n_sims, Kl, 1, 1))
                        + rng.normal(0.0, sd_mid, size=(n_sims, Kl, Pl, 1))
                        + rng.normal(0.0, sd_res_trt_d, size=(n_sims, Kl, Pl, W_trt))
                    )
                    mt = _nanmean_last(yt)
                    dt = _nanmean_last(mt)
                    fin_mt = np.isfinite(mt)
                    nt_k = np.sum(fin_mt, axis=2).astype(np.float64)
                    fin_dt = np.isfinite(dt)
                    k_st = np.sum(fin_dt, axis=1).astype(np.float64)
                    if d_idx == primary_arm:
                        trt_wells_list.append(yt.reshape(n_sims, -1))
                    dm_t_list.append(dt)
                    sm_t[:, l_idx] = _nanmean_last(dt)
                    k_surv_t[:, l_idx] = k_st
                    p_eff_t[:, l_idx] = np.where(k_st > 0, np.sum(np.where(fin_dt, nt_k, 0.0), axis=1) / np.maximum(k_st, 1.0), float(Pl))
                    if Kl >= 2:
                        ddt = np.where(fin_dt, dt - sm_t[:, l_idx : l_idx + 1], 0.0)
                        ss_don_t += np.sum(ddt * ddt, axis=1)
                        df_don_t += np.maximum(k_st - 1.0, 0.0)
                    if Pl >= 2:
                        dpt = np.where(fin_mt, mt - dt[:, :, None], 0.0)
                        ss_pl_t += np.sum(dpt * dpt, axis=(1, 2))
                        df_pl_t += np.sum(np.maximum(nt_k - 1.0, 0.0), axis=1)

                if d_idx == primary_arm:
                    p_naive_prim = _rowwise_welch_pvals(np.concatenate(trt_wells_list, axis=1), veh_flat)
                dm_t_cat = np.concatenate(dm_t_list, axis=1)
                p_donor_pool, t_donor_pool, df_donor_pool, mu_dp, se2_dp = _rowwise_welch_stats(dm_t_cat, dm_v_cat)
                if d_idx == primary_arm:
                    p_donor_prim = p_donor_pool

                p_site, t_site, df_site, mu_s, se2_s = _rowwise_welch_stats(sm_t, sm_v)
                se2_trt_site_mat[:, d_idx], df_trt_site_mat[:, d_idx] = _rowwise_arm_se2_df(sm_t)

                if L >= 2:
                    e0, v0, df0, ok0 = _hkt_precision_summary(sm_v, k_surv_v, p_eff_v, ss_don_v, df_don_v, ss_pl_v, df_pl_v, plate_scale=1.0)
                    e1, v1, df1, ok1 = _hkt_precision_summary(sm_t, k_surv_t, p_eff_t, ss_don_t, df_don_t, ss_pl_t, df_pl_t, plate_scale=1.0)
                    ok_re = ok0 & ok1
                    df_re = ((v0 + v1) ** 2) / np.maximum((v0 ** 2) / np.maximum(df0, 1.0) + (v1 ** 2) / np.maximum(df1, 1.0), 1e-30)
                    se2_re = v0 + v1
                    mu_re = e1 - e0
                    t_re = mu_re / np.sqrt(np.maximum(se2_re, 1e-30))
                    p_re = np.where(ok_re, _two_sided_t_pvals(t_re, np.where(ok_re, df_re, 1.0)), np.nan)
                    mu_lmm = np.where(ok_re, mu_re, mu_s)
                    se2_lmm = np.where(ok_re, se2_re, se2_s)
                    df_lmm = np.where(ok_re, df_re, df_site)
                    t_lmm = np.where(ok_re, t_re, t_site)
                    p_reml = np.where(ok_re, p_re, p_site)
                elif K_tot >= 2:
                    mu_lmm, se2_lmm, p_reml, t_lmm, df_lmm = mu_dp, se2_dp, p_donor_pool, t_donor_pool, df_donor_pool
                else:
                    mu_lmm = se2_lmm = p_reml = t_lmm = df_lmm = np.full(n_sims, np.nan)

                t_site_mat[:, d_idx] = t_site
                df_site_mat[:, d_idx] = df_site
                p_site_mat[:, d_idx] = p_site
                mu_site_mat[:, d_idx] = mu_s
                se2_site_mat[:, d_idx] = se2_s
                mu_lmm_mat[:, d_idx] = mu_lmm
                se2_lmm_mat[:, d_idx] = se2_lmm
                t_lmm_mat[:, d_idx] = t_lmm
                df_lmm_mat[:, d_idx] = df_lmm
                p_reml_mat[:, d_idx] = p_reml

    def rej(pvals: np.ndarray) -> float:
        valid = np.isfinite(pvals)
        return float(np.mean(pvals[valid] < alpha)) if np.any(valid) else float("nan")

    is_paired_site = design != "unpaired_site"
    df_pool_nom = (
        float(_pooled_dunnett_df(df_site_nom, float(n_doses), rho_dunnett, paired=is_paired_site))
        if (n_doses > 1 and np.isfinite(df_site_nom))
        else df_site_nom
    )
    dunnett_crit = (
        dunnett_critical_value(n_doses, df_pool_nom, rho=rho_dunnett, alpha=alpha)
        if np.isfinite(df_pool_nom)
        else float("nan")
    )
    if n_doses == 1:
        rej_site = rej(p_site_mat[:, 0])
        rej_reml = rej(p_reml_mat[:, 0])
        rej_any_site = rej_site
        rej_any_reml = rej_reml
        rej_pooled_any = rej_site
        rej_bonf_any = rej_site
    else:
        # Evaluate site-level and REML independently so L=1, K_tot>=2 still computes valid REML Dunnett power
        rej_mat_s, any_v_s = _pooled_dunnett_reject_matrix(
            mu_site_mat, se2_site_mat, df_site_mat, n_doses, rho_dunnett, alpha,
            paired=is_paired_site,
            se2_veh=se2_veh_site, df_veh=df_veh_site,
            se2_trt_mat=se2_trt_site_mat, df_trt_mat=df_trt_site_mat,
        )
        valid_s = any_v_s & np.isfinite(mu_site_mat[:, primary_arm])
        rej_site = float(np.mean(rej_mat_s[valid_s, primary_arm])) if np.any(valid_s) else float("nan")
        rej_any_site = float(np.mean(np.any(rej_mat_s[any_v_s], axis=1))) if np.any(any_v_s) else float("nan")
        rej_pooled_any = rej_any_site

        rej_mat_r, any_v_r = _pooled_dunnett_reject_matrix(
            mu_lmm_mat, se2_lmm_mat, df_lmm_mat, n_doses, rho_dunnett, alpha, paired=is_paired_site
        )
        valid_r = any_v_r & np.isfinite(mu_lmm_mat[:, primary_arm])
        rej_reml = float(np.mean(rej_mat_r[valid_r, primary_arm])) if np.any(valid_r) else float("nan")
        rej_any_reml = float(np.mean(np.any(rej_mat_r[any_v_r], axis=1))) if np.any(any_v_r) else float("nan")

        any_p_ok = np.any(np.isfinite(p_site_mat), axis=1)
        rej_bonf_any = (
            float(np.mean(np.any(np.where(np.isfinite(p_site_mat[any_p_ok]), p_site_mat[any_p_ok] < alpha / n_doses, False), axis=1)))
            if np.any(any_p_ok)
            else float("nan")
        )

    return {
        "n_sites": L,
        "n_top_per_site": K_list[0] if is_balanced else K_list,
        "n_mid_per_top": P_list[0] if is_balanced else P_list,
        "is_balanced": is_balanced,
        "n_wells_per_cond_per_mid": W_trt,
        "n_wells_veh_per_mid": W_veh,
        "well_dropout_rate": well_dropout_rate,
        "n_doses": n_doses,
        "dose_interaction_corr": r_ic,
        "dunnett_rho": rho_dunnett if n_doses > 1 else float("nan"),
        "dunnett_df_pooled": df_pool_nom if n_doses > 1 else df_site_nom,
        "dunnett_crit": dunnett_crit,
        "total_top_units": K_tot,
        "total_plates": total_plates,
        "wells_per_plate": wells_per_plate,
        "total_wells_per_cond": wells_per_arm,
        "total_wells_veh": plates_per_arm * W_veh,
        "total_wells": plates_per_arm * (W_veh + n_doses * W_trt),
        "design": design,
        "effect_sd": effect_sd,
        "var_site": var_site,
        "var_site_x_trt": var_site_x_trt,
        "var_top": var_top,
        "var_top_x_trt": var_top_x_trt,
        "trt_resid_var_scale": float(var_scale_list[0]) if var_scale_is_scalar else var_scale_list,
        "var_mid": var_mid,
        "var_resid": var_resid,
        "reject_naive_well": rej(p_naive_prim),
        "reject_donor_pooled": rej(p_donor_prim),
        "reject_site_level": rej_site,
        "reject_reml_lmm": rej_reml,
        "reject_any_dose_site_level": rej_any_site,
        "reject_any_dose_reml_lmm": rej_any_reml,
        "reject_pooled_dunnett_any_dose": rej_pooled_any,
        "reject_unpooled_bonf_any_dose": rej_bonf_any,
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
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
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
