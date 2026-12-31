"""Unit, known-truth, and cross-package parity tests for v0.4.0 extended biostatistical models:
  - Correlated random-intercept + random-slope REML LMM ``fit_correlated_random_slopes_reml``
    (cross-checked directly against ``statsmodels.MixedLM`` on G, sigma^2, beta, and REML LL)
  - Longitudinal MMRM REML ``fit_mmrm_reml`` (AR(1), irregular continuous-time AR(1), CS exact
    equivalence to random-intercept REML, and Unstructured UN visit covariance)
  - Concentration-response Hill fitter & hierarchical cluster-bootstrap BMC ``fit_hill_bmc``
    plus ``meavalidate bmc`` CLI subcommand.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from meavalidate import (
    fit_correlated_random_slopes_reml,
    fit_hill_bmc,
    fit_mmrm_reml,
    fit_reml_variance_components,
    hill_curve,
)
from meavalidate.cli import main as cli_main


def test_correlated_random_slopes_reml_matches_statsmodels_and_recovers_truth():
    """Verify exact recovery of correlated (1 + x | group) variance/covariance & parity with statsmodels."""
    rng = np.random.default_rng(202612)
    n_groups = 30
    n_per_grp = 12
    G_true = np.array([[2.0, -0.75], [-0.75, 0.80]], dtype=np.float64)
    L_true = np.linalg.cholesky(G_true)
    sigma_e_true = 0.50

    u_true = rng.standard_normal((n_groups, 2)) @ L_true.T
    rows = []
    for g in range(n_groups):
        xs = np.linspace(0.0, 4.0, n_per_grp)
        for x in xs:
            y = 1.5 + 0.9 * x + u_true[g, 0] + u_true[g, 1] * x + rng.normal(0.0, sigma_e_true)
            rows.append({"group": f"G{g:02d}", "time_x": float(x), "y": float(y)})
    df = pd.DataFrame(rows)

    res = fit_correlated_random_slopes_reml(
        df, y_col="y", fixed_cols=["time_x"], group_col="group", slope_col="time_x",
        continuous_fixed_cols=["time_x"],
    )
    assert res.converged
    assert not res.is_singular
    assert 0.8 < res.var_intercept < 4.0
    assert 0.3 < res.var_slope < 1.8
    assert res.corr_intercept_slope < -0.15
    assert 0.15 < res.var_residual < 0.40

    # Direct exact cross-check against statsmodels MixedLM (re_formula="~time_x", REML=True)
    sm_fit = smf.mixedlm("y ~ time_x", df, groups=df["group"], re_formula="~time_x").fit(reml=True)
    assert np.isclose(res.reml_loglik, float(sm_fit.llf), atol=0.05)
    assert np.isclose(res.var_residual, float(sm_fit.scale), rtol=0.03)
    assert np.isclose(res.var_intercept, float(sm_fit.cov_re.iloc[0, 0]), rtol=0.05)
    assert np.isclose(res.var_slope, float(sm_fit.cov_re.iloc[1, 1]), rtol=0.05)
    assert np.isclose(res.cov_intercept_slope, float(sm_fit.cov_re.iloc[0, 1]), atol=0.05)
    assert np.isclose(res.fixed_effects["Intercept"], float(sm_fit.fe_params["Intercept"]), atol=1e-3)
    assert np.isclose(res.fixed_effects["time_x"], float(sm_fit.fe_params["time_x"]), atol=1e-3)

    # BLUPs must strongly correlate with true random intercepts & slopes
    est_int = np.array([res.blups[f"G{g:02d}"][0] for g in range(n_groups)])
    est_slp = np.array([res.blups[f"G{g:02d}"][1] for g in range(n_groups)])
    assert float(np.corrcoef(est_int, u_true[:, 0])[0, 1]) > 0.90
    assert float(np.corrcoef(est_slp, u_true[:, 1])[0, 1]) > 0.90

    # Satterthwaite fixed-effect summary df should reflect group-level df (~n_groups - 1), NOT n_obs!
    summ = res.fixed_effects_summary()
    df_slope = float(summ.loc[summ["term"] == "time_x", "df_satterthwaite"].iloc[0])
    assert 15.0 < df_slope < 45.0

    # Affine shift invariance on slope_col: shifting time_x -> time_x + 100 preserves REML LL & slope variance
    df_shift = df.copy()
    df_shift["time_x"] = df_shift["time_x"] + 100.0
    res_shift = fit_correlated_random_slopes_reml(
        df_shift, y_col="y", fixed_cols=["time_x"], group_col="group", slope_col="time_x",
        continuous_fixed_cols=["time_x"],
    )
    assert np.isclose(res_shift.var_slope, res.var_slope, rtol=1e-3)
    assert np.isclose(res_shift.fixed_effects["time_x"], res.fixed_effects["time_x"], atol=1e-4)
    assert np.isclose(res_shift.reml_loglik, res.reml_loglik, atol=1e-2)


def test_mmrm_reml_cs_matches_random_intercept_reml_and_recovers_ar1_and_un():
    """Verify MMRM CS algebraic equivalence to random-intercept REML, AR(1) continuous-time recovery, and UN."""
    rng = np.random.default_rng(777)

    # 1. Compound Symmetry (CS) == Random-Intercept REML identically
    n_units, n_visits = 24, 5
    u_unit = rng.normal(0.0, math.sqrt(1.2), size=n_units)
    rows = []
    for i in range(n_units):
        arm = "Drug" if i >= n_units // 2 else "DMSO"
        for t in range(n_visits):
            if i % 7 == 0 and t == n_visits - 1:
                continue  # unbalanced missing last visit
            mu = 2.0 + (0.6 if arm == "Drug" else 0.0) + 0.3 * t
            rows.append({"well": f"W{i:02d}", "visit": t, "arm": arm, "y": mu + u_unit[i] + rng.normal(0, math.sqrt(0.4))})
    df_cs = pd.DataFrame(rows)

    mmrm_cs = fit_mmrm_reml(
        df_cs, y_col="y", fixed_cols=["arm", "visit"], unit_col="well", time_col="visit",
        cov_structure="cs", reference_levels={"arm": "DMSO"},
    )
    reml_ri = fit_reml_variance_components(
        df_cs, y_col="y", fixed_cols=["arm", "visit"], vc_cols=["well"],
        reference_levels={"arm": "DMSO"},
    )
    assert mmrm_cs.converged and reml_ri.converged
    expected_rho = reml_ri.variances["well"] / (reml_ri.variances["well"] + reml_ri.variances["residual"])
    expected_tot = reml_ri.variances["well"] + reml_ri.variances["residual"]
    assert np.isclose(mmrm_cs.rho, expected_rho, atol=1e-4)
    assert np.isclose(mmrm_cs.sigma2_resid, expected_tot, rtol=1e-4)
    assert np.isclose(mmrm_cs.reml_loglik, reml_ri.reml_loglik, atol=1e-3)
    assert np.isclose(mmrm_cs.fixed_effects["arm_Drug"], reml_ri.fixed_effects["arm_Drug"], atol=1e-4)

    # 2. Continuous-time AR(1) with irregular DIV visits [7, 10, 17, 29]
    divs = np.array([7.0, 10.0, 17.0, 29.0])
    dt_norm = np.abs(divs[:, None] - divs[None, :]) / 3.0
    rho_true = 0.78
    cov_ar1_true = 1.5 * np.power(rho_true, dt_norm)
    L_ar1 = np.linalg.cholesky(cov_ar1_true)
    rows_ar = []
    for i in range(45):
        arm = "Drug" if i % 2 == 0 else "DMSO"
        eps = L_ar1 @ rng.standard_normal(len(divs))
        for ti, dv in enumerate(divs):
            y = 1.0 + (1.2 if (arm == "Drug" and dv >= 17) else 0.0) + 0.05 * dv + eps[ti]
            rows_ar.append({"well": f"A{i:02d}", "div": float(dv), "arm": arm, "y": float(y)})
    df_ar = pd.DataFrame(rows_ar)
    mmrm_ar = fit_mmrm_reml(
        df_ar, y_col="y", fixed_cols=["arm*div"], unit_col="well", time_col="div",
        cov_structure="ar1", continuous_time=True, reference_levels={"arm": "DMSO"},
    )
    assert mmrm_ar.converged
    assert abs(float(mmrm_ar.rho) - rho_true) < 0.12
    assert abs(mmrm_ar.sigma2_resid - 1.5) < 0.45

    # 3. Unstructured (UN) 4x4 heteroscedastic visit covariance matrix
    cov_un_true = np.array([
        [0.6, 0.35, 0.25, 0.15],
        [0.35, 1.2, 0.70, 0.45],
        [0.25, 0.70, 2.0, 1.10],
        [0.15, 0.45, 1.10, 3.0],
    ], dtype=np.float64)
    L_un = np.linalg.cholesky(cov_un_true)
    rows_un = []
    for i in range(60):
        arm = "Drug" if i >= 30 else "DMSO"
        eps = L_un @ rng.standard_normal(4)
        for t in range(4):
            rows_un.append({"well": f"U{i:02d}", "visit": t, "arm": arm, "y": (0.8 if arm == "Drug" else 0.0) + eps[t]})
    df_un = pd.DataFrame(rows_un)
    mmrm_un = fit_mmrm_reml(
        df_un, y_col="y", fixed_cols=["arm", "visit"], unit_col="well", time_col="visit",
        cov_structure="un", reference_levels={"arm": "DMSO"},
    )
    assert mmrm_un.converged and mmrm_un.rho is None
    assert mmrm_un.visit_cov_matrix.shape == (4, 4)
    diag_est = np.diag(mmrm_un.visit_cov_matrix)
    assert diag_est[3] > diag_est[2] > diag_est[1] > diag_est[0]
    assert np.allclose(mmrm_un.visit_cov_matrix, cov_un_true, rtol=0.35, atol=0.35)


def test_hill_bmc_recovery_cluster_vs_naive_ci_and_cli(tmp_path, capsys):
    """Verify 4-param Hill BMC recovery, cluster-bootstrap CI widening under plate clustering, and CLI."""
    rng = np.random.default_rng(20261230)
    concs = np.array([0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
    e0_t, emax_t, ac50_t, hill_t = 10.0, 2.0, 1.2, 1.8

    # Simulate 14 plates with strong plate-level potency (log10 AC50) & baseline clustering
    rows = []
    for p in range(14):
        p_ac50 = ac50_t * (10.0 ** rng.normal(0.0, 0.22))
        p_e0 = e0_t + rng.normal(0.0, 0.6)
        for c in concs:
            n_w = 6 if c == 0.0 else 3
            mu = float(hill_curve(np.array([c]), p_e0, emax_t, p_ac50, hill_t)[0])
            for _ in range(n_w):
                rows.append({"plate": f"P{p:02d}", "conc_uM": float(c), "mfr": float(mu + rng.normal(0.0, 0.35))})
    df = pd.DataFrame(rows)

    res = fit_hill_bmc(
        df, conc_col="conc_uM", y_col="mfr", cluster_col="plate",
        bmr_mode="sd", bmr_value=1.0, direction="down",
        n_boot=200, compare_naive_ci=True, seed=42,
    )
    assert res.converged and res.hit_call
    assert res.r_squared > 0.80
    assert abs(math.log10(res.ac50 / ac50_t)) < 0.20
    assert res.bmc_ci95[0] < res.bmc < res.bmc_ci95[1]
    assert res.naive_bmc_ci95 is not None
    # Under real plate-level clustering, cluster-bootstrap AC50/BMC CI MUST be wider than naive well CI!
    w_cluster = math.log10(res.ac50_ci95[1] / res.ac50_ci95[0])
    w_naive = math.log10(res.naive_ac50_ci95[1] / res.naive_ac50_ci95[0])
    assert w_cluster > w_naive * 1.15, f"Expected cluster CI ({w_cluster:.3f}) > naive CI ({w_naive:.3f})"

    # Flat null curve must produce hit_call == False AND strict RFC 8259 JSON from to_dict()
    df_null = pd.DataFrame({
        "plate": [f"P{i // 16}" for i in range(160)],
        "conc_uM": np.tile(concs, 20),
        "mfr": rng.normal(5.0, 0.5, size=160),
    })
    res_null = fit_hill_bmc(df_null, "conc_uM", "mfr", cluster_col="plate", n_boot=0)
    assert not res_null.hit_call
    _ = json.loads(json.dumps(res_null.to_dict(), allow_nan=False))

    # 4-timepoint numeric slope_col must default to continuous inside fit_correlated_random_slopes_reml
    rows_4t = []
    for d_i in range(6):
        b0 = rng.normal(0.0, 0.4)
        b1 = rng.normal(0.0, 0.05)
        for trt, te in [("DMSO", 0.0), ("Drug", 0.8)]:
            for div in (7.0, 14.0, 21.0, 35.0):
                rows_4t.append({"donor": f"D{d_i}", "trt": trt, "div": div, "y": 1.0 + b0 + (0.04 + b1) * div + te + rng.normal(0, 0.15)})
    rs_4t = fit_correlated_random_slopes_reml(pd.DataFrame(rows_4t), "y", ["div", "trt"], "donor", "div")
    assert rs_4t.converged and len(rs_4t.fixed_effects) == 3 and "div" in rs_4t.fixed_effects

    # CLI end-to-end smoke test (RFC 8259 JSON)
    csv_p = tmp_path / "dose.csv"
    df.to_csv(csv_p, index=False)
    rc = cli_main([
        "bmc", "--csv", str(csv_p), "--conc", "conc_uM", "--y", "mfr",
        "--cluster", "plate", "--boot", "40", "--compare-naive", "--format", "json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hit_call"] is True and out["n_clusters"] == 14 and out["bmc"] > 0.0
