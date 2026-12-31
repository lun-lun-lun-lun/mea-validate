"""Unit and regression tests for Part 1: exact REML variance components & log-likelihood,
non-alphabetical statsmodels cross-check, edge cases, parametric bootstrap, nested power
& Type-I calibration across all 3 designs (including balanced REML LMM), and exact binomial CIs.
"""
import time
import numpy as np
import pandas as pd
import pytest
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.stats as stats

from meavalidate.variance_power import (
    _build_block_structure,
    _profile_reml_nll_and_grad,
    bootstrap_variance_components,
    build_reference_panel_ci_table,
    clopper_pearson_ci,
    dunnett_critical_value,
    dunnett_disjunctive_power,
    fit_reml_variance_components,
    simulate_multisite_power_cell,
    simulate_nested_power_cell,
    wilson_ci,
)


def test_analytical_reml_gradient_matches_finite_diff():
    """Verify exact analytical REML gradient matches numerical finite differences (<1e-5)."""
    rng = np.random.default_rng(101)
    rows = []
    for d in range(6):
        for p in [d % 4, (d + 1) % 4]:
            for w in range(5):
                rows.append({"donor": f"D{d}", "plate": f"P{p}", "age": w % 3, "y": rng.normal()})
    df = pd.DataFrame(rows)
    y, struct = _build_block_structure(df, "y", ["age"], ["donor", "plate"])
    err = sopt.check_grad(
        lambda r: _profile_reml_nll_and_grad(r, y, struct, need_grad=False)[0],
        lambda r: _profile_reml_nll_and_grad(r, y, struct, need_grad=True)[1],
        np.array([0.7, 0.3]),
    )
    assert err < 1e-5


def test_reml_recovers_crossed_variance_components_and_exact_loglik():
    """Verify exact profile-REML recovers known crossed variances and agrees with
    statsmodels.MixedLM on BOTH variance estimates AND exact REML log-likelihood.
    """
    rng = np.random.default_rng(12345)
    rows = []
    u_donor = rng.normal(0, np.sqrt(1.5), size=12)
    u_plate = rng.normal(0, np.sqrt(0.8), size=12)
    for d in range(12):
        for offset in range(4):
            p = (d + offset) % 12
            for w in range(8):
                y = 2.0 + u_donor[d] + u_plate[p] + rng.normal(0, np.sqrt(0.5))
                rows.append({"donor": f"D{d}", "plate": f"P{p}", "y": y})
    df = pd.DataFrame(rows)

    res = fit_reml_variance_components(
        df, y_col="y", fixed_cols=[], vc_cols=["donor", "plate"], cross_check_statsmodels=True
    )
    assert res.converged
    assert 0.5 < res.variances["donor"] < 3.5
    assert 0.2 < res.variances["plate"] < 2.2
    assert 0.35 < res.variances["residual"] < 0.70
    assert res.statsmodels_variances is not None
    assert res.statsmodels_loglik is not None
    for k in ["donor", "plate", "residual"]:
        assert np.isclose(res.variances[k], res.statsmodels_variances[k], rtol=0.05, atol=0.03)
    # Exact REML log-likelihood (including -0.5*(n-p)*log(2*pi)) must agree closely with statsmodels
    assert np.isclose(res.reml_loglik, res.statsmodels_loglik, atol=0.05)


def test_statsmodels_cross_check_non_alphabetical_vc_order():
    """Regression test: statsmodels sorts exog_vc.names alphabetically; sm_vars must NEVER
    swap variance components when vc_cols is passed in non-alphabetical order (e.g. ['z_donor', 'a_plate']).
    """
    rng = np.random.default_rng(42)
    u_z = rng.normal(0, 2.0, size=10)
    u_a = rng.normal(0, 0.2, size=10)
    rows = []
    for d in range(10):
        for offset in range(3):
            p = (d + offset) % 10
            for w in range(5):
                rows.append({
                    "z_donor": f"D{d}",
                    "a_plate": f"P{p}",
                    "y": u_z[d] + u_a[p] + rng.normal(0, 0.5),
                })
    df = pd.DataFrame(rows)

    res = fit_reml_variance_components(
        df, y_col="y", fixed_cols=[], vc_cols=["z_donor", "a_plate"], cross_check_statsmodels=True
    )
    assert res.converged
    assert res.variances["z_donor"] > 1.0
    assert res.variances["a_plate"] < 0.5
    assert res.statsmodels_variances is not None
    # Crucial: z_donor must remain the large variance in statsmodels_variances too (not swapped!)
    assert res.statsmodels_variances["z_donor"] > 1.0
    assert res.statsmodels_variances["a_plate"] < 0.5


def test_reml_boundary_zero_and_edge_cases():
    """Verify REML handles boundary zero VC, empty vc_cols, inf in fixed_cols, n<=p, and constant y."""
    rng = np.random.default_rng(7)
    rows = [{"plate": f"P{p}", "y": rng.normal(0, 1.0)} for p in range(10) for _ in range(10)]
    df = pd.DataFrame(rows)
    res = fit_reml_variance_components(df, y_col="y", fixed_cols=[], vc_cols=["plate"], cross_check_statsmodels=False)
    assert res.converged
    assert res.iccs["plate"] < 0.15
    assert np.isclose(sum(res.iccs.values()), 1.0)

    # Empty vc_cols -> residual-only OLS/REML without crashing
    df_empty_vc = pd.DataFrame({"y": [1.0, 2.1, 3.0, 4.2, 5.1], "x": [0, 1, 0, 1, 0]})
    res_ols = fit_reml_variance_components(df_empty_vc, "y", ["x"], [], cross_check_statsmodels=False)
    assert res_ols.converged
    assert res_ols.iccs == {"residual": 1.0}
    assert np.isfinite(res_ols.reml_loglik)

    # Inf in continuous fixed_col must be filtered out rather than poisoning Cholesky with NaN
    df_inf = pd.DataFrame({
        "y": np.linspace(0.0, 10.0, 25) + rng.normal(0, 0.2, 25),
        "x": list(range(24)) + [np.inf],
        "g": [f"G{i % 5}" for i in range(25)],
    })
    res_inf = fit_reml_variance_components(df_inf, "y", ["x"], ["g"], cross_check_statsmodels=False)
    assert res_inf.converged
    assert res_inf.n_obs == 24
    assert all(np.isfinite(v) for v in res_inf.variances.values())

    # n <= p must raise ValueError cleanly
    df_small = pd.DataFrame({"y": [1.0, 2.0], "x": ["a", "b"], "g": ["G1", "G2"]})
    with pytest.raises(ValueError, match="Insufficient observations"):
        fit_reml_variance_components(df_small, "y", ["x"], ["g"], cross_check_statsmodels=False)

    # Rank-deficient X must raise ValueError cleanly
    df_collin = pd.DataFrame({
        "y": rng.normal(size=20),
        "x1": np.arange(20, dtype=float),
        "x2": 2.0 * np.arange(20, dtype=float),
        "g": [f"G{i % 4}" for i in range(20)],
    })
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_reml_variance_components(
            df_collin, "y", ["x1", "x2"], ["g"],
            cross_check_statsmodels=False, categorical_fixed_cols=[],
        )


def test_bootstrap_variance_components_bounds_and_reproducibility():
    """Verify parametric bootstrap returns valid, reproducible 95% CIs containing point estimates."""
    rng = np.random.default_rng(314)
    u_g = rng.normal(0, 1.0, size=12)
    df = pd.DataFrame([
        {"grp": f"G{g}", "y": u_g[g] + rng.normal(0, 1.0)}
        for g in range(12) for _ in range(10)
    ])
    fit = fit_reml_variance_components(df, "y", [], ["grp"], cross_check_statsmodels=False)
    ci1 = bootstrap_variance_components(df, "y", [], ["grp"], fit, n_boot=40, seed=99)
    ci2 = bootstrap_variance_components(df, "y", [], ["grp"], fit, n_boot=40, seed=99)
    assert ci1 == ci2
    lo, hi = ci1["grp"]
    assert 0.0 <= lo <= hi <= 1.0
    assert hi > 0.15

    # Verify composite_sums exact identity: non_well_total == 1 - residual inside every bootstrap draw
    df2 = pd.DataFrame([
        {"a": f"A{g // 2}", "b": f"B{g}", "y": u_g[g] + rng.normal(0, 1.0)}
        for g in range(12) for _ in range(10)
    ])
    fit2 = fit_reml_variance_components(df2, "y", [], ["a", "b"], cross_check_statsmodels=False)
    ci_comp = bootstrap_variance_components(
        df2, "y", [], ["a", "b"], fit2, n_boot=50, seed=77,
        composite_sums={"non_well": ["a", "b"]},
    )
    assert np.isclose(ci_comp["non_well"][0], 1.0 - ci_comp["residual"][1], atol=1e-12)
    assert np.isclose(ci_comp["non_well"][1], 1.0 - ci_comp["residual"][0], atol=1e-12)
    assert ci_comp["non_well"][0] <= ci_comp["non_well"][1]
    with pytest.raises(ValueError, match="Unknown VC"):
        bootstrap_variance_components(
            df2, "y", [], ["a", "b"], fit2, n_boot=5, seed=77,
            composite_sums={"bad": ["nonexistent"]},
        )


def test_power_sim_calibration_all_three_designs_and_plate_accounting():
    """Verify Type-I calibration, plate-count accounting, and REML LMM across all 3 designs."""
    # Between-plate: total_plates == 2 * K * P; naive well inflated; top/plate/reml calibrated when vi=0
    res_bw = simulate_nested_power_cell(
        n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_top=0.25, var_mid=0.35, var_resid=0.40,
        effect_sd=0.0, design="between_plate", n_sims=2000, alpha=0.05, seed=99,
    )
    assert res_bw["total_plates"] == 16
    assert res_bw["reject_naive_well"] > 0.20
    assert 0.03 < res_bw["reject_top_level"] < 0.08
    assert 0.03 < res_bw["reject_plate_level"] < 0.08  # fixed top-adjusted plate test!
    assert 0.015 < res_bw["reject_reml_lmm"] < 0.075

    # Within-plate: total_plates == K * P; with vi=0.25, top and reml stay calibrated while plate inflates
    res_wi = simulate_nested_power_cell(
        n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_top=0.02, var_mid=0.50, var_resid=0.48, var_top_x_trt=0.25,
        effect_sd=0.0, design="within_plate", n_sims=2000, alpha=0.05, seed=100,
    )
    assert res_wi["total_plates"] == 8
    assert 0.03 < res_wi["reject_top_level"] < 0.08
    assert 0.03 < res_wi["reject_reml_lmm"] < 0.08
    assert res_wi["reject_plate_level"] > 0.10

    # Unpaired top: total_plates == 2 * K * P; strong naive well inflation; top & reml calibrated
    res_unp = simulate_nested_power_cell(
        n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_top=0.45, var_mid=0.15, var_resid=0.40,
        effect_sd=0.0, design="unpaired_top", n_sims=2000, alpha=0.05, seed=101,
    )
    assert res_unp["total_plates"] == 16
    assert res_unp["reject_naive_well"] > 0.35
    assert 0.03 < res_unp["reject_top_level"] < 0.08
    assert 0.03 < res_unp["reject_reml_lmm"] < 0.08


def test_clopper_pearson_wilson_and_half_up_rounding():
    """Verify exact Clopper-Pearson & Wilson bounds and standard round-half-up (N=5, 90% -> 5/5)."""
    lo3, hi3 = clopper_pearson_ci(3, 3, alpha=0.05)
    assert np.isclose(lo3, 0.2924, atol=1e-3)
    assert hi3 == 1.0

    lo10, hi10 = clopper_pearson_ci(10, 10, alpha=0.05)
    assert np.isclose(lo10, 0.6915, atol=1e-3)
    assert hi10 == 1.0

    w_lo, w_hi = wilson_ci(27, 30, alpha=0.05)
    assert 0.73 < w_lo < 0.76
    assert 0.95 < w_hi < 0.98
    assert w_lo > clopper_pearson_ci(27, 30)[0]

    tbl = build_reference_panel_ci_table(panel_sizes=(3, 5, 10), rates=(0.80, 0.90))
    assert len(tbl) == 6
    # Half-up rounding: 0.90 * 5 = 4.5 -> 5 (matches JS Math.round, no 80% dip!)
    row_5_90 = tbl[(tbl["n_compounds"] == 5) & np.isclose(tbl["target_rate"], 0.90)].iloc[0]
    assert int(row_5_90["k_correct"]) == 5
    assert np.isclose(row_5_90["observed_rate"], 1.0)


def test_multisite_4level_calibration_and_donor_pooled_inflation():
    """Verify 4-level multi-site simulation calibrates site-level & REML inference and exposes donor-pooled inflation."""
    # Within-plate multi-site with strong inter-lab x drug heterogeneity (var_site_x_trt = 0.25)
    res_null = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=3, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457,
        effect_sd=0.0, design="within_plate", var_site_x_trt=0.25, var_top_x_trt=0.05,
        n_sims=2000, alpha=0.05, seed=701,
    )
    assert res_null["total_plates"] == 24
    assert res_null["total_top_units"] == 12
    # Pooling donors across sites while ignoring var_site_x_trt severely inflates Type-I error!
    assert res_null["reject_donor_pooled"] > 0.20
    # Site-level paired test & 4-level REML LMM stay calibrated near 0.05
    assert 0.03 < res_null["reject_site_level"] < 0.075
    assert 0.03 < res_null["reject_reml_lmm"] < 0.085

    # Unpaired sites: total_plates == 2 * L * K * P; site-level stays calibrated while donor-pooled & naive inflate
    res_unp = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=3, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_site=0.25, var_top=0.15, var_mid=0.25, var_resid=0.35,
        effect_sd=0.0, design="unpaired_site", var_site_x_trt=0.10, var_top_x_trt=0.05,
        n_sims=2000, alpha=0.05, seed=702,
    )
    assert res_unp["total_plates"] == 48
    assert res_unp["reject_naive_well"] > 0.45
    assert res_unp["reject_donor_pooled"] > 0.12
    assert 0.025 < res_unp["reject_site_level"] < 0.075
    assert 0.03 < res_unp["reject_reml_lmm"] < 0.085


def test_multisite_unbalanced_calibration_and_precision_gain():
    """Verify unbalanced 4-level multi-site designs calibrate site/REML-HKSJ inference,
    quantify amplified donor-pooled Type-I inflation, and boost power via precision weighting.
    """
    K_unbal = [1, 2, 4, 9]
    P_unbal = [1, 1, 2, 4]

    # Null calibration on between-plate unbalanced schedule: total_plates = 2*(1*1+2*1+4*2+9*4) = 94
    res_bw_null = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=K_unbal, n_mid_per_top=P_unbal, n_wells_per_cond_per_mid=6,
        var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457,
        effect_sd=0.0, design="between_plate", var_site_x_trt=0.05, var_top_x_trt=0.05,
        n_sims=2000, alpha=0.05, seed=710,
    )
    assert res_bw_null["is_balanced"] is False
    assert res_bw_null["total_top_units"] == 16
    assert res_bw_null["total_plates"] == 94
    assert res_bw_null["total_wells_per_cond"] == 47 * 6
    assert res_bw_null["reject_site_level"] <= 0.06
    assert res_bw_null["reject_reml_lmm"] <= 0.06
    assert res_bw_null["reject_donor_pooled"] > 0.08

    # Alternative (d=1.0): precision-weighted REML/HKSJ substantially outperforms unweighted lab means
    res_bw_alt = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=K_unbal, n_mid_per_top=P_unbal, n_wells_per_cond_per_mid=6,
        var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457,
        effect_sd=1.0, design="between_plate", var_site_x_trt=0.05, var_top_x_trt=0.05,
        n_sims=2000, alpha=0.05, seed=711,
    )
    assert res_bw_alt["reject_reml_lmm"] > res_bw_alt["reject_site_level"] + 0.12

    # Unbalanced within-plate with strong site x trt heterogeneity -> extreme donor-pooled inflation (>30%)
    res_wi_null = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=K_unbal, n_mid_per_top=[1, 2, 2, 3], n_wells_per_cond_per_mid=6,
        var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457,
        effect_sd=0.0, design="within_plate", var_site_x_trt=0.15, var_top_x_trt=0.05,
        n_sims=2000, alpha=0.05, seed=712,
    )
    assert res_wi_null["total_plates"] == 1 + 4 + 8 + 27
    assert res_wi_null["reject_donor_pooled"] > 0.30
    assert res_wi_null["reject_site_level"] <= 0.065
    assert res_wi_null["reject_reml_lmm"] <= 0.07

    # Unbalanced unpaired_site: calibrated site & REML-HKSJ inference, severe donor-pooled inflation
    res_unp_null = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=K_unbal, n_mid_per_top=[1, 2, 2, 3], n_wells_per_cond_per_mid=6,
        var_site=0.25, var_top=0.15, var_mid=0.25, var_resid=0.35,
        effect_sd=0.0, design="unpaired_site", var_site_x_trt=0.10, var_top_x_trt=0.05,
        n_sims=2000, alpha=0.05, seed=713,
    )
    assert res_unp_null["total_plates"] == 2 * (1 + 4 + 8 + 27)
    assert res_unp_null["reject_site_level"] <= 0.065
    assert res_unp_null["reject_reml_lmm"] <= 0.07
    assert res_unp_null["reject_donor_pooled"] > 0.25

    # Input validation
    with pytest.raises(ValueError, match="length"):
        simulate_multisite_power_cell(4, [1, 2, 3], 2, 6, 0.1, 0.1, 0.4, 0.4, 0.0)
    with pytest.raises(ValueError, match=">= 1"):
        simulate_multisite_power_cell(3, [1, 0, 2], 2, 6, 0.1, 0.1, 0.4, 0.4, 0.0)


def test_woodbury_reml_fisher_satterthwaite_and_singularity_exact_vs_dense():
    """Verify Woodbury O(q^3) fixed-effect covariance, REML Fisher Information, and
    Satterthwaite df match dense textbook formulas to <1e-12 and closed-form cluster-RCT ANOVA.
    """
    rng = np.random.default_rng(77)
    u_d = rng.normal(0, 1.2, size=8)
    u_p = rng.normal(0, 0.7, size=6)
    rows = []
    for d in range(8):
        for p_off in range(3):
            pl = (d + p_off) % 6
            trt = d % 2
            for _ in range(5):
                x = rng.normal()
                rows.append({
                    "d": f"D{d}",
                    "p": f"P{pl}",
                    "trt": trt,
                    "x": x,
                    "y": 1.5 + 0.8 * trt + 0.2 * x + u_d[d] + u_p[pl] + rng.normal(0, 1.0),
                })
    df = pd.DataFrame(rows)
    res = fit_reml_variance_components(df, "y", ["trt", "x"], ["d", "p"])
    assert res.converged
    assert res.fixed_effect_cov is not None
    assert res.reml_fisher_info is not None

    # Exact dense textbook verification
    X = np.column_stack([np.ones(len(df)), df["trt"].to_numpy(float), df["x"].to_numpy(float)])
    Z1 = pd.get_dummies(df["d"], dtype=float).to_numpy()
    Z2 = pd.get_dummies(df["p"], dtype=float).to_numpy()
    Vs = [Z1 @ Z1.T, Z2 @ Z2.T, np.eye(len(df))]
    V = res.variances["d"] * Vs[0] + res.variances["p"] * Vs[1] + res.variances["residual"] * Vs[2]
    Vinv = sla.inv(V)
    Phi_dense = sla.inv(X.T @ Vinv @ X)
    P = Vinv - Vinv @ X @ Phi_dense @ X.T @ Vinv
    I_dense = np.array([[0.5 * np.trace(P @ Vi @ P @ Vj) for Vj in Vs] for Vi in Vs])

    assert np.allclose(res.fixed_effect_cov, Phi_dense, atol=1e-12)
    assert np.allclose(res.reml_fisher_info, I_dense, atol=1e-11)

    summ = res.fixed_effects_summary()
    assert list(summ.columns) == ["term", "estimate", "se", "df_satterthwaite", "t_value", "p_value", "ci95_low", "ci95_high"]
    assert len(summ) == 3
    assert (summ["se"] > 0).all()
    assert (summ["df_satterthwaite"] >= 1.0).all()

    # Balanced 5-vs-5 cluster-randomized trial -> exact Satterthwaite df for trt == 8.0!
    u_c = rng.normal(0, 1.5, size=10)
    df_rct = pd.DataFrame([
        {"cluster": f"C{c}", "trt": int(c >= 5), "y": float(c >= 5) + u_c[c] + rng.normal(0, 0.5)}
        for c in range(10) for _ in range(8)
    ])
    res_rct = fit_reml_variance_components(df_rct, "y", ["trt"], ["cluster"])
    assert np.isclose(res_rct.fixed_effect_df["trt_1"], 8.0, atol=1e-6)

    # Pure white noise -> singular boundary VC flagged cleanly
    df_zero = pd.DataFrame({"g": np.repeat(np.arange(10), 10), "y": rng.normal(size=100)})
    res_zero = fit_reml_variance_components(df_zero, "y", [], ["g"])
    assert res_zero.converged
    if res_zero.variances["g"] <= 1e-10 * res_zero.total_var:
        assert res_zero.is_singular is True
        assert "g" in res_zero.boundary_zero_vcs


def test_woodbury_reml_scales_fast_on_large_crossed_design():
    """Woodbury O(q^3) REML must solve a 3,000-row fully crossed 2-VC model in < 1.5 s."""
    rng = np.random.default_rng(12)
    df = pd.DataFrame({
        "d": rng.integers(0, 30, size=3000),
        "p": rng.integers(0, 80, size=3000),
        "y": rng.normal(size=3000),
    })
    t0 = time.perf_counter()
    res = fit_reml_variance_components(df, "y", [], ["d", "p"])
    elapsed = time.perf_counter() - t0
    assert res.converged
    assert elapsed < 1.5


def test_dunnett_critical_value_and_realistic_asymmetric_dropout_power():
    """Verify exact Dunnett critical values against scipy.stats.dunnett and realistic MEA layout monotonicity."""
    for D, nv, nt in [(3, 6, 6), (5, 8, 3), (6, 12, 4)]:
        df_d = nv + D * nt - (D + 1)
        rho = nt / (nv + nt)
        crit = dunnett_critical_value(D, df_d, rho=rho, alpha=0.05)
        ctrl = np.zeros(nv)
        ctrl[0] = np.sqrt((nv - 1) / 2.0)
        ctrl[1] = -ctrl[0]
        se = np.sqrt(1.0 / nv + 1.0 / nt)
        trts = []
        for i in range(D):
            g = np.zeros(nt)
            g[0] = np.sqrt((nt - 1) / 2.0)
            g[1] = -g[0]
            if i == 0:
                g = g + crit * se
            trts.append(g)
        p_scipy = float(stats.dunnett(*trts, control=ctrl).pvalue[0])
        assert abs(p_scipy - 0.05) < 5e-4

    # Realistic 48-well layout: 8 DMSO vs 3 drug wells, 5 doses, 10% dropout
    r_base = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.05,
        effect_sd=0.8, design="within_plate", n_doses=1, well_dropout_rate=0.0, n_sims=2000, seed=401,
    )
    r_dunnett = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.05,
        effect_sd=0.8, design="within_plate", n_doses=5, well_dropout_rate=0.15, n_sims=2000, seed=401,
    )
    assert r_base["total_wells_veh"] == 6 * 2 * 8
    assert r_base["total_wells_per_cond"] == 6 * 2 * 3
    # Multi-dose Dunnett + 15% QC dropout strictly reduces single-dose power vs unadjusted 0% dropout
    assert r_dunnett["reject_top_level"] < r_base["reject_top_level"]
    assert r_dunnett["dunnett_crit"] > stats.t.ppf(0.975, 5)


def test_kenward_roger_exact_vs_dense_and_nesting_syntax_guard():
    """Verify exact O(q^3) Kenward-Roger covariance inflation matches dense textbook formula
    to <1e-12 on an unbalanced crossed design, singular-fit warning fires in fixed_effects_summary(),
    explicit 'parent/child' nesting syntax works identically to concatenated IDs, and un-nested
    'well' triggers a UserWarning.
    """
    rng = np.random.default_rng(77)
    u_d = rng.normal(0, 1.2, size=6)
    u_p = rng.normal(0, 0.8, size=5)
    rows = []
    for d in range(6):
        for p_off in range(1 + (d % 3)):
            pl = (d + p_off) % 5
            trt = d % 2
            n_w = 2 + ((d + pl) % 5)
            for _ in range(n_w):
                x = rng.normal()
                rows.append({
                    "d": f"D{d}", "p": f"P{pl}", "trt": trt, "x": x,
                    "y": 1.0 + 0.8 * trt + 0.3 * x + u_d[d] + u_p[pl] + rng.normal(0, 1.0),
                })
    df = pd.DataFrame(rows)
    res = fit_reml_variance_components(df, "y", ["trt", "x"], ["d", "p"])
    assert res.fixed_effect_cov_kr is not None

    # Dense Kenward-Roger textbook verification
    X = np.column_stack([np.ones(len(df)), df["trt"].to_numpy(float), df["x"].to_numpy(float)])
    Z1 = pd.get_dummies(df["d"], dtype=float).to_numpy()
    Z2 = pd.get_dummies(df["p"], dtype=float).to_numpy()
    Vs = [Z1 @ Z1.T, Z2 @ Z2.T, np.eye(len(df))]
    V = res.variances["d"] * Vs[0] + res.variances["p"] * Vs[1] + res.variances["residual"] * Vs[2]
    Vinv = sla.inv(V)
    Phi = sla.inv(X.T @ Vinv @ X)
    P = Vinv - Vinv @ X @ Phi @ X.T @ Vinv
    I_dense = np.array([[0.5 * np.trace(P @ Vi @ P @ Vj) for Vj in Vs] for Vi in Vs])
    W_dense = sla.inv(I_dense)
    P_mats = [X.T @ Vinv @ Vi @ Vinv @ X for Vi in Vs]
    Q_mats = [[X.T @ Vinv @ Vi @ Vinv @ Vj @ Vinv @ X for Vj in Vs] for Vi in Vs]
    inner = np.zeros_like(Phi)
    for r in range(3):
        for s in range(3):
            inner += W_dense[r, s] * (Q_mats[r][s] - P_mats[r] @ Phi @ P_mats[s])
    Phi_kr_dense = Phi + 2.0 * (Phi @ inner @ Phi)

    assert np.allclose(res.fixed_effect_cov_kr, Phi_kr_dense, atol=1e-11)
    summ_satt = res.fixed_effects_summary(method="satterthwaite", warn_singular=False)
    summ_kr = res.fixed_effects_summary(method="kenward_roger", warn_singular=False)
    assert (summ_kr["se"] >= summ_satt["se"] - 1e-12).all()
    assert (summ_kr["se"] > summ_satt["se"]).any()

    # Singular fit emits UserWarning in fixed_effects_summary()
    df_sing = pd.DataFrame({
        "cluster": np.repeat([f"C{c}" for c in range(6)], 10),
        "trt": np.repeat([0, 0, 0, 1, 1, 1], 10),
        "y": rng.normal(size=60),
    })
    fit_sing = fit_reml_variance_components(df_sing, "y", ["trt"], ["cluster"])
    if fit_sing.is_singular:
        with pytest.warns(UserWarning, match="Singular REML fit"):
            fit_sing.fixed_effects_summary()

    # Explicit 'plate/well' nesting syntax matches manual concatenation to <1e-12; raw 'well' warns
    u_pl = rng.normal(0, 1.0, size=8)
    w_rows = []
    for pl in range(8):
        for w in ["A1", "A2", "A3", "A4"]:
            u_w = rng.normal(0, 1.0)
            for _ in range(3):
                w_rows.append({"plate": f"P{pl}", "well": w, "well_uid": f"P{pl}__{w}", "y": u_pl[pl] + u_w + rng.normal(0, 0.3)})
    df_w = pd.DataFrame(w_rows)
    fit_slash = fit_reml_variance_components(df_w, "y", [], ["plate", "plate/well"])
    fit_uid = fit_reml_variance_components(df_w, "y", [], ["plate", "well_uid"])
    assert fit_slash.group_counts["plate/well"] == 32
    assert np.isclose(fit_slash.variances["plate/well"], fit_uid.variances["well_uid"], atol=1e-12)
    assert np.isclose(fit_slash.reml_loglik, fit_uid.reml_loglik, atol=1e-12)
    with pytest.warns(UserWarning, match="plate/well"):
        fit_reml_variance_components(df_w, "y", [], ["plate", "well"])


def test_multidose_dunnett_true_disjunctive_fwer_and_no_nan_reml_fallbacks():
    """Regression tests for P0.2 (no silent NaN in reject_reml_lmm under dropout/K=1 + n_doses>1)
    and P0.3 (true D-arm simulation: global null FWER calibration + disjunctive dose-response power).
    """
    # P0.2: reject_reml_lmm must NEVER silently return NaN when p_reml is valid
    r_unp = simulate_nested_power_cell(
        n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.3, var_mid=0.2, var_resid=0.5, effect_sd=1.0,
        design="unpaired_top", n_doses=5, well_dropout_rate=0.10, n_sims=600, seed=11,
    )
    assert np.isfinite(r_unp["reject_reml_lmm"]) and 0.0 <= r_unp["reject_reml_lmm"] <= 1.0
    assert np.isfinite(r_unp["reject_any_dose_reml_lmm"])

    r_ms_drop = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=3, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_site=0.15, var_top=0.02, var_mid=0.5, var_resid=0.45, effect_sd=1.0,
        design="within_plate", var_site_x_trt=0.15, n_doses=5, well_dropout_rate=0.10, n_sims=600, seed=12,
    )
    assert np.isfinite(r_ms_drop["reject_reml_lmm"]) and 0.0 <= r_ms_drop["reject_reml_lmm"] <= 1.0
    assert np.isfinite(r_ms_drop["reject_any_dose_site_level"])

    r_ms_k1 = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=1, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_site=0.15, var_top=0.02, var_mid=0.5, var_resid=0.45, effect_sd=1.0,
        design="within_plate", var_site_x_trt=0.15, n_doses=5, well_dropout_rate=0.0, n_sims=600, seed=13,
    )
    assert np.isfinite(r_ms_k1["reject_reml_lmm"])

    # P0.3: Global null FWER calibration across 5 doses sharing vehicle wells (small K=3 & K=6!)
    for K_chk in (3, 6):
        r_null5 = simulate_nested_power_cell(
            n_top=K_chk, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
            var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.10,
            effect_sd=0.0, design="within_plate", n_doses=5, n_sims=3000, alpha=0.05, seed=14 + K_chk,
        )
        assert 0.03 <= r_null5["reject_any_dose_top_level"] <= 0.07
        assert 0.03 <= r_null5["reject_pooled_dunnett_any_dose"] <= 0.07
        assert r_null5["reject_unpooled_bonf_any_dose"] <= 0.06
        assert r_null5["reject_top_level"] < 0.025  # per-arm error << global FWER

    # Dose-response vector: disjunctive power >= single max-dose power & matches exact Gauss-Hermite
    r_dr = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.05,
        effect_sd=[0.0, 0.2, 0.5, 0.8, 1.0], design="within_plate", n_doses=5, n_sims=2000, seed=15,
    )
    assert r_dr["reject_any_dose_top_level"] >= r_dr["reject_top_level"] - 1e-12
    assert np.isclose(r_dr["reject_pooled_dunnett_any_dose"], r_dr["reject_any_dose_top_level"], atol=1e-12)
    se_dr = np.sqrt((0.05 + 0.457 * (1.0 / 3.0 + 1.0 / 8.0) / 2.0) / 6.0)
    ncps = [e / se_dr for e in [0.0, 0.2, 0.5, 0.8, 1.0]]
    p_exact_disj = dunnett_disjunctive_power(ncps, r_dr["dunnett_df_pooled"], rho=r_dr["dunnett_rho"], alpha=0.05)
    assert abs(p_exact_disj - r_dr["reject_any_dose_top_level"]) < 0.03

    # Exact physical plate accounting for multi-dose between_plate / unpaired_top / multisite
    r_bp5 = simulate_nested_power_cell(
        n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, effect_sd=1.0,
        design="between_plate", n_doses=5, n_sims=200, seed=16,
    )
    assert r_bp5["total_plates"] == 6 * 4 * 2
    assert r_dr["total_plates"] == 6 * 2
    assert r_dr["wells_per_plate"] == 8 + 5 * 3

    r_ms_bp5 = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=3, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457, effect_sd=1.0,
        design="between_plate", var_site_x_trt=0.05, n_doses=5, n_sims=200, seed=17,
    )
    assert r_ms_bp5["total_plates"] == 6 * 4 * 3 * 2

    # Correlated donor x drug across doses increases rho and stays null-calibrated
    r_corr0 = simulate_nested_power_cell(
        n_top=5, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.20,
        effect_sd=0.0, design="within_plate", n_doses=5, dose_interaction_corr=0.0, n_sims=2500, seed=18,
    )
    r_corr8 = simulate_nested_power_cell(
        n_top=5, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.20,
        effect_sd=0.0, design="within_plate", n_doses=5, dose_interaction_corr=0.8, n_sims=2500, seed=18,
    )
    assert r_corr8["dunnett_rho"] > r_corr0["dunnett_rho"] + 0.30
    assert 0.03 <= r_corr8["reject_any_dose_top_level"] <= 0.07


def test_dropout_safe_reml_and_hksj_no_power_cliff():
    """Verify small well QC dropout (2%) does NOT silently collapse precision-weighted HKSJ/REML
    power down to unweighted site-level power on unbalanced multi-site designs.
    """
    r_alt = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 1, 2, 4],
        n_wells_per_cond_per_mid=6, var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457,
        effect_sd=1.0, design="between_plate", var_site_x_trt=0.05, var_top_x_trt=0.05,
        well_dropout_rate=0.02, n_sims=2000, seed=42,
    )
    assert r_alt["reject_reml_lmm"] > r_alt["reject_site_level"] + 0.12

    r_null = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 1, 2, 4],
        n_wells_per_cond_per_mid=6, var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457,
        effect_sd=0.0, design="between_plate", var_site_x_trt=0.05, var_top_x_trt=0.05,
        well_dropout_rate=0.05, n_sims=2000, seed=43,
    )
    assert r_null["reject_reml_lmm"] <= 0.065


def test_multidf_kenward_roger_satterthwaite_contrasts_anova_and_interactions():
    """Verify multi-df Kenward-Roger (1997) scaled F-test, Fai & Cornelius Satterthwaite F-test,
    Type-III omnibus ANOVA, and 'a*b' fixed-effect interactions match dense textbook equations to <1e-11.
    """
    rng = np.random.default_rng(2026)
    u_d = rng.normal(0, 1.1, size=8)
    u_p = rng.normal(0, 0.7, size=6)
    rows = []
    for d in range(8):
        for p_off in range(1 + (d % 3)):
            pl = (d + p_off) % 6
            n_w = 2 + ((d + pl) % 3)
            for w_i in range(n_w):
                dose = ["veh", "low", "mid", "high"][(d + p_off + w_i) % 4]
                age = ["D14", "D28"][(pl + w_i // 2) % 2]
                eff = {"veh": 0.0, "low": 0.2, "mid": 0.8, "high": 1.5}[dose]
                eff += (0.5 if (dose == "high" and age == "D28") else 0.0)
                rows.append({
                    "donor": f"D{d}",
                    "plate": f"P{pl}",
                    "dose": dose,
                    "age": age,
                    "y": 1.0 + eff + u_d[d] + u_p[pl] + rng.normal(0, 0.8),
                })
    df = pd.DataFrame(rows)

    fit = fit_reml_variance_components(df, "y", ["dose*age"], ["donor", "plate"])
    assert fit.converged
    anova_kr = fit.anova(method="kenward_roger", warn_singular=False)
    anova_sw = fit.anova(method="satterthwaite", warn_singular=False)
    assert list(anova_kr["term"]) == ["dose", "age", "dose:age"]
    assert list(anova_kr["num_df"]) == [3, 1, 3]
    assert (anova_kr["den_df"] >= 1.0).all()
    assert (anova_sw["den_df"] >= 1.0).all()

    # 1-df contrast must match fixed_effects_summary exactly (F == t^2, lambda == 1)
    summ_kr = fit.fixed_effects_summary(method="kenward_roger", warn_singular=False)
    age_row = summ_kr[summ_kr["term"] == "age_D28"].iloc[0]
    c_age = fit.contrast({"age_D28": 1.0}, method="kenward_roger", warn_singular=False)
    assert np.isclose(c_age["f_value"], age_row["t_value"] ** 2, rtol=1e-10, atol=1e-10)
    assert np.isclose(c_age["den_df"], age_row["df_satterthwaite"], rtol=1e-10)
    assert np.isclose(c_age["scale_factor"], 1.0, atol=1e-12)
    assert np.isclose(c_age["p_value"], age_row["p_value"], rtol=1e-10)

    # Multi-df (l=3) dose omnibus contrast verified directly against dense Kenward-Roger (1997) eqs 3-6
    y_vec, struct = _build_block_structure(df, "y", ["dose*age"], ["donor", "plate"])
    X = struct.X_full
    Z1 = pd.get_dummies(df["donor"], dtype=float).to_numpy()
    Z2 = pd.get_dummies(df["plate"], dtype=float).to_numpy()
    Vs = [Z1 @ Z1.T, Z2 @ Z2.T, np.eye(len(df))]
    V = fit.variances["donor"] * Vs[0] + fit.variances["plate"] * Vs[1] + fit.variances["residual"] * Vs[2]
    Vinv = sla.inv(V)
    Phi = sla.inv(X.T @ Vinv @ X)
    P = Vinv - Vinv @ X @ Phi @ X.T @ Vinv
    I_dense = np.array([[0.5 * np.trace(P @ Vi @ P @ Vj) for Vj in Vs] for Vi in Vs])
    W = sla.inv(I_dense)
    dPhis = [Phi @ (X.T @ Vinv @ Vi @ Vinv @ X) @ Phi for Vi in Vs]

    dose_idxs = fit._term_col_indices["dose"]
    L = np.zeros((3, X.shape[1]), dtype=float)
    for ri, cj in enumerate(dose_idxs):
        L[ri, cj] = 1.0
    Theta = L.T @ sla.inv(L @ Phi @ L.T) @ L
    Ms = [Theta @ dP for dP in dPhis]
    trM = np.array([np.trace(M) for M in Ms])
    A1 = float(trM @ W @ trM)
    A2 = float(sum(W[i, j] * np.trace(Ms[i] @ Ms[j]) for i in range(3) for j in range(3)))
    l = 3.0
    B = (A1 + 6 * A2) / (2 * l)
    g = ((l + 1) * A1 - (l + 4) * A2) / ((l + 2) * A2)
    c1, c2, c3 = g / (3 * l + 2 * (1 - g)), (l - g) / (3 * l + 2 * (1 - g)), (l + 2 - g) / (3 * l + 2 * (1 - g))
    E_s = 1.0 / (1.0 - A2 / l)
    V_s = (2.0 / l) * (1 + c1 * B) / (((1 - c2 * B) ** 2) * (1 - c3 * B))
    rho_kr = V_s / (2 * E_s * E_s)
    m_kr = 4.0 + (l + 2.0) / (l * rho_kr - 1.0)
    lam_kr = m_kr / (E_s * (m_kr - 2.0))

    c_dose = fit.contrast(L, method="kenward_roger", warn_singular=False)
    assert np.isclose(c_dose["den_df"], m_kr, rtol=1e-10, atol=1e-10)
    assert np.isclose(c_dose["scale_factor"], lam_kr, rtol=1e-10, atol=1e-10)

    # OLS (vc_cols=[]) omnibus ANOVA must recover exact df = n - p
    fit_ols = fit_reml_variance_components(df, "y", ["dose"], [])
    an_ols = fit_ols.anova(method="kenward_roger", warn_singular=False)
    assert np.isclose(an_ols.loc[0, "den_df"], len(df) - 4, atol=1e-10)
    assert np.isclose(an_ols.loc[0, "scale_factor"], 1.0, atol=1e-12)


def test_type3_anova_marginal_invariance_under_interactions_and_unbalanced_cells():
    """Verify fit.anova() computes TRUE Type-III marginal effects (matching SAS PROC MIXED /
    lmerTest::anova(type=3)), invariant to factor relabeling and unbalanced cell counts, across
    2x2, 3x2, and categorical-by-continuous interactions.
    """
    rng = np.random.default_rng(42)

    # 1. Unbalanced 2x2 crossover: trt=B has 0 effect at 'old' (ref) and +4.0 at 'young'
    # True Type-III marginal effect of trt = +2.0 (huge!), whereas naive simple effect at 'old' is ~0.
    rows = []
    for d in range(8):
        ud = rng.normal(0, 0.5)
        for trt in ["A", "B"]:
            for age in ["old", "young"]:
                eff = 4.0 if (trt == "B" and age == "young") else 0.0
                n_rep = 3 + ((d + (trt == "B") + 2 * (age == "young")) % 3)
                for _ in range(n_rep):
                    rows.append({"donor": f"D{d}", "trt": trt, "age": age, "y": ud + eff + rng.normal(0, 0.3)})
    df_2x2 = pd.DataFrame(rows)
    fit_2x2 = fit_reml_variance_components(df_2x2, "y", ["trt*age"], ["donor"])
    an_2x2 = fit_2x2.anova(method="kenward_roger", warn_singular=False)

    # Must match exact manual Type-III marginal contrast: beta_trt_B + 0.5 * beta_{trt_B:age_young}
    c_manual = fit_2x2.contrast({"trt_B": 1.0, "trt_B:age_young": 0.5}, method="kenward_roger", warn_singular=False)
    trt_row = an_2x2[an_2x2["term"] == "trt"].iloc[0]
    assert np.isclose(trt_row["f_value"], c_manual["f_value"], rtol=1e-10, atol=1e-10)
    assert np.isclose(trt_row["den_df"], c_manual["den_df"], rtol=1e-10)
    assert np.isclose(trt_row["p_value"], c_manual["p_value"], rtol=1e-10)
    assert trt_row["f_value"] > 500.0  # definitely NOT the ~0 simple effect at age=='old'!

    # Relabeling factor levels MUST leave the ENTIRE Type-III ANOVA table strictly invariant!
    df_relabel = df_2x2.copy()
    df_relabel["age"] = df_relabel["age"].replace({"old": "z_old"})
    df_relabel["trt"] = df_relabel["trt"].replace({"A": "z_A"})
    fit_rel = fit_reml_variance_components(df_relabel, "y", ["trt*age"], ["donor"])
    an_rel = fit_rel.anova(method="kenward_roger", warn_singular=False)
    for col in ("num_df", "den_df", "f_value", "scale_factor", "p_value"):
        assert np.allclose(an_2x2[col].to_numpy(float), an_rel[col].to_numpy(float), rtol=1e-7, atol=1e-7)

    # 2. Unbalanced 3x2 interaction (dose x age): invariant to reference_levels
    rows_3x2 = []
    for d in range(8):
        ud = rng.normal(0, 0.7)
        for dose in ["veh", "low", "high"]:
            for age in ["D14", "D28"]:
                eff = {"veh": 0.0, "low": 0.3, "high": 1.8}[dose] + (1.2 if (dose == "high" and age == "D28") else 0.0)
                n_rep = 2 + ((d + len(dose) + (age == "D28")) % 3)
                for _ in range(n_rep):
                    rows_3x2.append({"donor": f"D{d}", "dose": dose, "age": age, "y": ud + eff + rng.normal(0, 0.4)})
    df_3x2 = pd.DataFrame(rows_3x2)
    fit_a = fit_reml_variance_components(df_3x2, "y", ["dose*age"], ["donor"], reference_levels={"dose": "veh", "age": "D14"})
    fit_b = fit_reml_variance_components(df_3x2, "y", ["dose*age"], ["donor"], reference_levels={"dose": "high", "age": "D28"})
    an_a = fit_a.anova(method="kenward_roger", warn_singular=False)
    an_b = fit_b.anova(method="kenward_roger", warn_singular=False)
    for col in ("num_df", "den_df", "f_value", "scale_factor", "p_value"):
        assert np.allclose(an_a[col].to_numpy(float), an_b[col].to_numpy(float), rtol=1e-7, atol=1e-7)

    # 3. Categorical x Continuous interaction: continuous slope tests exact average slope across trt levels
    rows_cc = []
    for d in range(6):
        ud = rng.normal(0, 0.5)
        for trt in ["A", "B"]:
            for _ in range(15):
                x = rng.normal()
                # Slope = 0 in A, +2.0 in B -> Type-III average slope = +1.0
                slope = 2.0 if trt == "B" else 0.0
                rows_cc.append({"donor": f"D{d}", "trt": trt, "x": x, "y": ud + slope * x + rng.normal(0, 0.25)})
    df_cc = pd.DataFrame(rows_cc)
    fit_cc = fit_reml_variance_components(df_cc, "y", ["trt*x"], ["donor"])
    an_cc = fit_cc.anova(method="kenward_roger", warn_singular=False)
    c_avg_slope = fit_cc.contrast({"x": 1.0, "trt_B:x": 0.5}, method="kenward_roger", warn_singular=False)
    x_row = an_cc[an_cc["term"] == "x"].iloc[0]
    assert np.isclose(x_row["f_value"], c_avg_slope["f_value"], rtol=1e-10, atol=1e-10)
    assert np.isclose(x_row["p_value"], c_avg_slope["p_value"], rtol=1e-10)


def test_kenward_roger_small_df_exact_below_four_and_multidf_pole_guard():
    """Verify Kenward-Roger 1-df contrast() & anova() match exact closed-form df = K - 2
    even at K = 4 (df = 2) and K = 5 (df = 3), and multi-df KR handles the m <= 4 pole cleanly
    without jumping upward to 4.0 or collapsing to 1.0.
    """
    rng = np.random.default_rng(7)
    for n_clusters in (4, 5, 6, 7, 8):
        rows = []
        for c in range(n_clusters):
            uc = rng.normal(0, 2.0)
            trt = int(c >= n_clusters // 2)
            for _ in range(6):
                rows.append({"cluster": f"C{c}", "trt": trt, "y": uc + 1.5 * trt + rng.normal(0, 0.2)})
        df = pd.DataFrame(rows)
        fit = fit_reml_variance_components(df, "y", ["trt"], ["cluster"])
        expected_df = float(n_clusters - 2)
        c_kr = fit.contrast({"trt_1": 1.0}, method="kenward_roger", warn_singular=False)
        an_kr = fit.anova(method="kenward_roger", warn_singular=False)
        assert np.isclose(fit.fixed_effect_df["trt_1"], expected_df, atol=1e-5)
        assert np.isclose(c_kr["den_df"], expected_df, atol=1e-5)
        assert np.isclose(an_kr.loc[0, "den_df"], expected_df, atol=1e-5)
        assert np.isclose(c_kr["p_value"], fit.fixed_effect_p_kr["trt_1"], rtol=1e-10, atol=1e-10)
        assert np.isclose(c_kr["scale_factor"], 1.0, atol=1e-12)

    # Multi-df small-cluster case: 6 clusters across 3 balanced treatment arms -> exact df = 6 - 3 = 3.0!
    rows_3arm = []
    for c in range(6):
        uc = rng.normal(0, 2.5)
        arm = f"Arm{c // 2}"
        for _ in range(8):
            rows_3arm.append({"cluster": f"C{c}", "arm": arm, "y": uc + (c // 2) * 1.5 + rng.normal(0, 0.15)})
    df_3arm = pd.DataFrame(rows_3arm)
    fit_3arm = fit_reml_variance_components(df_3arm, "y", ["arm"], ["cluster"])
    an_3arm = fit_3arm.anova(method="kenward_roger", warn_singular=False)
    assert int(an_3arm.loc[0, "num_df"]) == 2
    assert np.isclose(an_3arm.loc[0, "den_df"], 3.0, atol=1e-3)


def test_numeric_categorical_sorting_and_explicit_reference_levels():
    """Numeric categorical fixed effects must sort numerically (dropping 6, not '15'),
    and explicit reference_levels must work cleanly through fit and bootstrap.
    """
    rng = np.random.default_rng(101)
    df_age = pd.DataFrame({
        "age_DPD": np.tile([6, 15, 22, 29, 37], 12),
        "plate": np.repeat([f"P{i}" for i in range(12)], 5),
        "y": rng.normal(size=60),
    })
    fit_age = fit_reml_variance_components(df_age, "y", ["age_DPD"], ["plate"])
    assert list(fit_age.fixed_effects.keys()) == [
        "Intercept", "age_DPD_15", "age_DPD_22", "age_DPD_29", "age_DPD_37"
    ]

    df_dose = pd.DataFrame({
        "dose": np.tile([0.0, 0.1, 1.0, 3.0, 10.0, 30.0], 10),
        "plate": np.repeat([f"P{i}" for i in range(10)], 6),
        "y": rng.normal(size=60),
    })
    fit_dose = fit_reml_variance_components(df_dose, "y", ["dose"], ["plate"])
    assert list(fit_dose.fixed_effects.keys()) == [
        "Intercept", "dose_0.1", "dose_1.0", "dose_3.0", "dose_10.0", "dose_30.0"
    ]

    df_trt = pd.DataFrame({
        "treatment": np.tile(["BIC", "DMSO", "PTX"], 12),
        "plate": np.repeat([f"P{i}" for i in range(12)], 3),
        "y": rng.normal(size=36),
    })
    fit_ref = fit_reml_variance_components(
        df_trt, "y", ["treatment"], ["plate"], reference_levels={"treatment": "DMSO"}
    )
    assert list(fit_ref.fixed_effects.keys()) == ["Intercept", "treatment_BIC", "treatment_PTX"]
    ci_ref = bootstrap_variance_components(
        df_trt, "y", ["treatment"], ["plate"], fit_ref, n_boot=10, seed=5,
        reference_levels={"treatment": "DMSO"},
    )
    assert "plate" in ci_ref and 0.0 <= ci_ref["plate"][0] <= ci_ref["plate"][1] <= 1.0
    with pytest.raises(ValueError, match="reference_level"):
        fit_reml_variance_components(df_trt, "y", ["treatment"], ["plate"], reference_levels={"treatment": "NOPE"})


def test_reml_singleton_vc_guard_scale_invariance_missing_cells_and_exact_blups():
    """Verify:
    1. Singleton random effects (n_levels == n_obs) raise ValueError (unidentifiable from residual).
    2. Exact scale invariance across 14 orders of magnitude (y * 1e-7 .. y * 1e+7).
    3. continuous_fixed_cols forces <=10-level numeric covariates to be modeled as linear slopes.
    4. drop_rank_deficient=True fits missing-cell interactions cleanly with warning & Type-III ANOVA.
    5. Exact O(q^3) BLUPs & conditional residuals match dense Henderson G Z^T V^-1 (y - X beta) to <1e-11.
    """
    rng = np.random.default_rng(2027)

    # 1. Singleton VC guard
    df_sing = pd.DataFrame({
        "plate": np.repeat([f"P{i}" for i in range(6)], 8),
        "well_uid": [f"W{i}" for i in range(48)],
        "trt": np.tile([0, 1], 24),
        "y": rng.normal(size=48),
    })
    with pytest.raises(ValueError, match="unidentifiable from residual error"):
        fit_reml_variance_components(df_sing, "y", ["trt"], ["plate", "well_uid"])

    # 2. Scale invariance across 1e-7 .. 1e+7 + exact dense BLUP parity on unbalanced crossed design
    u_d = rng.normal(0, 1.3, size=6)
    u_p = rng.normal(0, 0.7, size=5)
    rows = []
    for d in range(6):
        for p_off in range(1 + (d % 3)):
            pl = (d + p_off) % 5
            for w_i in range(2 + ((d + pl) % 4)):
                conc = [-2.0, -1.0, 0.0, 1.0, 2.0][(d + w_i) % 5]
                rows.append({
                    "donor": f"D{d}",
                    "plate": f"P{pl}",
                    "trt": "drug" if (d + w_i) % 2 else "veh",
                    "log_conc": conc,
                    "y": 1.2 + 0.6 * ((d + w_i) % 2) + 0.3 * conc + u_d[d] + u_p[pl] + rng.normal(0, 0.8),
                })
    df_base = pd.DataFrame(rows)
    fit_1 = fit_reml_variance_components(
        df_base, "y", ["trt", "log_conc"], ["donor", "plate"],
        continuous_fixed_cols=["log_conc"], reference_levels={"trt": "veh"},
    )
    assert list(fit_1.fixed_effects.keys()) == ["Intercept", "trt_drug", "log_conc"]

    # Dense Henderson BLUP verification: u_hat = G Z^T V^-1 (y - X beta)
    y_vec = df_base["y"].to_numpy(float)
    X_m = np.column_stack([
        np.ones(len(df_base)),
        (df_base["trt"] == "drug").to_numpy(float),
        df_base["log_conc"].to_numpy(float),
    ])
    Z_d = pd.get_dummies(df_base["donor"], dtype=float)
    Z_p = pd.get_dummies(df_base["plate"], dtype=float)
    V = (
        fit_1.variances["donor"] * (Z_d.to_numpy() @ Z_d.to_numpy().T)
        + fit_1.variances["plate"] * (Z_p.to_numpy() @ Z_p.to_numpy().T)
        + fit_1.variances["residual"] * np.eye(len(df_base))
    )
    beta_v = np.array([fit_1.fixed_effects[k] for k in ["Intercept", "trt_drug", "log_conc"]])
    w_dense = sla.solve(V, y_vec - X_m @ beta_v, assume_a="pos")
    u_d_dense = fit_1.variances["donor"] * (Z_d.to_numpy().T @ w_dense)
    u_p_dense = fit_1.variances["plate"] * (Z_p.to_numpy().T @ w_dense)
    for lbl, val in zip(Z_d.columns, u_d_dense):
        assert np.isclose(fit_1.blups["donor"][lbl], float(val), atol=1e-11)
    for lbl, val in zip(Z_p.columns, u_p_dense):
        assert np.isclose(fit_1.blups["plate"][lbl], float(val), atol=1e-11)
    resid_cond_dense = (y_vec - X_m @ beta_v) - (Z_d.to_numpy() @ u_d_dense + Z_p.to_numpy() @ u_p_dense)
    assert np.allclose(fit_1.residuals_conditional, resid_cond_dense, atol=1e-11)
    diag_df = fit_1.diagnostics()
    assert len(diag_df) == len(df_base)
    assert np.allclose(diag_df["fitted_conditional"] + diag_df["resid_conditional"], y_vec, atol=1e-12)

    # Scale invariance: multiply y by 1e-7 and 1e+7
    an_1 = fit_1.anova(method="kenward_roger", warn_singular=False)
    for scale in (1e-7, 1e7):
        df_sc = df_base.copy()
        df_sc["y"] = df_base["y"] * scale
        fit_sc = fit_reml_variance_components(
            df_sc, "y", ["trt", "log_conc"], ["donor", "plate"],
            continuous_fixed_cols=["log_conc"], reference_levels={"trt": "veh"},
        )
        assert fit_sc.converged
        assert np.isclose(fit_sc.variances["residual"], fit_1.variances["residual"] * (scale ** 2), rtol=1e-5)
        for k in fit_1.vc_names:
            assert np.isclose(fit_sc.iccs[k], fit_1.iccs[k], atol=1e-6)
        for nm in fit_1.fixed_effects:
            assert np.isclose(fit_sc.fixed_effect_t_kr[nm], fit_1.fixed_effect_t_kr[nm], rtol=1e-5)
            assert np.isclose(fit_sc.fixed_effect_df[nm], fit_1.fixed_effect_df[nm], rtol=1e-5)
            assert np.isclose(fit_sc.fixed_effect_p_kr[nm], fit_1.fixed_effect_p_kr[nm], rtol=1e-5)
        an_sc = fit_sc.anova(method="kenward_roger", warn_singular=False)
        assert np.allclose(an_sc["f_value"].to_numpy(float), an_1["f_value"].to_numpy(float), rtol=1e-5)
        assert np.allclose(an_sc["den_df"].to_numpy(float), an_1["den_df"].to_numpy(float), rtol=1e-5)

    # 4. Missing-cell 2x2 interaction with drop_rank_deficient=True
    df_mc = pd.DataFrame([
        {"donor": f"D{i % 6}", "a": a, "b": b, "y": (1.0 if a == "A1" else 0.0) + rng.normal(0, 0.5)}
        for i in range(24)
        for a, b in [("A0", "B0"), ("A0", "B1"), ("A1", "B0")]
    ])
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_reml_variance_components(df_mc, "y", ["a*b"], ["donor"])
    with pytest.warns(UserWarning, match="aliased"):
        fit_mc = fit_reml_variance_components(df_mc, "y", ["a*b"], ["donor"], drop_rank_deficient=True)
    assert fit_mc.converged
    assert fit_mc.dropped_fixed_cols == ["a_A1:b_B1"]
    an_mc = fit_mc.anova(method="kenward_roger", warn_singular=False)
    assert list(an_mc["term"]) == ["a", "b"]
    assert np.all(np.isfinite(an_mc["p_value"]))


def test_reml_rejects_unidentifiable_random_effects_and_invariance_on_missing_cell_anova():
    """Regression tests for:
    1. Rejecting 1-level VCs, VCs collinear with fixed effects, and duplicate VC partitions
       (which previously yielded flat REML likelihood and bogus 50% ICCs with converged=True).
    2. Exact reference-level invariance of estimable-subspace Type-III ANOVA on partially
       rank-deficient missing-cell interaction designs (e.g. 3x2 missing one cell).
    """
    rng = np.random.default_rng(2028)

    # 1a. 1-level random effect (single plate) -> ValueError (matches lme4::lmer)
    df_1pl = pd.DataFrame({
        "plate": ["P1"] * 20,
        "trt": ["veh"] * 10 + ["drug"] * 10,
        "y": rng.normal(size=20),
    })
    with pytest.raises(ValueError, match="at least 2 unique levels"):
        fit_reml_variance_components(df_1pl, "y", ["trt"], ["plate"])

    # 1b. Random effect collinear with fixed effect (donor in both fixed_cols and vc_cols) -> ValueError
    df_col = pd.DataFrame({
        "donor": np.repeat(["D0", "D1", "D2", "D3"], 10),
        "trt": np.tile(["veh", "drug"], 20),
        "y": rng.normal(size=40),
    })
    with pytest.raises(ValueError, match="completely collinear with fixed effects"):
        fit_reml_variance_components(df_col, "y", ["donor", "trt"], ["donor"])

    # 1c. Coarser random effect completely spanned by finer fixed factor (species spanned by donor) -> ValueError
    df_coarse = pd.DataFrame({
        "species": np.repeat(["Human", "Rat"], 20),
        "donor": np.repeat(["H1", "H2", "R1", "R2"], 10),
        "y": rng.normal(size=40),
    })
    with pytest.raises(ValueError, match="completely collinear with fixed effects"):
        fit_reml_variance_components(df_coarse, "y", ["donor"], ["species"])

    # 1d. Duplicate/identical random-effect partition -> ValueError
    df_dup = pd.DataFrame({
        "plate": np.repeat(["P0", "P1", "P2", "P3"], 8),
        "plate_alias": np.repeat(["X0", "X1", "X2", "X3"], 8),
        "y": rng.normal(size=32),
    })
    with pytest.raises(ValueError, match="exact same grouping partition"):
        fit_reml_variance_components(df_dup, "y", [], ["plate", "plate_alias"])

    # 2. Missing-cell 3x2 interaction (A2, B1 missing): estimable Type-III ANOVA MUST be strictly
    # invariant across ALL 6 (ref_a, ref_b) choices, with exact estimable df (a: 1/2, b: 0/1, a:b: 1/2)
    rows_3x2 = []
    for d in range(8):
        ud = rng.normal(0, 0.5)
        for a in ["A0", "A1", "A2"]:
            for b in ["B0", "B1"]:
                if a == "A2" and b == "B1":
                    continue
                eff = 2.0 if (a == "A1" and b == "B1") else (0.7 if a == "A1" else 0.0)
                for _ in range(4):
                    rows_3x2.append({"donor": f"D{d}", "a": a, "b": b, "y": ud + eff + rng.normal(0, 0.35)})
    df_3x2 = pd.DataFrame(rows_3x2)

    ref_tables = []
    for ra in ("A0", "A1", "A2"):
        for rb in ("B0", "B1"):
            with pytest.warns(UserWarning, match="aliased"):
                fit_r = fit_reml_variance_components(
                    df_3x2, "y", ["a*b"], ["donor"],
                    reference_levels={"a": ra, "b": rb},
                    drop_rank_deficient=True,
                )
            with pytest.warns(UserWarning, match="non-estimable"):
                an_r = fit_r.anova(method="kenward_roger", warn_singular=False)
            assert list(an_r["term"]) == ["a", "b", "a:b"]
            assert list(an_r["num_df"]) == [1, 0, 1]
            assert np.isnan(an_r.loc[an_r["term"] == "b", "f_value"].iloc[0])
            assert np.isnan(an_r.loc[an_r["term"] == "b", "p_value"].iloc[0])
            ref_tables.append(an_r)

    base_an = ref_tables[0]
    for other_an in ref_tables[1:]:
        for term in ("a", "a:b"):
            r0 = base_an[base_an["term"] == term].iloc[0]
            r1 = other_an[other_an["term"] == term].iloc[0]
            assert np.isclose(r0["f_value"], r1["f_value"], rtol=1e-7, atol=1e-7)
            assert np.isclose(r0["den_df"], r1["den_df"], rtol=1e-7, atol=1e-7)
            assert np.isclose(r0["p_value"], r1["p_value"], rtol=1e-7, atol=1e-7)

    # 3. 2x2 missing-cell (interaction fully dropped -> additive model) is ALSO invariant across all refs
    rows_2x2 = [
        {"donor": f"D{i % 6}", "a": a, "b": b, "y": (1.2 if a == "A1" else 0.0) + (0.6 if b == "B1" else 0.0) + rng.normal(0, 0.4)}
        for i in range(24)
        for a, b in [("A0", "B0"), ("A0", "B1"), ("A1", "B0")]
    ]
    df_2x2 = pd.DataFrame(rows_2x2)
    with pytest.warns(UserWarning, match="aliased"):
        f2_0 = fit_reml_variance_components(df_2x2, "y", ["a*b"], ["donor"], reference_levels={"a": "A0", "b": "B0"}, drop_rank_deficient=True)
    with pytest.warns(UserWarning, match="aliased"):
        f2_1 = fit_reml_variance_components(df_2x2, "y", ["a*b"], ["donor"], reference_levels={"a": "A1", "b": "B1"}, drop_rank_deficient=True)
    a2_0 = f2_0.anova(method="kenward_roger", warn_singular=False)
    a2_1 = f2_1.anova(method="kenward_roger", warn_singular=False)
    assert list(a2_0["term"]) == ["a", "b"] and list(a2_1["term"]) == ["a", "b"]
    for col in ("num_df", "den_df", "f_value", "p_value"):
        assert np.allclose(a2_0[col].to_numpy(float), a2_1[col].to_numpy(float), rtol=1e-7, atol=1e-7)


def test_published_r_lme4_lmertest_sas_golden_fixtures():
    """Verify exact numerical parity against canonical published R lme4 / lmerTest / pbkrtest /
    SAS PROC MIXED reference outputs (offline golden fixtures; zero network/R dependency):
      1. Davies (1967) lme4::Dyestuff (30 obs, 6 batches) -> REML variances, -2*LL, Intercept/SE/df.
      2. Yates (1935) nlme::Oats split-plot (72 obs, 6 blocks x 3 varieties x 4 nitrogen) ->
         exact REML variances and Type-III Kenward-Roger & Satterthwaite ANOVA (NumDF, DenDF, F, p).
    """
    # 1. lme4::Dyestuff — published lme4 REML: Batch=1764.05, Resid=2451.25, -2*LL=319.6543, Int=1527.5, SE=19.3834
    dyestuff = pd.DataFrame({
        "Batch": [b for b in "ABCDEF" for _ in range(5)],
        "Yield": [
            1545, 1440, 1440, 1520, 1580,
            1540, 1555, 1490, 1560, 1495,
            1595, 1550, 1605, 1510, 1560,
            1445, 1440, 1595, 1465, 1545,
            1595, 1630, 1515, 1635, 1625,
            1520, 1455, 1450, 1480, 1445,
        ],
    })
    fit_d = fit_reml_variance_components(dyestuff, "Yield", [], ["Batch"])
    assert fit_d.converged
    assert np.isclose(fit_d.variances["Batch"], 1764.05, atol=1e-2)
    assert np.isclose(fit_d.variances["residual"], 2451.25, atol=1e-2)
    assert np.isclose(-2.0 * fit_d.reml_loglik, 319.6543, atol=1e-3)
    assert np.isclose(fit_d.fixed_effects["Intercept"], 1527.5, atol=1e-6)
    assert np.isclose(fit_d.fixed_effect_se_kr["Intercept"], 19.3834, atol=1e-3)
    assert np.isclose(fit_d.fixed_effect_df["Intercept"], 5.0, atol=1e-6)

    # 2. Yates (1935) nlme::Oats split-plot — published lmerTest / pbkrtest / SAS PROC MIXED (DDFM=KR):
    #    Variety: df=(2, 10), F=1.4853; nitro: df=(3, 45), F=37.6856; Variety:nitro: df=(6, 45), F=0.3028
    oats_grid = [
        ("I", "Victory", [111, 130, 157, 174]),
        ("I", "Golden Rain", [117, 114, 161, 141]),
        ("I", "Marvellous", [105, 140, 118, 156]),
        ("II", "Victory", [61, 91, 97, 100]),
        ("II", "Golden Rain", [70, 108, 126, 149]),
        ("II", "Marvellous", [96, 124, 121, 144]),
        ("III", "Victory", [68, 64, 112, 86]),
        ("III", "Golden Rain", [60, 102, 89, 96]),
        ("III", "Marvellous", [89, 129, 132, 124]),
        ("IV", "Victory", [74, 89, 81, 122]),
        ("IV", "Golden Rain", [64, 103, 132, 133]),
        ("IV", "Marvellous", [70, 89, 104, 117]),
        ("V", "Victory", [62, 90, 100, 116]),
        ("V", "Golden Rain", [80, 82, 94, 126]),
        ("V", "Marvellous", [63, 70, 109, 99]),
        ("VI", "Victory", [53, 74, 118, 113]),
        ("VI", "Golden Rain", [89, 82, 86, 104]),
        ("VI", "Marvellous", [97, 99, 119, 121]),
    ]
    oats = pd.DataFrame([
        {"Block": blk, "Variety": var, "nitro": n_lvl, "yield": float(yv)}
        for blk, var, vals in oats_grid
        for n_lvl, yv in zip(["0.0", "0.2", "0.4", "0.6"], vals)
    ])
    fit_o = fit_reml_variance_components(oats, "yield", ["Variety*nitro"], ["Block", "Block/Variety"])
    assert fit_o.converged
    assert np.isclose(fit_o.variances["Block"], 214.4773, atol=1e-2)
    assert np.isclose(fit_o.variances["Block/Variety"], 106.0617, atol=1e-2)
    assert np.isclose(fit_o.variances["residual"], 177.0833, atol=1e-2)
    assert np.isclose(-2.0 * fit_o.reml_loglik, 529.0285, atol=1e-3)

    for method in ("kenward_roger", "satterthwaite"):
        an = fit_o.anova(method=method, warn_singular=False).set_index("term")
        assert int(an.loc["Variety", "num_df"]) == 2
        assert np.isclose(an.loc["Variety", "den_df"], 10.0, atol=1e-5)
        assert np.isclose(an.loc["Variety", "f_value"], 1.48534, atol=1e-4)
        assert int(an.loc["nitro", "num_df"]) == 3
        assert np.isclose(an.loc["nitro", "den_df"], 45.0, atol=1e-5)
        assert np.isclose(an.loc["nitro", "f_value"], 37.68565, atol=1e-4)
        assert int(an.loc["Variety:nitro", "num_df"]) == 6
        assert np.isclose(an.loc["Variety:nitro", "den_df"], 45.0, atol=1e-5)
        assert np.isclose(an.loc["Variety:nitro", "f_value"], 0.30282, atol=1e-4)


def test_heteroscedastic_treated_well_variance_scale_in_nested_power():
    """Verify trt_resid_var_scale models convulsant-induced treated-well variance inflation
    cleanly (reducing power vs homoscedastic while maintaining null calibration).
    """
    r_homo = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.05,
        effect_sd=0.8, design="within_plate", n_doses=5, trt_resid_var_scale=1.0,
        n_sims=1500, seed=505,
    )
    r_het = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.05,
        effect_sd=0.8, design="within_plate", n_doses=5, trt_resid_var_scale=4.0,
        n_sims=1500, seed=505,
    )
    assert r_het["trt_resid_var_scale"] == 4.0
    assert r_het["reject_top_level"] < r_homo["reject_top_level"] - 0.05
    assert r_het["dunnett_rho"] < r_homo["dunnett_rho"]

    r_null_het = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, var_top_x_trt=0.05,
        effect_sd=0.0, design="within_plate", n_doses=5, trt_resid_var_scale=4.0,
        n_sims=2000, alpha=0.05, seed=506,
    )
    assert 0.03 <= r_null_het["reject_any_dose_top_level"] <= 0.07
    assert r_null_het["reject_unpooled_bonf_any_dose"] <= 0.065

    with pytest.raises(ValueError, match="trt_resid_var_scale"):
        simulate_nested_power_cell(4, 2, 4, 0.1, 0.4, 0.5, 0.0, trt_resid_var_scale=0.0)


def test_multisite_trt_resid_var_scale_and_single_cluster_multidose_reml():
    """Regression tests:
    1. simulate_multisite_power_cell must apply & validate trt_resid_var_scale across balanced,
       unbalanced, and unpaired_site designs (never silently ignoring it).
    2. K=1 (nested) and L=1 (multisite) with n_doses > 1 must still compute valid finite
       reject_reml_lmm / reject_any_dose_reml_lmm when lower-level replicates exist.
    """
    # Balanced within_plate multisite: trt_resid_var_scale=9.0 reduces power & dunnett_rho vs 1.0
    ms_homo = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=2, n_mid_per_top=1, n_wells_per_cond_per_mid=3,
        n_wells_veh_per_mid=8, var_site=0.10, var_top=0.02, var_mid=0.20, var_resid=0.68,
        effect_sd=0.8, design="within_plate", var_site_x_trt=0.0, var_top_x_trt=0.0,
        n_doses=5, trt_resid_var_scale=1.0, n_sims=1500, seed=601,
    )
    ms_het = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=2, n_mid_per_top=1, n_wells_per_cond_per_mid=3,
        n_wells_veh_per_mid=8, var_site=0.10, var_top=0.02, var_mid=0.20, var_resid=0.68,
        effect_sd=0.8, design="within_plate", var_site_x_trt=0.0, var_top_x_trt=0.0,
        n_doses=5, trt_resid_var_scale=9.0, n_sims=1500, seed=601,
    )
    assert ms_het["trt_resid_var_scale"] == 9.0
    assert ms_het["dunnett_rho"] < ms_homo["dunnett_rho"] - 0.15
    assert ms_het["reject_site_level"] < ms_homo["reject_site_level"] - 0.15

    # Unbalanced & unpaired_site multisite paths also apply trt_resid_var_scale
    for des, k_arg in [("between_plate", [1, 2, 3, 4]), ("unpaired_site", 4), ("unpaired_site", [1, 2, 3, 4])]:
        r_h1 = simulate_multisite_power_cell(
            n_sites=4, n_top_per_site=k_arg, n_mid_per_top=1, n_wells_per_cond_per_mid=2,
            var_site=0.05, var_top=0.05, var_mid=0.10, var_resid=0.80,
            effect_sd=0.8, design=des, trt_resid_var_scale=1.0, n_sims=1000, seed=602,
        )
        r_h9 = simulate_multisite_power_cell(
            n_sites=4, n_top_per_site=k_arg, n_mid_per_top=1, n_wells_per_cond_per_mid=2,
            var_site=0.05, var_top=0.05, var_mid=0.10, var_resid=0.80,
            effect_sd=0.8, design=des, trt_resid_var_scale=9.0, n_sims=1000, seed=602,
        )
        assert r_h9["reject_site_level"] < r_h1["reject_site_level"] - 0.10

    with pytest.raises(ValueError, match="trt_resid_var_scale"):
        simulate_multisite_power_cell(4, 2, 2, 4, 0.1, 0.1, 0.3, 0.5, 0.0, trt_resid_var_scale=-1.0)

    # K=1, P=2, D=5 (nested) and L=1, K=3, D=5 (multisite) -> REML Dunnett remains finite
    r_k1_d5 = simulate_nested_power_cell(
        n_top=1, n_mid_per_top=3, n_wells_per_cond_per_mid=4, n_wells_veh_per_mid=8,
        var_top=0.015, var_mid=0.528, var_resid=0.457, effect_sd=1.0,
        design="within_plate", n_doses=5, n_sims=500, seed=605,
    )
    assert np.isnan(r_k1_d5["reject_top_level"])
    assert np.isfinite(r_k1_d5["reject_reml_lmm"]) and np.isfinite(r_k1_d5["reject_any_dose_reml_lmm"])

    r_l1_d5 = simulate_multisite_power_cell(
        n_sites=1, n_top_per_site=4, n_mid_per_top=2, n_wells_per_cond_per_mid=4,
        n_wells_veh_per_mid=8, var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457,
        effect_sd=1.0, design="within_plate", n_doses=5, n_sims=500, seed=606,
    )
    assert np.isnan(r_l1_d5["reject_site_level"])
    assert np.isfinite(r_l1_d5["reject_reml_lmm"]) and np.isfinite(r_l1_d5["reject_any_dose_reml_lmm"])


def test_reml_diagnostics_preserves_index_and_records_fixed_col_types():
    """Verify diagnostics() preserves surviving DataFrame indices after NaN filtering and
    VarianceComponentResult.fixed_col_types records exact categorical vs continuous typing.
    """
    rng = np.random.default_rng(88)
    idx = [f"well_{i:02d}" for i in range(40)]
    df = pd.DataFrame(
        {
            "donor": np.repeat([f"D{i}" for i in range(4)], 10),
            "dose_uM": np.tile([0.0, 0.1, 1.0, 10.0, 30.0], 8),
            "age": np.linspace(1.0, 20.0, 40),
            "y": rng.normal(size=40),
        },
        index=idx,
    )
    df.loc[["well_00", "well_07", "well_19"], "y"] = np.nan

    fit = fit_reml_variance_components(df, "y", ["dose_uM", "age"], ["donor"])
    assert fit.fixed_col_types == {"dose_uM": "categorical", "age": "continuous"}
    diag = fit.diagnostics()
    assert len(diag) == 37
    expected_idx = [lbl for lbl in idx if lbl not in {"well_00", "well_07", "well_19"}]
    assert diag.index.tolist() == expected_idx
    # Direct assignment back into original df aligns strictly on index (NaN on dropped rows)
    df["resid_cond"] = diag["resid_conditional"]
    assert df.loc[["well_00", "well_07", "well_19"], "resid_cond"].isna().all()
    assert np.allclose(df.loc[expected_idx, "resid_cond"].to_numpy(), diag["resid_conditional"].to_numpy())

    fit_cont = fit_reml_variance_components(
        df, "y", ["dose_uM", "age"], ["donor"], continuous_fixed_cols=["dose_uM"]
    )
    assert fit_cont.fixed_col_types == {"dose_uM": "continuous", "age": "continuous"}


def test_reml_internal_conditioning_handles_raw_unix_timestamps_and_interactions():
    """Verify internal continuous-covariate standardization allows raw huge-offset predictors
    (e.g., Unix timestamps 1.7e9 + t) in additive, interaction, OLS, and missing-cell models
    with exact parity to shifted t = 0..59 across VCs, REML loglik, slopes, KR/Satterthwaite
    inference, Type-III ANOVA, contrasts (zero cancellation), BLUPs, and parametric bootstrap.
    """
    rng = np.random.default_rng(20261228)
    offset = 1_700_000_000.0
    rows = []
    t_idx = 0
    for d in range(8):
        ud = rng.normal(0.0, 0.8)
        for p in range(2):
            up = rng.normal(0.0, 0.4)
            for trt in ("veh", "drug"):
                for _ in range(3):
                    t_val = float(t_idx)
                    t_idx += 1
                    slope = 0.05 if trt == "veh" else 0.12
                    y = 2.0 + (1.5 if trt == "drug" else 0.0) + slope * t_val + ud + up + rng.normal(0.0, 0.3)
                    rows.append({
                        "donor": f"D{d}",
                        "plate": f"P{d}_{p}",
                        "trt": trt,
                        "t": t_val,
                        "unix_ts": offset + t_val,
                        "y": y,
                    })
    df = pd.DataFrame(rows)

    # 1. Additive model: trt + unix_ts vs trt + t
    fit_t = fit_reml_variance_components(df, "y", ["trt", "t"], ["donor", "plate"], reference_levels={"trt": "veh"})
    fit_u = fit_reml_variance_components(df, "y", ["trt", "unix_ts"], ["donor", "plate"], reference_levels={"trt": "veh"})
    assert fit_u.converged is True
    assert np.isclose(fit_u.reml_loglik, fit_t.reml_loglik, rtol=1e-7, atol=1e-6)
    for k in fit_t.vc_names:
        assert np.isclose(fit_u.variances[k], fit_t.variances[k], rtol=1e-6, atol=1e-8)
    for nm_t, nm_u in [("trt_drug", "trt_drug"), ("t", "unix_ts")]:
        assert np.isclose(fit_u.fixed_effects[nm_u], fit_t.fixed_effects[nm_t], rtol=1e-6, atol=1e-8)
        assert np.isclose(fit_u.fixed_effect_se_kr[nm_u], fit_t.fixed_effect_se_kr[nm_t], rtol=1e-6, atol=1e-8)
        assert np.isclose(fit_u.fixed_effect_df[nm_u], fit_t.fixed_effect_df[nm_t], rtol=1e-6, atol=1e-6)
        assert np.isclose(fit_u.fixed_effect_p_kr[nm_u], fit_t.fixed_effect_p_kr[nm_t], rtol=1e-6, atol=1e-10)
    assert np.allclose(fit_u.fitted_marginal, fit_t.fitted_marginal, rtol=1e-8, atol=1e-8)
    assert np.allclose(fit_u.residuals_conditional, fit_t.residuals_conditional, rtol=1e-8, atol=1e-8)

    # 2. Interaction model: trt * unix_ts vs trt * t
    fit_it = fit_reml_variance_components(df, "y", ["trt*t"], ["donor", "plate"], reference_levels={"trt": "veh"})
    fit_iu = fit_reml_variance_components(df, "y", ["trt*unix_ts"], ["donor", "plate"], reference_levels={"trt": "veh"})
    assert fit_iu.converged is True
    assert np.isclose(fit_iu.reml_loglik, fit_it.reml_loglik, rtol=1e-7, atol=1e-6)
    for nm_t, nm_u in [("t", "unix_ts"), ("trt_drug:t", "trt_drug:unix_ts")]:
        assert np.isclose(fit_iu.fixed_effects[nm_u], fit_it.fixed_effects[nm_t], rtol=1e-6, atol=1e-8)
        assert np.isclose(fit_iu.fixed_effect_se_kr[nm_u], fit_it.fixed_effect_se_kr[nm_t], rtol=1e-6, atol=1e-8)
        assert np.isclose(fit_iu.fixed_effect_df[nm_u], fit_it.fixed_effect_df[nm_t], rtol=1e-6, atol=1e-6)

    # Type-III ANOVA average slope & interaction slope must match shifted t identically
    an_it = fit_it.anova(method="kenward_roger", warn_singular=False).set_index("term")
    an_iu = fit_iu.anova(method="kenward_roger", warn_singular=False).set_index("term")
    for t_nm, u_nm in [("t", "unix_ts"), ("trt:t", "trt:unix_ts")]:
        assert np.isclose(an_iu.loc[u_nm, "f_value"], an_it.loc[t_nm, "f_value"], rtol=1e-6, atol=1e-6)
        assert np.isclose(an_iu.loc[u_nm, "den_df"], an_it.loc[t_nm, "den_df"], rtol=1e-6, atol=1e-6)
        assert np.isclose(an_iu.loc[u_nm, "p_value"], an_it.loc[t_nm, "p_value"], rtol=1e-6, atol=1e-10)

    # Contrast evaluated at unix_ts == offset must match trt_drug at t == 0 with ZERO cancellation!
    c_t0 = fit_it.contrast({"trt_drug": 1.0}, method="kenward_roger", warn_singular=False)
    c_u0 = fit_iu.contrast({"trt_drug": 1.0, "trt_drug:unix_ts": offset}, method="kenward_roger", warn_singular=False)
    assert np.isclose(c_u0["estimate"], c_t0["estimate"], rtol=1e-6, atol=1e-6)
    assert np.isclose(c_u0["se"], c_t0["se"], rtol=1e-6, atol=1e-6)
    assert np.isclose(c_u0["den_df"], c_t0["den_df"], rtol=1e-6, atol=1e-6)
    assert np.isclose(c_u0["p_value"], c_t0["p_value"], rtol=1e-6, atol=1e-10)

    # Multi-df joint contrast over disparate raw scales (Intercept + slope) must retain full rank
    c_joint = fit_iu.contrast(
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
        method="kenward_roger",
        warn_singular=False,
    )
    assert c_joint["num_df"] == 2 and np.isfinite(c_joint["f_value"]) and np.isfinite(c_joint["p_value"])

    # 3. Pure OLS (vc_cols=[]) with huge-offset timestamp
    fit_ols_t = fit_reml_variance_components(df, "y", ["trt*t"], [], reference_levels={"trt": "veh"})
    fit_ols_u = fit_reml_variance_components(df, "y", ["trt*unix_ts"], [], reference_levels={"trt": "veh"})
    assert np.isclose(fit_ols_u.fixed_effects["unix_ts"], fit_ols_t.fixed_effects["t"], rtol=1e-6)
    assert np.isclose(fit_ols_u.fixed_effect_se["unix_ts"], fit_ols_t.fixed_effect_se["t"], rtol=1e-6)
    assert np.isclose(fit_ols_u.reml_loglik, fit_ols_t.reml_loglik, rtol=1e-7, atol=1e-6)

    # 4. Parametric bootstrap ICC CIs match identically on raw unix_ts vs shifted t
    ci_t = bootstrap_variance_components(df, "y", ["trt", "t"], ["donor", "plate"], fit_t, n_boot=30, seed=123, reference_levels={"trt": "veh"})
    ci_u = bootstrap_variance_components(df, "y", ["trt", "unix_ts"], ["donor", "plate"], fit_u, n_boot=30, seed=123, reference_levels={"trt": "veh"})
    for k in fit_t.vc_names:
        assert np.allclose(ci_u[k], ci_t[k], rtol=1e-5, atol=1e-5)


def test_unpaired_pooled_dunnett_exact_satterthwaite_df_and_fwer_calibration():
    """Verify exact unpaired Satterthwaite df_pool formula for unpaired_top and unpaired_site
    multi-dose Dunnett: at K=4 (or L=4), D=5, homoscedastic rho=0.5, df_pool == 10.0 (not 15.0),
    and global null FWER stays calibrated near alpha=0.05.
    """
    r_ut = simulate_nested_power_cell(
        n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_top=0.45, var_mid=0.15, var_resid=0.40,
        effect_sd=0.0, design="unpaired_top", n_doses=5, n_sims=4000, alpha=0.05, seed=771,
    )
    assert np.isclose(r_ut["dunnett_rho"], 0.5, atol=1e-12)
    assert np.isclose(r_ut["dunnett_df_pooled"], 10.0, atol=1e-10)
    assert 0.035 <= r_ut["reject_any_dose_top_level"] <= 0.068

    r_us = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=2, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_site=0.20, var_top=0.20, var_mid=0.20, var_resid=0.40,
        effect_sd=0.0, design="unpaired_site", n_doses=5, n_sims=4000, alpha=0.05, seed=772,
    )
    assert np.isclose(r_us["dunnett_rho"], 0.5, atol=1e-12)
    assert np.isclose(r_us["dunnett_df_pooled"], 10.0, atol=1e-10)
    assert 0.035 <= r_us["reject_any_dose_site_level"] <= 0.068

    # Heteroscedastic treated variance (trt_resid_var_scale=4.0) lowers rho < 0.5 and raises df_pool > 10.0
    # (more weight on the 5 independent treated-arm variances relative to the single shared vehicle arm)
    r_us_het = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=2, n_mid_per_top=1, n_wells_per_cond_per_mid=2,
        var_site=0.10, var_top=0.05, var_mid=0.05, var_resid=0.80,
        effect_sd=0.0, design="unpaired_site", n_doses=5, trt_resid_var_scale=4.0,
        n_sims=1000, alpha=0.05, seed=773,
    )
    assert r_us_het["dunnett_rho"] < 0.35
    assert r_us_het["dunnett_df_pooled"] > 10.0


def test_reml_unnested_well_guard_fires_on_48well_plates_and_skips_nested():
    """Regression test: un-nested well guard must catch repeated A1..H6 labels on realistic
    48-well plates (where n_wells=48 > 2*n_plates=8) and stay silent on nested 'plate/well'
    or globally unique well IDs.
    """
    import warnings

    rng = np.random.default_rng(20261229)
    well_labels = [f"{r}{c}" for r in "ABCDEFGH" for c in range(1, 7)]  # 48 wells
    rows = []
    for p in range(4):
        up = rng.normal(0.0, 0.7)
        for w in well_labels:
            uw = rng.normal(0.0, 0.5)
            for t in range(2):
                rows.append({
                    "donor": f"D{p // 2}",
                    "plate": f"P{p}",
                    "well": w,
                    "well_uid": f"P{p}_{w}",
                    "y": up + uw + rng.normal(0.0, 0.3),
                })
    df = pd.DataFrame(rows)

    with pytest.warns(UserWarning, match="plate/well"):
        fit_reml_variance_components(df, "y", [], ["plate", "well"])

    with pytest.warns(UserWarning, match="plate/well"):
        fit_reml_variance_components(df, "y", [], ["donor", "plate", "well"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit_nested = fit_reml_variance_components(df, "y", [], ["plate", "plate/well"])
        fit_uid = fit_reml_variance_components(df, "y", [], ["plate", "well_uid"])
    assert fit_nested.converged and fit_uid.converged
    assert len(caught) == 0


def test_reml_upper_ratio_bound_1e9_recovery_and_warning():
    """Verify REML recovers extreme variance ratios (>1e6, previously clipped) up to 1e9
    and emits a RuntimeWarning if a ratio saturates the 1e9 upper bound.
    """
    rng = np.random.default_rng(8801)
    u_g = rng.normal(0.0, 3000.0, size=10)  # var ~ 9e6 vs residual var = 1.0
    df_high = pd.DataFrame([
        {"grp": f"G{g}", "y": u_g[g] + rng.normal(0.0, 1.0)}
        for g in range(10) for _ in range(6)
    ])
    fit_high = fit_reml_variance_components(df_high, "y", [], ["grp"])
    assert fit_high.converged
    ratio_est = fit_high.variances["grp"] / fit_high.variances["residual"]
    assert ratio_est > 2e6

    # Near-zero residual noise (true ratio ~ 1e16) -> saturates 1e9 bound with RuntimeWarning
    u_ext = rng.normal(0.0, 1e5, size=8)
    df_cap = pd.DataFrame([
        {"grp": f"G{g}", "y": u_ext[g] + rng.normal(0.0, 1e-3)}
        for g in range(8) for _ in range(6)
    ])
    with pytest.warns(RuntimeWarning, match="upper optimization bound"):
        fit_reml_variance_components(df_cap, "y", [], ["grp"])


def test_per_dose_trt_resid_var_scale_vector_3level_and_4level():
    """Verify scalar and per-dose vector trt_resid_var_scale schedules in both 3-level and 4-level sims."""
    r_hom = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=1, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.02, var_mid=0.15, var_resid=0.83, effect_sd=[0.0, 0.4, 1.0],
        design="within_plate", n_doses=3, trt_resid_var_scale=1.0, n_sims=2000, seed=601,
    )
    r_vec = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=1, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.02, var_mid=0.15, var_resid=0.83, effect_sd=[0.0, 0.4, 1.0],
        design="within_plate", n_doses=3, trt_resid_var_scale=[1.0, 2.0, 6.0], n_sims=2000, seed=601,
    )
    assert isinstance(r_hom["trt_resid_var_scale"], float)
    assert r_vec["trt_resid_var_scale"] == [1.0, 2.0, 6.0]
    assert r_vec["reject_top_level"] < r_hom["reject_top_level"] - 0.08

    r_ms = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 1, 2, 3],
        n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_site=0.10, var_top=0.02, var_mid=0.18, var_resid=0.70,
        effect_sd=[0.0, 0.5, 1.0], design="within_plate",
        n_doses=3, trt_resid_var_scale=[1.0, 1.5, 4.0], n_sims=600, seed=602,
    )
    assert r_ms["trt_resid_var_scale"] == [1.0, 1.5, 4.0]
    assert 0.0 <= r_ms["reject_site_level"] <= 1.0

    with pytest.raises(ValueError, match="length"):
        simulate_nested_power_cell(4, 1, 3, 0.1, 0.2, 0.7, 0.5, n_doses=3, trt_resid_var_scale=[1.0, 2.0])
    with pytest.raises(ValueError, match="> 0"):
        simulate_multisite_power_cell(3, 2, 1, 3, 0.1, 0.1, 0.2, 0.6, 0.5, n_doses=2, trt_resid_var_scale=[1.0, 0.0])


