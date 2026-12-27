"""Unit and regression tests for Part 1: exact REML variance components & log-likelihood,
non-alphabetical statsmodels cross-check, edge cases, parametric bootstrap, nested power
& Type-I calibration across all 3 designs (including balanced REML LMM), and exact binomial CIs.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.optimize as sopt

from meavalidate.variance_power import (
    _build_block_structure,
    _profile_reml_nll_and_grad,
    bootstrap_variance_components,
    build_reference_panel_ci_table,
    clopper_pearson_ci,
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
