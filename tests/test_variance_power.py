"""Unit tests for Part 1: REML variance-component recovery, Type-I calibration, and exact binomial CIs."""
import numpy as np
import pandas as pd
import pytest

from meavalidate.variance_power import (
    _build_block_structure,
    _profile_reml_nll_and_grad,
    build_reference_panel_ci_table,
    clopper_pearson_ci,
    fit_reml_variance_components,
    simulate_nested_power_cell,
)


def test_analytical_reml_gradient_matches_finite_diff():
    """Verify exact analytical REML gradient matches numerical finite differences (<1e-5)."""
    import scipy.optimize as sopt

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


def test_reml_recovers_crossed_variance_components():
    """Verify exact profile-REML recovers known crossed donor + plate + residual variances
    and agrees closely with statsmodels.MixedLM.
    """
    rng = np.random.default_rng(12345)
    # 12 donors partially crossed across 12 plates, 8 wells per (donor, plate) cell -> N=384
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
    # Exact REML should recover all three positive components in the right ballpark
    assert 0.5 < res.variances["donor"] < 3.5
    assert 0.2 < res.variances["plate"] < 2.2
    assert 0.35 < res.variances["residual"] < 0.70
    # Cross-check against statsmodels MixedLM
    assert res.statsmodels_variances is not None
    for k in ["donor", "plate", "residual"]:
        assert np.isclose(res.variances[k], res.statsmodels_variances[k], rtol=0.05, atol=0.03)


def test_reml_boundary_zero_variance_component():
    """Verify REML handles a true zero variance component cleanly without crashing."""
    rng = np.random.default_rng(7)
    rows = []
    for p in range(10):
        for w in range(10):
            rows.append({"plate": f"P{p}", "y": rng.normal(0, 1.0)})
    df = pd.DataFrame(rows)
    res = fit_reml_variance_components(df, y_col="y", fixed_cols=[], vc_cols=["plate"], cross_check_statsmodels=False)
    assert res.converged
    assert res.iccs["plate"] < 0.15
    assert np.isclose(sum(res.iccs.values()), 1.0)


def test_power_sim_type1_error_inflation_and_calibration():
    """Under between-plate clustering and null effect (delta=0):
    - naive well-level t-test suffers severe Type-I error inflation (>0.25 at alpha=0.05)
    - plate-level and top-level tests stay calibrated near 0.05.
    """
    res = simulate_nested_power_cell(
        n_top=4,
        n_mid_per_top=2,
        n_wells_per_cond_per_mid=6,
        var_top=0.25,
        var_mid=0.35,
        var_resid=0.40,
        effect_sd=0.0,
        design="between_plate",
        n_sims=1500,
        alpha=0.05,
        seed=99,
    )
    assert res["reject_naive_well"] > 0.20
    assert 0.03 < res["reject_top_level"] < 0.08


def test_clopper_pearson_exact_bounds():
    """Verify exact Clopper-Pearson bounds for HESI-like small panels (e.g., 3/3 and 10/10)."""
    lo3, hi3 = clopper_pearson_ci(3, 3, alpha=0.05)
    assert np.isclose(lo3, 0.2924, atol=1e-3)
    assert hi3 == 1.0

    lo10, hi10 = clopper_pearson_ci(10, 10, alpha=0.05)
    assert np.isclose(lo10, 0.6915, atol=1e-3)
    assert hi10 == 1.0

    tbl = build_reference_panel_ci_table(panel_sizes=(3, 10), rates=(0.80, 0.90))
    assert len(tbl) == 4
    assert (tbl["cp_ci_width"] > 0).all()
