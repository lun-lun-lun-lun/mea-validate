"""Verify exact mathematical parity of docs/index.html JavaScript calculator functions
against scipy.stats and Python Monte Carlo simulations (skipped only if node is absent).
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest
import scipy.integrate as integrate
import scipy.stats as stats

from meavalidate.variance_power import (
    clopper_pearson_ci,
    dunnett_critical_value,
    dunnett_disjunctive_power,
    simulate_multisite_power_cell,
    simulate_nested_power_cell,
    wilson_ci,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
HTML_PATH = REPO_ROOT / "docs" / "index.html"


def _run_html_js(eval_expr: str):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not available in PATH")
    html = HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r"<script>(.*)</script>", html, re.DOTALL)
    assert m is not None, "Could not find <script> block in docs/index.html"
    js_src = m.group(1) + f"\nconsole.log(JSON.stringify(({eval_expr})));\n"
    proc = subprocess.run([node], input=js_src, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def test_html_noncentral_t_power_and_t_crit_exact_vs_scipy():
    """Verify JS noncentralTPower matches scipy.stats.nct to <1e-4 across df=1..20 (including K=2)."""
    js_res = _run_html_js("""
    (() => {
      const out = [];
      for (const df of [1, 2, 3, 5, 10, 20]) {
        for (const ncp of [0.0, 0.5, 1.0, 3.0, 6.0, 12.0]) {
          out.push({ df, ncp, p: noncentralTPower(ncp, df, 0.05), tc: tCritTwoSided(df, 0.05) });
        }
      }
      out.push({ df: 1, ncp: 0.0, p: noncentralTPower(0.0, 1, 0.001), tc: tCritTwoSided(1, 0.001), alpha: 0.001 });
      return out;
    })()
    """)
    for row in js_res:
        alpha = row.get("alpha", 0.05)
        df = row["df"]
        ncp = row["ncp"]
        tc_exact = float(stats.t.ppf(1.0 - alpha / 2.0, df))

        # Exact integral definition of two-sided noncentral-t power in log-u space
        # (resolves the u->0 spike cleanly even at df=1, alpha=0.001):
        # E_S[Phi(-tc*S - ncp) + 1 - Phi(tc*S - ncp)], where u = chi2_df, S = sqrt(u / df)
        def _integrand_log(z, _tc=tc_exact, _df=df, _ncp=ncp):
            u = np.exp(z)
            s = np.sqrt(u / _df)
            return u * stats.chi2.pdf(u, _df) * (stats.norm.cdf(-_tc * s - _ncp) + stats.norm.sf(_tc * s - _ncp))

        p_quad, _ = integrate.quad(_integrand_log, -35.0, 12.0, limit=300)
        p_nct = float(stats.nct.cdf(-tc_exact, df, ncp) + stats.nct.sf(tc_exact, df, ncp))
        assert np.isclose(row["tc"], tc_exact, rtol=1e-6, atol=1e-6), f"tCrit mismatch at df={df}, alpha={alpha}"
        assert abs(row["p"] - p_quad) < 1e-4, f"Power mismatch vs quad at df={df}, ncp={ncp}: JS={row['p']} vs {p_quad}"
        if np.isfinite(p_nct):
            assert abs(row["p"] - p_nct) < 1e-4, f"Power mismatch vs nct at df={df}, ncp={ncp}: JS={row['p']} vs {p_nct}"


def test_html_binomial_ci_matches_python():
    """Verify JS clopperPearson and wilson match Python scipy functions to <1e-5."""
    js_res = _run_html_js("""
    (() => {
      const pairs = [[0, 3], [2, 3], [3, 3], [9, 10], [27, 30], [45, 50]];
      return pairs.map(([k, n]) => ({ k, n, cp: clopperPearson(k, n, 0.05), w: wilson(k, n) }));
    })()
    """)
    for row in js_res:
        cp_py = clopper_pearson_ci(row["k"], row["n"], alpha=0.05)
        w_py = wilson_ci(row["k"], row["n"], alpha=0.05)
        assert np.allclose(row["cp"], cp_py, atol=1e-5)
        assert np.allclose(row["w"], w_py, atol=1e-5)


def test_html_compute_cell_power_and_satterthwaite_type1_match_mc():
    """Verify JS computeCellPower matches Python MC across all 3 designs and unnormalized sliders."""
    cases = [
        (4, 2, 12, 0.0, 0.0155, 0.5275, 0.4570, 0.0, "within_plate"),
        (4, 2, 12, 0.0, 0.0155, 0.5275, 0.4570, 0.0, "between_plate"),
        (4, 2, 6, 1.0, 0.5, 0.5, 1.0, 0.15, "within_plate"),  # unnormalized vi check!
        (4, 2, 8, 0.0, 0.4607, 0.1388, 0.4004, 0.0, "between_plate"),
        (4, 2, 8, 1.0, 0.4607, 0.1388, 0.4004, 0.0, "unpaired_top"),
        (8, 2, 8, 1.0, 0.4607, 0.1388, 0.4004, 0.15, "unpaired_top"),
    ]
    js_expr = (
        "["
        + ",".join(
            f"computeCellPower({K},{P},{W},{d},{vt},{vm},{vr},{vi},'{des}',0.05)"
            for K, P, W, d, vt, vm, vr, vi, des in cases
        )
        + "]"
    )
    js_out = _run_html_js(js_expr)
    for (K, P, W, d, vt, vm, vr, vi, des), jres in zip(cases, js_out):
        mc = simulate_nested_power_cell(K, P, W, vt, vm, vr, d, des, vi, n_sims=6000, seed=555)
        mc_null = simulate_nested_power_cell(K, P, W, vt, vm, vr, 0.0, des, vi, n_sims=6000, seed=556)
        assert jres["totalPlates"] == mc["total_plates"]
        if des == "unpaired_top" and K < 6:
            # Satterthwaite fixed-df power matches balanced REML LMM; Welch random-df is slightly conservative at K=4
            assert abs(jres["power"] - mc["reject_reml_lmm"]) < 0.025
            assert mc["reject_top_level"] <= jres["power"] + 0.02
        else:
            assert abs(jres["power"] - mc["reject_top_level"]) < 0.025
        assert abs(jres["naiveType1"] - mc_null["reject_naive_well"]) < 0.025


def test_html_compute_multisite_power_and_donor_pooled_type1_match_mc():
    """Verify JS computeMultisitePower matches Python 4-level Monte Carlo across designs."""
    cases = [
        # (L, K, P, W, d, vs, vst, vt, vm, vr, vi, design)
        (4, 3, 2, 6, 1.0, 0.15, 0.15, 0.0155, 0.5275, 0.4570, 0.05, "within_plate"),
        (6, 3, 2, 6, 1.0, 0.15, 0.25, 0.0155, 0.5275, 0.4570, 0.05, "within_plate"),
        (4, 3, 2, 6, 1.0, 0.15, 0.15, 0.4607, 0.1388, 0.4004, 0.05, "between_plate"),
        (8, 3, 2, 6, 1.0, 0.20, 0.10, 0.15, 0.25, 0.40, 0.05, "unpaired_site"),
    ]
    js_expr = (
        "["
        + ",".join(
            f"computeMultisitePower({L},{K},{P},{W},{d},{vs},{vst},{vt},{vm},{vr},{vi},'{des}',0.05)"
            for L, K, P, W, d, vs, vst, vt, vm, vr, vi, des in cases
        )
        + "]"
    )
    js_out = _run_html_js(js_expr)
    for (L, K, P, W, d, vs, vst, vt, vm, vr, vi, des), jres in zip(cases, js_out):
        mc = simulate_multisite_power_cell(
            L, K, P, W, vs, vt, vm, vr, d, des, vst, vi, n_sims=6000, seed=801
        )
        mc_null = simulate_multisite_power_cell(
            L, K, P, W, vs, vt, vm, vr, 0.0, des, vst, vi, n_sims=6000, seed=802
        )
        assert jres["totalPlates"] == mc["total_plates"]
        assert abs(jres["power"] - mc["reject_site_level"]) < 0.025
        assert abs(jres["donorPooledType1"] - mc_null["reject_donor_pooled"]) < 0.025


def test_html_compute_multisite_unbalanced_imhof_matches_mc():
    """Verify JS exact Imhof (1961) unbalanced multi-site power, null alpha, and heteroscedastic
    donor-pooled Type-I error match Python 4-level unbalanced Monte Carlo across severe lab imbalance.
    """
    cases = [
        # (K_list, P_list, W, d, vs, vst, vt, vm, vr, vi, design)
        ([1, 2, 4, 9], [1, 2, 2, 3], 6, 1.0, 0.15, 0.15, 0.015, 0.528, 0.457, 0.05, "within_plate"),
        ([1, 2, 4, 9], [1, 1, 2, 4], 6, 1.0, 0.15, 0.05, 0.015, 0.528, 0.457, 0.05, "between_plate"),
        ([1, 1, 6, 10], [1, 1, 3, 3], 6, 1.0, 0.15, 0.00, 0.015, 0.528, 0.457, 0.15, "between_plate"),
        ([1, 2, 4, 9, 2, 4, 6, 8], [1, 1, 2, 3, 1, 2, 2, 3], 6, 1.0, 0.20, 0.10, 0.15, 0.25, 0.35, 0.05, "unpaired_site"),
    ]
    js_expr = (
        "["
        + ",".join(
            f"computeMultisitePower({len(Kl)},{json.dumps(Kl)},{json.dumps(Pl)},{W},{d},{vs},{vst},{vt},{vm},{vr},{vi},'{des}',0.05)"
            for Kl, Pl, W, d, vs, vst, vt, vm, vr, vi, des in cases
        )
        + "]"
    )
    js_out = _run_html_js(js_expr)
    for (Kl, Pl, W, d, vs, vst, vt, vm, vr, vi, des), jres in zip(cases, js_out):
        mc = simulate_multisite_power_cell(
            len(Kl), Kl, Pl, W, vs, vt, vm, vr, d, des, vst, vi, n_sims=6000, seed=811
        )
        mc_null = simulate_multisite_power_cell(
            len(Kl), Kl, Pl, W, vs, vt, vm, vr, 0.0, des, vst, vi, n_sims=6000, seed=812
        )
        assert jres["isBalanced"] is False
        assert jres["totalPlates"] == mc["total_plates"]
        assert jres["totalWells"] == mc["total_wells_per_cond"]
        assert abs(jres["power"] - mc["reject_site_level"]) < 0.025
        assert abs(jres["siteNullType1"] - mc_null["reject_site_level"]) < 0.020
        assert abs(jres["donorPooledType1"] - mc_null["reject_donor_pooled"]) < 0.025
        assert jres["powerIvw"] >= jres["power"] - 1e-6


def test_html_dunnett_crit_and_asymmetric_dropout_match_python():
    """Verify JS dunnettCritTwoSided matches Python/scipy to <5e-4 and asymmetric/dropout/Dunnett
    power calculations in docs/index.html match Python Monte Carlo simulations.
    """
    dunnett_cases = [
        (3, 10.0, 0.5, 0.05),
        (5, 17.0, 3.0 / 11.0, 0.05),
        (6, 5.0, 0.25, 0.01),
    ]
    js_dun = _run_html_js(
        "["
        + ",".join(f"dunnettCritTwoSided({D},{df},{rho},{a})" for D, df, rho, a in dunnett_cases)
        + "]"
    )
    for (D, df, rho, a), j_c in zip(dunnett_cases, js_dun):
        py_c = dunnett_critical_value(D, df, rho=rho, alpha=a)
        assert abs(j_c - py_c) < 5e-4, f"Dunnett mismatch at D={D}, df={df}: JS={j_c} vs Py={py_c}"

    # Realistic 48-well asymmetric + QC dropout + 5-dose Dunnett parity vs Monte Carlo
    js_cell = _run_html_js(
        "computeCellPower(6, 2, 3, 1.0, 0.0155, 0.5275, 0.4570, 0.10, 'within_plate', 0.05, {Wveh: 8, dropout: 0.10, nDoses: 5})"
    )
    mc = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.0155, var_mid=0.5275, var_resid=0.4570, var_top_x_trt=0.10,
        effect_sd=1.0, design="within_plate", n_doses=5, well_dropout_rate=0.10,
        n_sims=6000, alpha=0.05, seed=901,
    )
    assert js_cell["totalPlates"] == mc["total_plates"]
    assert js_cell["totalWellsVeh"] == mc["total_wells_veh"]
    assert abs(js_cell["power"] - mc["reject_top_level"]) < 0.030

    # Regression test for P1.3: exact Binomial cluster-survival mixture under small W & 30% dropout
    for W_small in (1, 2):
        js_sm = _run_html_js(
            f"computeCellPower(4, 1, {W_small}, 1.0, 0.015, 0.528, 0.457, 0.0, 'within_plate', 0.05, {{Wveh: {W_small}, dropout: 0.30, nDoses: 1}})"
        )
        mc_sm = simulate_nested_power_cell(
            n_top=4, n_mid_per_top=1, n_wells_per_cond_per_mid=W_small, n_wells_veh_per_mid=W_small,
            var_top=0.015, var_mid=0.528, var_resid=0.457, effect_sd=1.0,
            design="within_plate", well_dropout_rate=0.30, n_sims=6000, alpha=0.05, seed=905 + W_small,
        )
        assert abs(js_sm["power"] - mc_sm["reject_top_level"]) < 0.025
        if W_small == 1:
            assert js_sm["clusterLossProb"] > 0.25

    # Regression test: multi-site Binomial & subset dropout survival mixture + exact disjunctive Dunnett + plate count
    js_ms_drop = _run_html_js(
        "computeMultisitePower(4, 1, 1, 2, 1.0, 0.15, 0.05, 0.015, 0.528, 0.457, 0.05, 'within_plate', 0.05, {Wveh: 2, dropout: 0.30, nDoses: 1})"
    )
    mc_ms_drop = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=1, n_mid_per_top=1, n_wells_per_cond_per_mid=2, n_wells_veh_per_mid=2,
        var_site=0.15, var_top=0.015, var_mid=0.528, var_resid=0.457, effect_sd=1.0,
        design="within_plate", var_site_x_trt=0.05, var_top_x_trt=0.05,
        well_dropout_rate=0.30, n_sims=6000, alpha=0.05, seed=911,
    )
    assert abs(js_ms_drop["power"] - mc_ms_drop["reject_site_level"]) < 0.025

    # Exact JS vs Python dunnettDisjunctivePower parity and between_plate (D+1)*K*P plate accounting
    js_disj = _run_html_js("dunnettDisjunctivePower([0.0, 0.8, 1.6, 2.4, 3.2], 20.0, 0.25, 0.05)")
    py_disj = dunnett_disjunctive_power([0.0, 0.8, 1.6, 2.4, 3.2], 20.0, rho=0.25, alpha=0.05)
    assert abs(js_disj - py_disj) < 5e-4

    js_bp5 = _run_html_js("computeCellPower(4, 2, 3, 1.0, 0.015, 0.528, 0.457, 0.0, 'between_plate', 0.05, {Wveh: 8, nDoses: 5})")
    assert js_bp5["totalPlates"] == 6 * 4 * 2

    # Verify doseCorr increases rhoDunnett & matches Python MC, and unbalanced multi-site D>1 leaves disjunctivePower null/NaN
    js_corr = _run_html_js(
        "computeCellPower(6, 2, 3, 1.0, 0.0155, 0.5275, 0.4570, 0.20, 'within_plate', 0.05, {Wveh: 8, nDoses: 5, doseCorr: 0.8})"
    )
    mc_corr = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.0155, var_mid=0.5275, var_resid=0.4570, var_top_x_trt=0.20,
        effect_sd=1.0, design="within_plate", n_doses=5, dose_interaction_corr=0.8,
        n_sims=6000, alpha=0.05, seed=919,
    )
    assert abs(js_corr["rhoDunnett"] - mc_corr["dunnett_rho"]) < 1e-4
    assert abs(js_corr["power"] - mc_corr["reject_top_level"]) < 0.030

    js_unbal_d5 = _run_html_js(
        "computeMultisitePower(4, [1,2,4,9], [1,1,2,4], 3, 1.0, 0.15, 0.05, 0.015, 0.528, 0.457, 0.05, 'between_plate', 0.05, {Wveh: 8, nDoses: 5})"
    )
    assert js_unbal_d5["disjunctivePower"] is None  # NaN serializes to null in JSON (never falsely echoes single-arm power)


def test_html_expected_inv_surviving_wells_monotonic_for_fractional_counts():
    """Regression test: expectedInvSurvivingWells must interpolate smoothly & monotonically
    for non-integer average cluster counts (e.g. unbalanced multi-site kMean/pMean with dropout > 0).
    """
    js_out = _run_html_js("""
    ({
      int_1: expectedInvSurvivingWells(1, 0.30),
      frac_1_5: expectedInvSurvivingWells(1.5, 0.30),
      int_2: expectedInvSurvivingWells(2, 0.30),
      frac_2_9375: expectedInvSurvivingWells(2.9375, 0.20),
      int_2_q20: expectedInvSurvivingWells(2, 0.20),
      int_3_q20: expectedInvSurvivingWells(3, 0.20),
      p_lo: computeMultisitePower(4, 4, 2, 3, 1.0, 0.15, 0.05, 0.015, 0.528, 0.457, 0.05, 'between_plate', 0.05, {Wveh: 8, dropout: 0.25}).power,
      p_mid: computeMultisitePower(4, 4, 2.9375, 3, 1.0, 0.15, 0.05, 0.015, 0.528, 0.457, 0.05, 'between_plate', 0.05, {Wveh: 8, dropout: 0.25}).power,
      p_hi: computeMultisitePower(4, 4, 3, 3, 1.0, 0.15, 0.05, 0.015, 0.528, 0.457, 0.05, 'between_plate', 0.05, {Wveh: 8, dropout: 0.25}).power
    })
    """)
    assert js_out["int_2"] < js_out["frac_1_5"] < js_out["int_1"]
    assert np.isclose(js_out["frac_1_5"], 0.5 * (js_out["int_1"] + js_out["int_2"]), atol=1e-12)
    assert js_out["int_3_q20"] < js_out["frac_2_9375"] < js_out["int_2_q20"]
    assert np.isclose(
        js_out["frac_2_9375"],
        0.0625 * js_out["int_2_q20"] + 0.9375 * js_out["int_3_q20"],
        atol=1e-12,
    )
    assert js_out["p_lo"] <= js_out["p_mid"] <= js_out["p_hi"]


def test_html_has_no_duplicate_js_function_definitions():
    """Guard against accidental duplicate JS function declarations in docs/index.html."""
    from collections import Counter

    html = HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r"<script>(.*)</script>", html, re.DOTALL)
    assert m is not None
    funcs = re.findall(r"(?m)^\s*function\s+([A-Za-z0-9_]+)\s*\(", m.group(1))
    dups = {k: v for k, v in Counter(funcs).items() if v > 1}
    assert dups == {}, f"Duplicate JS function definitions in docs/index.html: {dups}"


def test_html_unbalanced_unpaired_site_dropout_survival_mixture_matches_mc():
    """Verify JS unbalanced unpaired_site + well QC dropout enumerates surviving site subsets
    per arm via generalized L0 != L1 Imhof quadrature, matching Python MC and reporting nonzero
    clusterLossProb under severe site attrition.
    """
    # L=6 unbalanced multi-site with heavy dropout on small labs (W=1 and W=2)
    for W_small in (1, 2):
        js_u = _run_html_js(
            f"computeMultisitePower(6, [1,1,1,2,4,6], [1,1,1,1,1,2], {W_small}, 1.0, 0.15, 0.05, 0.10, 0.25, 0.50, 0.05, 'unpaired_site', 0.05, {{Wveh: {W_small}, dropout: 0.30, nDoses: 1}})"
        )
        mc_u = simulate_multisite_power_cell(
            n_sites=6, n_top_per_site=[1, 1, 1, 2, 4, 6], n_mid_per_top=[1, 1, 1, 1, 1, 2],
            n_wells_per_cond_per_mid=W_small, n_wells_veh_per_mid=W_small,
            var_site=0.15, var_top=0.10, var_mid=0.25, var_resid=0.50,
            effect_sd=1.0, design="unpaired_site", var_site_x_trt=0.05, var_top_x_trt=0.05,
            well_dropout_rate=0.30, n_sims=6000, alpha=0.05, seed=940 + W_small,
        )
        mc_u_null = simulate_multisite_power_cell(
            n_sites=6, n_top_per_site=[1, 1, 1, 2, 4, 6], n_mid_per_top=[1, 1, 1, 1, 1, 2],
            n_wells_per_cond_per_mid=W_small, n_wells_veh_per_mid=W_small,
            var_site=0.15, var_top=0.10, var_mid=0.25, var_resid=0.50,
            effect_sd=0.0, design="unpaired_site", var_site_x_trt=0.05, var_top_x_trt=0.05,
            well_dropout_rate=0.30, n_sims=6000, alpha=0.05, seed=950 + W_small,
        )
        assert js_u["isBalanced"] is False
        assert abs(js_u["power"] - mc_u["reject_site_level"]) < 0.025
        assert abs(js_u["siteNullType1"] - mc_u_null["reject_site_level"]) < 0.020

    # Severe cluster-loss regime (L=4, K=[1,1,1,2], P=1, W=1, dropout=0.30): reports substantial clusterLossProb > 5%
    js_loss = _run_html_js(
        "computeMultisitePower(4, [1,1,1,2], [1,1,1,1], 1, 1.0, 0.15, 0.05, 0.10, 0.25, 0.50, 0.05, 'unpaired_site', 0.05, {Wveh: 1, dropout: 0.30, nDoses: 1})"
    )
    js_nodrop = _run_html_js(
        "computeMultisitePower(4, [1,1,1,2], [1,1,1,1], 1, 1.0, 0.15, 0.05, 0.10, 0.25, 0.50, 0.05, 'unpaired_site', 0.05, {Wveh: 1, dropout: 0.0, nDoses: 1})"
    )
    assert js_loss["clusterLossProb"] > 0.05
    assert js_loss["power"] < js_nodrop["power"] - 0.05


def test_html_trt_var_scale_and_unpaired_multidose_dunnett_match_python():
    """Verify JS trtVarScale (convulsant treated-well residual variance inflation) and exact
    unpaired multi-dose Satterthwaite df_pool match Python Monte Carlo in both 3-level and
    4-level calculators.
    """
    # 1. Single-site within_plate D=5 with trtVarScale=4.0
    js_s = _run_html_js(
        "computeCellPower(6, 1, 3, 0.8, 0.02, 0.20, 0.78, 0.0, 'within_plate', 0.05, {Wveh: 8, nDoses: 5, trtVarScale: 4.0})"
    )
    mc_s = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=1, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.02, var_mid=0.20, var_resid=0.78, var_top_x_trt=0.0,
        effect_sd=0.8, design="within_plate", n_doses=5, trt_resid_var_scale=4.0,
        n_sims=6000, alpha=0.05, seed=961,
    )
    mc_s_null = simulate_nested_power_cell(
        n_top=6, n_mid_per_top=1, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_top=0.02, var_mid=0.20, var_resid=0.78, var_top_x_trt=0.0,
        effect_sd=0.0, design="within_plate", n_doses=1, trt_resid_var_scale=4.0,
        n_sims=6000, alpha=0.05, seed=962,
    )
    assert abs(js_s["rhoDunnett"] - mc_s["dunnett_rho"]) < 1e-4
    assert abs(js_s["power"] - mc_s["reject_top_level"]) < 0.025
    assert abs(js_s["naiveType1"] - mc_s_null["reject_naive_well"]) < 0.025

    # 2. Multi-site within_plate with trtVarScale=4.0
    js_ms = _run_html_js(
        "computeMultisitePower(4, 2, 1, 3, 0.8, 0.10, 0.0, 0.02, 0.20, 0.68, 0.0, 'within_plate', 0.05, {Wveh: 8, nDoses: 5, trtVarScale: 4.0})"
    )
    mc_ms = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=2, n_mid_per_top=1, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
        var_site=0.10, var_top=0.02, var_mid=0.20, var_resid=0.68, effect_sd=0.8,
        design="within_plate", var_site_x_trt=0.0, var_top_x_trt=0.0,
        n_doses=5, trt_resid_var_scale=4.0, n_sims=6000, alpha=0.05, seed=963,
    )
    assert abs(js_ms["rhoDunnett"] - mc_ms["dunnett_rho"]) < 1e-4
    assert abs(js_ms["power"] - mc_ms["reject_site_level"]) < 0.025

    # 3. Exact unpaired multi-dose Satterthwaite df_pool parity (K=4, D=5, rho=0.5 -> dfPool == 10.0)
    js_ut = _run_html_js(
        "computeCellPower(4, 2, 6, 1.2, 0.45, 0.15, 0.40, 0.0, 'unpaired_top', 0.05, {nDoses: 5})"
    )
    mc_ut = simulate_nested_power_cell(
        n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_top=0.45, var_mid=0.15, var_resid=0.40,
        effect_sd=1.2, design="unpaired_top", n_doses=5, n_sims=6000, alpha=0.05, seed=964,
    )
    assert np.isclose(js_ut["dfPool"], mc_ut["dunnett_df_pooled"], atol=1e-6)
    assert np.isclose(js_ut["dfPool"], 10.0, atol=1e-6)
    assert abs(js_ut["power"] - mc_ut["reject_top_level"]) < 0.030

    js_us = _run_html_js(
        "computeMultisitePower(4, 2, 2, 6, 1.2, 0.20, 0.0, 0.20, 0.20, 0.40, 0.0, 'unpaired_site', 0.05, {nDoses: 5})"
    )
    mc_us = simulate_multisite_power_cell(
        n_sites=4, n_top_per_site=2, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
        var_site=0.20, var_top=0.20, var_mid=0.20, var_resid=0.40,
        effect_sd=1.2, design="unpaired_site", n_doses=5, n_sims=6000, alpha=0.05, seed=965,
    )
    assert np.isclose(js_us["dfPool"], mc_us["dunnett_df_pooled"], atol=1e-6)
    assert np.isclose(js_us["dfPool"], 10.0, atol=1e-6)
    assert abs(js_us["power"] - mc_us["reject_site_level"]) < 0.030


def test_html_unbalanced_multisite_multidose_dunnett_exact_imhof_all_designs():
    """Verify exact generalized Imhof (1961) D-arm pooled-SE Dunnett power & 1-arm null
    rejection in docs/index.html matches Python Monte Carlo across ALL 3 unbalanced multi-site
    designs (within_plate, between_plate, unpaired_site), including exact per-site rho parity
    and dropout-survival mixture under D=5.
    """
    cases = [
        (
            "within_plate",
            dict(
                n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 2, 2, 3],
                n_wells_per_cond_per_mid=6, var_site=0.15, var_top=0.015, var_mid=0.528,
                var_resid=0.457, var_site_x_trt=0.05, var_top_x_trt=0.05,
                n_doses=5, dose_interaction_corr=0.3, well_dropout_rate=0.0,
            ),
        ),
        (
            "between_plate",
            dict(
                n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 1, 2, 4],
                n_wells_per_cond_per_mid=6, var_site=0.15, var_top=0.015, var_mid=0.528,
                var_resid=0.457, var_site_x_trt=0.05, var_top_x_trt=0.05,
                n_doses=5, dose_interaction_corr=0.0, well_dropout_rate=0.0,
            ),
        ),
        (
            "unpaired_site",
            dict(
                n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 2, 2, 3],
                n_wells_per_cond_per_mid=6, var_site=0.25, var_top=0.15, var_mid=0.25,
                var_resid=0.35, var_site_x_trt=0.10, var_top_x_trt=0.05,
                n_doses=5, dose_interaction_corr=0.0, well_dropout_rate=0.0,
            ),
        ),
        (
            "between_plate",
            dict(
                n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 1, 2, 4],
                n_wells_per_cond_per_mid=2, var_site=0.15, var_top=0.015, var_mid=0.528,
                var_resid=0.457, var_site_x_trt=0.05, var_top_x_trt=0.05,
                n_doses=5, dose_interaction_corr=0.0, well_dropout_rate=0.25,
            ),
        ),
    ]
    for idx, (design, kw) in enumerate(cases):
        mc_alt = simulate_multisite_power_cell(effect_sd=1.0, design=design, n_sims=6000, seed=970 + 2 * idx, **kw)
        mc_nul = simulate_multisite_power_cell(effect_sd=0.0, design=design, n_sims=6000, seed=971 + 2 * idx, **kw)
        js_expr = (
            f"computeMultisitePower({kw['n_sites']}, {json.dumps(kw['n_top_per_site'])}, "
            f"{json.dumps(kw['n_mid_per_top'])}, {kw['n_wells_per_cond_per_mid']}, 1.0, "
            f"{kw['var_site']}, {kw['var_site_x_trt']}, {kw['var_top']}, {kw['var_mid']}, "
            f"{kw['var_resid']}, {kw['var_top_x_trt']}, '{design}', 0.05, "
            f"{{nDoses: {kw['n_doses']}, doseCorr: {kw['dose_interaction_corr']}, dropout: {kw['well_dropout_rate']}}})"
        )
        js = _run_html_js(js_expr)
        assert js["isBalanced"] is False
        if kw["well_dropout_rate"] == 0.0:
            assert abs(js["rhoDunnett"] - mc_alt["dunnett_rho"]) < 1e-4
        assert abs(js["power"] - mc_alt["reject_site_level"]) < 0.025, (
            f"{design} dropout={kw['well_dropout_rate']}: JS={js['power']:.4f} vs MC={mc_alt['reject_site_level']:.4f}"
        )
        assert abs(js["siteNullType1"] - mc_nul["reject_site_level"]) < 0.015, (
            f"{design} null: JS={js['siteNullType1']:.4f} vs MC={mc_nul['reject_site_level']:.4f}"
        )


