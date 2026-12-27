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
