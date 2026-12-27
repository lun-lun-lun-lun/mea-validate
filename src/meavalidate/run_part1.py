"""Run all Part 1 analyses (FDA March 2026 NAMs / ISTAND DDT-IST-000074 empirical
variance components, multi-DIV EPA vehicle trajectory, stratified effect-size
distributions, nested Monte Carlo power & Type-I error simulations including exact
balanced REML LMM inference, and exact reference-panel CI tables).

Usage:
    meavalidate-part1 --data-root ~/pharma_data --out-dir results/part1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from meavalidate.loaders import (
    DEFAULT_DATA_ROOT,
    canonicalize_epa_chemical,
    load_epa_auc_tcplfit2,
    load_epa_dnt_reference_list,
    load_epa_nfa_div12,
    load_epa_nfa_well_tables,
    load_epa_zprime_tables,
    load_kapucu_meartools,
    load_kosnik_2020_tables,
    load_kosnik_acute_mea,
    load_pavlinek_development_nap,
    load_pavlinek_e2,
)
from meavalidate.variance_power import (
    bootstrap_variance_components,
    build_reference_panel_ci_table,
    fit_reml_variance_components,
    simulate_nested_power_cell,
)


def _safe_log1p(series: pd.Series) -> pd.Series:
    return np.log1p(np.maximum(pd.to_numeric(series, errors="coerce"), 0.0))


def _fit_one_vc_task(args):
    if len(args) == 7:
        df, y_col, fixed_cols, vc_cols, label, n_boot, seed = args
        comp_sums = None
    else:
        df, y_col, fixed_cols, vc_cols, label, n_boot, seed, comp_sums = args
    fit = fit_reml_variance_components(
        df, y_col=y_col, fixed_cols=fixed_cols, vc_cols=vc_cols,
        endpoint_label=label, cross_check_statsmodels=True,
    )
    ci = bootstrap_variance_components(
        df, y_col=y_col, fixed_cols=fixed_cols, vc_cols=vc_cols,
        fit_res=fit, n_boot=n_boot, seed=seed, composite_sums=comp_sums,
    ) if n_boot > 0 else {}
    return fit, ci


def run_pavlinek_variance(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_boot: int = 500,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("=== 1A. Pavlinek 2026: 6-line human baseline variance decomposition ===")
    df = load_pavlinek_development_nap(data_root)
    df["log1p_mfr"] = _safe_log1p(df["Mean Firing Rate (Hz)"])
    df["log1p_burst_freq"] = _safe_log1p(df["Burst Frequency - Avg (Hz)"])
    df["burst_pct"] = pd.to_numeric(df["Burst Percentage - Avg"], errors="coerce")
    df["log1p_burst_dur"] = _safe_log1p(df["Burst Duration - Avg (sec)"])
    # 'Synchrony Index' has N=0 non-null rows; use Axion's populated synchrony column.
    df["area_norm_xcorr"] = pd.to_numeric(df["Area Under Normalized Cross-Correlation"], errors="coerce")
    df["n_active_electrodes"] = pd.to_numeric(df["Number of Active Electrodes"], errors="coerce")
    df["nap_eglob"] = pd.to_numeric(df["Eglob"], errors="coerce")
    df["nap_cc"] = pd.to_numeric(df["CC"], errors="coerce")

    endpoints = [
        ("log1p_mfr", "Primary", n_boot),
        ("log1p_burst_freq", "Primary", n_boot),
        ("burst_pct", "Primary", n_boot),
        ("log1p_burst_dur", "Primary", n_boot),
        ("area_norm_xcorr", "Primary", n_boot),
        ("n_active_electrodes", "Secondary", min(n_boot, 200)),
        ("nap_eglob", "Secondary", min(n_boot, 200)),
        ("nap_cc", "Secondary", min(n_boot, 200)),
    ]
    vc_cols = ["donor_line", "batch_uid", "plate_number", "well_uid"]
    pav_comp = {"batch_plus_plate": ["batch_uid", "plate_number"], "non_well_total": vc_cols}
    tasks = [
        (df, col, ["age_DPD"], vc_cols, col, nb, 20261218 + i, pav_comp)
        for i, (col, _, nb) in enumerate(endpoints)
    ]

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        futs = [(ep, ex.submit(_fit_one_vc_task, task)) for ep, task in zip(endpoints, tasks)]
        for (col, tier, nb), fut in futs:
            fit, ci = fut.result()
            row = {
                "dataset": "Pavlinek_2026_6line_dev",
                "endpoint": col,
                "tier": tier,
                "n_obs": fit.n_obs,
                "n_donors": fit.group_counts.get("donor_line", 0),
                "n_batches": fit.group_counts.get("batch_uid", 0),
                "n_plates": fit.group_counts.get("plate_number", 0),
                "n_wells": fit.group_counts.get("well_uid", 0),
                "total_var": fit.total_var,
                "reml_loglik": fit.reml_loglik,
                "converged": fit.converged,
                "sm_converged": fit.statsmodels_converged,
                "sm_loglik": fit.statsmodels_loglik,
                "sm_n_warnings": len(fit.statsmodels_warnings or []),
                "n_boot": nb,
                "icc_non_well_total": 1.0 - fit.iccs["residual"],
                "icc_non_well_total_ci_lo": ci["non_well_total"][0] if "non_well_total" in ci else np.nan,
                "icc_non_well_total_ci_hi": ci["non_well_total"][1] if "non_well_total" in ci else np.nan,
                "icc_batch_plus_plate": fit.iccs["batch_uid"] + fit.iccs["plate_number"],
                "icc_batch_plus_plate_ci_lo": ci["batch_plus_plate"][0] if "batch_plus_plate" in ci else np.nan,
                "icc_batch_plus_plate_ci_hi": ci["batch_plus_plate"][1] if "batch_plus_plate" in ci else np.nan,
            }
            for k in fit.vc_names:
                row[f"var_{k}"] = fit.variances[k]
                row[f"icc_{k}"] = fit.iccs[k]
                if k in ci:
                    row[f"icc_{k}_ci_lo"] = ci[k][0]
                    row[f"icc_{k}_ci_hi"] = ci[k][1]
                if fit.statsmodels_variances is not None and k in fit.statsmodels_variances:
                    row[f"sm_var_{k}"] = fit.statsmodels_variances[k]
            rows.append(row)
            print(
                f"  {col:<20} N={fit.n_obs:3d} | ICC donor={fit.iccs['donor_line']:.3f} "
                f"batch={fit.iccs['batch_uid']:.3f} plate={fit.iccs['plate_number']:.3f} "
                f"well={fit.iccs['well_uid']:.3f} resid={fit.iccs['residual']:.3f} "
                f"| LL ours={fit.reml_loglik:.2f} vs sm={fit.statsmodels_loglik:.2f}"
            )
    df_full = pd.DataFrame(rows)
    df_full.to_csv(out_dir / "pavlinek_variance_components.csv", index=False)

    # Mature-age cross-section (age_DPD == 29, all 6 lines present, no repeated-age correlation)
    print("=== 1B. Pavlinek 2026: Age-29 cross-section (no repeated-age correlation) ===")
    df29 = df[df["age_DPD"] == 29].copy()
    vc29 = ["donor_line", "batch_uid", "plate_number"]
    pav29_comp = {"batch_plus_plate": ["batch_uid", "plate_number"], "non_well_total": vc29}
    rows29 = []
    for col, _, _ in endpoints[:5]:
        fit = fit_reml_variance_components(df29, y_col=col, fixed_cols=[], vc_cols=vc29, endpoint_label=col)
        ci = bootstrap_variance_components(
            df29, y_col=col, fixed_cols=[], vc_cols=vc29, fit_res=fit, n_boot=n_boot, seed=2026,
            composite_sums=pav29_comp,
        )
        r29 = {
            "dataset": "Pavlinek_2026_age29",
            "endpoint": col,
            "n_obs": fit.n_obs,
            "n_donors": fit.group_counts.get("donor_line", 0),
            "n_batches": fit.group_counts.get("batch_uid", 0),
            "n_plates": fit.group_counts.get("plate_number", 0),
            "total_var": fit.total_var,
            "reml_loglik": fit.reml_loglik,
            "converged": fit.converged,
            "icc_non_well_total": 1.0 - fit.iccs["residual"],
            "icc_non_well_total_ci_lo": ci["non_well_total"][0],
            "icc_non_well_total_ci_hi": ci["non_well_total"][1],
            "icc_batch_plus_plate": fit.iccs["batch_uid"] + fit.iccs["plate_number"],
            "icc_batch_plus_plate_ci_lo": ci["batch_plus_plate"][0],
            "icc_batch_plus_plate_ci_hi": ci["batch_plus_plate"][1],
        }
        for k in fit.vc_names:
            r29[f"var_{k}"] = fit.variances[k]
            r29[f"icc_{k}"] = fit.iccs[k]
            r29[f"icc_{k}_ci_lo"] = ci[k][0]
            r29[f"icc_{k}_ci_hi"] = ci[k][1]
        rows29.append(r29)
        print(
            f"  [DPD29] {col:<18} N={fit.n_obs:3d} | ICC donor={fit.iccs['donor_line']:.3f} "
            f"batch={fit.iccs['batch_uid']:.3f} plate={fit.iccs['plate_number']:.3f} "
            f"non-well={r29['icc_non_well_total']:.3f} resid={fit.iccs['residual']:.3f}"
        )
    df_age29 = pd.DataFrame(rows29)
    df_age29.to_csv(out_dir / "pavlinek_age29_variance_components.csv", index=False)

    # Pavlinek E2 donor-by-treatment variance — strictly filtered to measurement == 'treated'
    # (audit fix: 408/744 rows are untreated pre-drug baselines; H1 & SCT_b2 have 0 treated rows)
    print("=== 1C. Pavlinek 2026 E2: 3 treated donor lines (measurement == 'treated' + paired delta) ===")
    e2_all = load_pavlinek_e2(data_root, measurement=None)
    e2_audit = {
        "total_rows": int(len(e2_all)),
        "baseline_rows": int((e2_all["measurement"] == "baseline").sum()),
        "treated_rows": int((e2_all["measurement"] == "treated").sum()),
        "donors_in_raw_table": sorted(e2_all["donor_line"].unique().tolist()),
        "donors_with_treated_rows": sorted(
            e2_all[e2_all["measurement"] == "treated"]["donor_line"].unique().tolist()
        ),
        "baseline_only_batches": sorted(
            set(e2_all["batch_uid"].unique()) - set(e2_all[e2_all["measurement"] == "treated"]["batch_uid"].unique())
        ),
        "duplicate_well_day_meas_rows": int(e2_all["is_duplicate_well_day_meas"].sum()),
    }
    (out_dir / "pavlinek_e2_design_audit.json").write_text(json.dumps(e2_audit, indent=2), encoding="utf-8")

    e2 = e2_all[e2_all["measurement"] == "treated"].copy()
    bl = e2_all[(e2_all["measurement"] == "baseline") & (~e2_all["is_duplicate_well_day_meas"])].copy()

    def _add_e2_metrics(frame: pd.DataFrame) -> pd.DataFrame:
        frame["log1p_mfr"] = _safe_log1p(frame["Mean Firing Rate (Hz)"])
        frame["log1p_burst_freq"] = _safe_log1p(frame["Burst Frequency - Avg (Hz)"])
        frame["burst_pct"] = pd.to_numeric(frame["Burst Percentage - Avg"], errors="coerce")
        frame["log1p_burst_dur"] = _safe_log1p(frame["Burst Duration - Avg (sec)"])
        frame["area_norm_xcorr"] = pd.to_numeric(frame["Area Under Normalized Cross-Correlation"], errors="coerce")
        frame["donor_x_e2"] = frame["donor_line"] + "_" + frame["treatment_clean"]
        return frame

    e2 = _add_e2_metrics(e2)
    bl = _add_e2_metrics(bl)
    e2_cols = ["log1p_mfr", "log1p_burst_freq", "burst_pct", "log1p_burst_dur", "area_norm_xcorr"]
    paired = e2.merge(
        bl[["well_uid", "treatment_day"] + e2_cols],
        on=["well_uid", "treatment_day"],
        suffixes=("", "_bl"),
        how="inner",
    )
    for col in e2_cols:
        paired[f"delta_{col}"] = paired[col] - paired[f"{col}_bl"]

    e2_rows = []
    vc_e2 = ["donor_line", "batch_uid", "well_uid", "donor_x_e2"]
    for col in e2_cols:
        fit = fit_reml_variance_components(
            e2, y_col=col, fixed_cols=["is_e2", "treatment_day"], vc_cols=vc_e2, endpoint_label=col
        )
        r = {
            "dataset": "Pavlinek_2026_E2_3treated_lines",
            "analysis": "treated_only",
            "endpoint": col,
            "n_obs": fit.n_obs,
            "n_donors": fit.group_counts.get("donor_line", 0),
            "n_batches": fit.group_counts.get("batch_uid", 0),
            "n_wells": fit.group_counts.get("well_uid", 0),
            "beta_E2": fit.fixed_effects.get("is_e2_1", fit.fixed_effects.get("is_e2", np.nan)),
            "total_var": fit.total_var,
            "reml_loglik": fit.reml_loglik,
            "converged": fit.converged,
        }
        for k in fit.vc_names:
            r[f"var_{k}"] = fit.variances[k]
            r[f"icc_{k}"] = fit.iccs[k]
        e2_rows.append(r)
        print(
            f"  [E2 treated, 3 donors] {col:<18} N={fit.n_obs:3d} beta={r['beta_E2']:+.4f} | "
            f"ICC donor={fit.iccs['donor_line']:.3f} batch={fit.iccs['batch_uid']:.3f} "
            f"donor*E2={fit.iccs['donor_x_e2']:.3f} well={fit.iccs['well_uid']:.3f} resid={fit.iccs['residual']:.3f}"
        )

        # Paired (treated - baseline) delta fit
        fit_d = fit_reml_variance_components(
            paired, y_col=f"delta_{col}", fixed_cols=["is_e2", "treatment_day"],
            vc_cols=vc_e2, endpoint_label=f"delta_{col}",
        )
        rd = {
            "dataset": "Pavlinek_2026_E2_3treated_lines",
            "analysis": "paired_treated_minus_baseline",
            "endpoint": col,
            "n_obs": fit_d.n_obs,
            "n_donors": fit_d.group_counts.get("donor_line", 0),
            "n_batches": fit_d.group_counts.get("batch_uid", 0),
            "n_wells": fit_d.group_counts.get("well_uid", 0),
            "beta_E2": fit_d.fixed_effects.get("is_e2_1", fit_d.fixed_effects.get("is_e2", np.nan)),
            "total_var": fit_d.total_var,
            "reml_loglik": fit_d.reml_loglik,
            "converged": fit_d.converged,
        }
        for k in fit_d.vc_names:
            rd[f"var_{k}"] = fit_d.variances[k]
            rd[f"icc_{k}"] = fit_d.iccs[k]
        e2_rows.append(rd)

    df_e2 = pd.DataFrame(e2_rows)
    df_e2.to_csv(out_dir / "pavlinek_e2_donor_interaction.csv", index=False)

    # 1D. Pavlinek design-connectivity & batch-vs-plate identifiability audit
    print("=== 1D. Pavlinek 2026: Bipartite Connectivity & Batch-vs-Plate Identifiability Audit ===")
    adj: Dict[str, set] = {}
    for d_id, p_id in zip(df["donor_line"].astype(str), df["plate_number"].astype(str)):
        dn, pn = f"D:{d_id}", f"P:{p_id}"
        adj.setdefault(dn, set()).add(pn)
        adj.setdefault(pn, set()).add(dn)
    seen = set()
    components: List[Dict[str, List[str]]] = []
    for node in sorted(adj):
        if node in seen:
            continue
        comp_d, comp_p = [], []
        stack = [node]
        seen.add(node)
        while stack:
            cur = stack.pop()
            if cur.startswith("D:"):
                comp_d.append(cur[2:])
            else:
                comp_p.append(cur[2:])
            for nb_node in adj[cur]:
                if nb_node not in seen:
                    seen.add(nb_node)
                    stack.append(nb_node)
        components.append({"donors": sorted(comp_d), "plates": sorted(comp_p)})
    components.sort(key=lambda c: -len(c["donors"]))
    comp1_donors = set(components[0]["donors"])

    ident_rows = []
    df_c1 = df[df["donor_line"].isin(comp1_donors)].copy()
    df29_c1 = df29[df29["donor_line"].isin(comp1_donors)].copy()
    for col, _, _ in endpoints[:5]:
        # All-ages: full 4-level vs Component-1-only 4-level vs collapsed 3-level (dropping plate_number)
        f_full = fit_reml_variance_components(df, col, ["age_DPD"], vc_cols, endpoint_label=f"{col}_full")
        f_c1 = fit_reml_variance_components(df_c1, col, ["age_DPD"], vc_cols, endpoint_label=f"{col}_comp1")
        f_col3 = fit_reml_variance_components(
            df, col, ["age_DPD"], ["donor_line", "batch_uid", "well_uid"], endpoint_label=f"{col}_noplate"
        )
        ci_full = df_full[df_full["endpoint"] == col].iloc[0]
        lrt_all = max(0.0, 2.0 * (f_full.reml_loglik - f_col3.reml_loglik))
        for model_tag, f_obj, lrt_v in [
            ("all_ages_full_4level_crossed", f_full, lrt_all),
            ("all_ages_component1_connected", f_c1, np.nan),
            ("all_ages_collapsed_no_plate", f_col3, 0.0),
        ]:
            bp = f_obj.iccs.get("batch_uid", 0.0) + f_obj.iccs.get("plate_number", 0.0)
            ident_rows.append({
                "subset": "all_ages",
                "model": model_tag,
                "endpoint": col,
                "n_obs": f_obj.n_obs,
                "n_donors": f_obj.group_counts.get("donor_line", 0),
                "n_plates": f_obj.group_counts.get("plate_number", 0),
                "reml_loglik": f_obj.reml_loglik,
                "lrt_vs_no_plate": lrt_v,
                "icc_donor": f_obj.iccs.get("donor_line", 0.0),
                "icc_batch": f_obj.iccs.get("batch_uid", 0.0),
                "icc_plate": f_obj.iccs.get("plate_number", 0.0),
                "icc_batch_plus_plate": bp,
                "icc_batch_plus_plate_ci_lo": float(ci_full["icc_batch_plus_plate_ci_lo"]) if model_tag == "all_ages_full_4level_crossed" else np.nan,
                "icc_batch_plus_plate_ci_hi": float(ci_full["icc_batch_plus_plate_ci_hi"]) if model_tag == "all_ages_full_4level_crossed" else np.nan,
                "icc_non_well_total": 1.0 - f_obj.iccs["residual"],
            })

        # Age-29 cross-section: full vs Component-1-only vs collapsed (no plate)
        f29_full = fit_reml_variance_components(df29, col, [], vc29, endpoint_label=f"{col}_29_full")
        f29_c1 = fit_reml_variance_components(df29_c1, col, [], vc29, endpoint_label=f"{col}_29_comp1")
        f29_col = fit_reml_variance_components(df29, col, [], ["donor_line", "batch_uid"], endpoint_label=f"{col}_29_noplate")
        ci29_full = df_age29[df_age29["endpoint"] == col].iloc[0]
        lrt_29 = max(0.0, 2.0 * (f29_full.reml_loglik - f29_col.reml_loglik))
        for model_tag, f_obj, lrt_v in [
            ("age29_full_3level_crossed", f29_full, lrt_29),
            ("age29_component1_connected", f29_c1, np.nan),
            ("age29_collapsed_no_plate", f29_col, 0.0),
        ]:
            bp = f_obj.iccs.get("batch_uid", 0.0) + f_obj.iccs.get("plate_number", 0.0)
            ident_rows.append({
                "subset": "age_DPD_29",
                "model": model_tag,
                "endpoint": col,
                "n_obs": f_obj.n_obs,
                "n_donors": f_obj.group_counts.get("donor_line", 0),
                "n_plates": f_obj.group_counts.get("plate_number", 0),
                "reml_loglik": f_obj.reml_loglik,
                "lrt_vs_no_plate": lrt_v,
                "icc_donor": f_obj.iccs.get("donor_line", 0.0),
                "icc_batch": f_obj.iccs.get("batch_uid", 0.0),
                "icc_plate": f_obj.iccs.get("plate_number", 0.0),
                "icc_batch_plus_plate": bp,
                "icc_batch_plus_plate_ci_lo": float(ci29_full["icc_batch_plus_plate_ci_lo"]) if model_tag == "age29_full_3level_crossed" else np.nan,
                "icc_batch_plus_plate_ci_hi": float(ci29_full["icc_batch_plus_plate_ci_hi"]) if model_tag == "age29_full_3level_crossed" else np.nan,
                "icc_non_well_total": 1.0 - f_obj.iccs["residual"],
            })

    df_ident = pd.DataFrame(ident_rows)
    df_ident.to_csv(out_dir / "pavlinek_identifiability_audit.csv", index=False)

    sub_f29 = df_ident[df_ident["model"] == "age29_full_3level_crossed"]
    sub_c29 = df_ident[df_ident["model"] == "age29_component1_connected"]
    conn_meta = {
        "n_bipartite_components": len(components),
        "components": components,
        "age29_full_median_non_well_icc": float(sub_f29["icc_non_well_total"].median()),
        "age29_component1_median_non_well_icc": float(sub_c29["icc_non_well_total"].median()),
        "age29_full_median_batch_plus_plate": float(sub_f29["icc_batch_plus_plate"].median()),
        "age29_component1_median_batch_plus_plate": float(sub_c29["icc_batch_plus_plate"].median()),
        "max_lrt_plate_addition_all_ages": float(df_ident[df_ident["model"] == "all_ages_full_4level_crossed"]["lrt_vs_no_plate"].max()),
        "max_lrt_plate_addition_age29": float(sub_f29["lrt_vs_no_plate"].max()),
    }
    (out_dir / "pavlinek_design_connectivity.json").write_text(json.dumps(conn_meta, indent=2), encoding="utf-8")
    print(
        f"  Connected components={len(components)} | DPD29 non-well median: full={conn_meta['age29_full_median_non_well_icc']:.3f} "
        f"vs Comp1-only={conn_meta['age29_component1_median_non_well_icc']:.3f} | max LRT(plate)={conn_meta['max_lrt_plate_addition_all_ages']:.4f}"
    )
    return df_full, df_age29, df_e2


def run_epa_vehicle_variance(data_root: pathlib.Path, out_dir: pathlib.Path, n_boot: int = 500) -> pd.DataFrame:
    print("\n=== 2A. EPA ToxCast MEA NFA: DIV-12 Vehicle Control Variance Decomposition (166 plates, 45 dates) ===")
    df = load_epa_nfa_div12(data_root)
    veh = df[df["wllt"] == "n"].copy()

    # Exact EPA acnm column names (audit fix: mutual_information_norm & correlation_coefficient_mean)
    primary_acnms = {
        "firing_rate_mean",
        "burst_rate",
        "per_burst_spike_percent",
        "burst_duration_mean",
        "mutual_information_norm",
        "correlation_coefficient_mean",
    }
    log1p_acnms = {
        "firing_rate_mean",
        "burst_rate",
        "burst_duration_mean",
        "interburst_interval_mean",
        "per_burst_interspike_interval",
        "network_spike_number",
        "network_spike_peak",
        "spike_duration_mean",
        "network_spike_duration_std",
        "per_network_spike_spike_number_mean",
        "inter_network_spike_interval_mean",
    }

    acnms = sorted(veh["acnm"].unique())
    missing_p = primary_acnms - set(acnms)
    missing_l = log1p_acnms - set(acnms)
    if missing_p or missing_l:
        raise RuntimeError(f"EPA acnm name mismatch! missing primary={missing_p}, missing log1p={missing_l}")

    tasks = []
    meta = []
    epa_comp = {"non_well_total": ["date", "plate_id"]}
    for i, acnm in enumerate(acnms):
        sub = veh[veh["acnm"] == acnm].dropna(subset=["rval"]).copy()
        is_prim = acnm in primary_acnms
        nb = n_boot if is_prim else 0
        tasks.append((sub, "rval", [], ["date", "plate_id"], f"{acnm}__raw", nb, 3000 + i, epa_comp))
        meta.append((acnm, "raw", "Primary" if is_prim else "Secondary", nb))
        if acnm in log1p_acnms:
            sub_log = sub.copy()
            sub_log["rval_log1p"] = _safe_log1p(sub_log["rval"])
            tasks.append((sub_log, "rval_log1p", [], ["date", "plate_id"], f"{acnm}__log1p", nb, 4000 + i, epa_comp))
            meta.append((acnm, "log1p", "Primary" if is_prim else "Secondary", nb))

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        futs = [(m_info, ex.submit(_fit_one_vc_task, task)) for m_info, task in zip(meta, tasks)]
        for (acnm, scale, tier, nb), fut in futs:
            fit, ci = fut.result()
            row = {
                "dataset": "EPA_NFA_DIV12_vehicle",
                "endpoint": acnm,
                "scale": scale,
                "tier": tier,
                "n_obs": fit.n_obs,
                "n_dates": fit.group_counts.get("date", 0),
                "n_plates": fit.group_counts.get("plate_id", 0),
                "total_var": fit.total_var,
                "reml_loglik": fit.reml_loglik,
                "converged": fit.converged,
                "sm_converged": fit.statsmodels_converged,
                "sm_loglik": fit.statsmodels_loglik,
                "sm_n_warnings": len(fit.statsmodels_warnings or []),
                "n_boot": nb,
                "icc_non_well_total": fit.iccs["date"] + fit.iccs["plate_id"],
                "icc_non_well_total_ci_lo": ci["non_well_total"][0] if "non_well_total" in ci else np.nan,
                "icc_non_well_total_ci_hi": ci["non_well_total"][1] if "non_well_total" in ci else np.nan,
            }
            for k in fit.vc_names:
                row[f"var_{k}"] = fit.variances[k]
                row[f"icc_{k}"] = fit.iccs[k]
                if k in ci:
                    row[f"icc_{k}_ci_lo"] = ci[k][0]
                    row[f"icc_{k}_ci_hi"] = ci[k][1]
                if fit.statsmodels_variances is not None and k in fit.statsmodels_variances:
                    row[f"sm_var_{k}"] = fit.statsmodels_variances[k]
            rows.append(row)
            if tier == "Primary":
                ci_str = (
                    f"date[{ci['date'][0]:.3f},{ci['date'][1]:.3f}] "
                    f"plate[{ci['plate_id'][0]:.3f},{ci['plate_id'][1]:.3f}]"
                    if "date" in ci else ""
                )
                print(
                    f"  {acnm:<30} ({scale:<5}) N={fit.n_obs:3d} | ICC date={fit.iccs['date']:.3f} "
                    f"plate={fit.iccs['plate_id']:.3f} non-well={row['icc_non_well_total']:.3f} {ci_str}"
                )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "epa_vehicle_variance_components.csv", index=False)

    # Official EPA Z'-factor summary
    zp = load_epa_zprime_tables(data_root)
    zp.to_csv(out_dir / "epa_official_zprime_summary.csv", index=False)

    # 2B. Multi-DIV (DIV 5, 7, 9, 12) QC-passed vehicle variance trajectory from input_data/*_parameters_by_DIV.csv
    print("\n=== 2B. EPA ToxCast MEA NFA: Multi-DIV (DIV 5/7/9/12) QC-Passed Vehicle Variance Trajectory ===")
    wt = load_epa_nfa_well_tables(data_root)
    wt_veh = wt[wt["dose"] == 0].copy()
    div_metrics = [
        ("meanfiringrate", True, "firing_rate_mean"),
        ("burst.per.min", True, "burst_rate"),
        ("per.spikes.in.burst", False, "per_burst_spike_percent"),
        ("mean.dur", True, "burst_duration_mean"),
        ("mi", False, "mutual_information_norm"),
        ("r", False, "correlation_coefficient_mean"),
    ]
    mdiv_rows = []
    for div_val in sorted(wt_veh["DIV"].dropna().unique()):
        sub_d = wt_veh[wt_veh["DIV"] == div_val].copy()
        for raw_col, do_log, canon_name in div_metrics:
            if raw_col not in sub_d.columns:
                continue
            ycol = f"_y_{raw_col}"
            sub_d[ycol] = _safe_log1p(sub_d[raw_col]) if do_log else pd.to_numeric(sub_d[raw_col], errors="coerce")
            valid = sub_d.dropna(subset=[ycol])
            if len(valid) < 20 or valid[ycol].std() <= 1e-12:
                continue
            fit = fit_reml_variance_components(
                valid, y_col=ycol, fixed_cols=[], vc_cols=["date", "plate_id"],
                endpoint_label=f"DIV{int(div_val)}_{canon_name}", cross_check_statsmodels=False,
            )
            mdiv_rows.append({
                "DIV": int(div_val),
                "endpoint": canon_name,
                "scale": "log1p" if do_log else "raw",
                "n_obs": fit.n_obs,
                "n_dates": fit.group_counts.get("date", 0),
                "n_plates": fit.group_counts.get("plate_id", 0),
                "icc_date": fit.iccs["date"],
                "icc_plate_id": fit.iccs["plate_id"],
                "icc_non_well_total": fit.iccs["date"] + fit.iccs["plate_id"],
                "icc_residual": fit.iccs["residual"],
                "converged": fit.converged,
            })
    mdiv_df = pd.DataFrame(mdiv_rows)
    mdiv_df.to_csv(out_dir / "epa_multidiv_vehicle_variance.csv", index=False)
    piv_mdiv = mdiv_df.pivot(index="endpoint", columns="DIV", values="icc_non_well_total")
    print("  Non-well ICC across developmental DIVs (wllq == 1, dose == 0):")
    print(piv_mdiv.round(3).to_string())
    return res_df


def run_empirical_effect_sizes(data_root: pathlib.Path, out_dir: pathlib.Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== 3. Empirical Pharmacological Effect-Size Distributions (EPA NFA Stratified & Kapucu 2022) ===")
    df = load_epa_nfa_div12(data_root)
    prim = [
        "firing_rate_mean",
        "burst_rate",
        "per_burst_spike_percent",
        "burst_duration_mean",
        "mutual_information_norm",
        "correlation_coefficient_mean",
    ]
    df = df[df["acnm"].isin(prim)].dropna(subset=["rval"]).copy()
    log_set = {"firing_rate_mean", "burst_rate", "burst_duration_mean"}
    df["val"] = np.where(df["acnm"].isin(log_set), np.log1p(np.maximum(df["rval"], 0.0)), df["rval"])

    veh = df[df["wllt"] == "n"]
    veh_stats = veh.groupby(["plate_id", "acnm"])["val"].agg(["mean", "std", "count"]).reset_index()
    veh_stats.columns = ["plate_id", "acnm", "veh_mean", "veh_sd", "veh_n"]
    global_veh_sd = veh.groupby("acnm")["val"].std().to_dict()

    trt = df[df["wllt"] == "t"].merge(veh_stats, on=["plate_id", "acnm"], how="inner")
    trt["shift_sd"] = (trt["val"] - trt["veh_mean"]) / trt["acnm"].map(global_veh_sd)

    # Attach EPA tcplfit2 active-hit status via canonical chemical alias mapping
    auc = load_epa_auc_tcplfit2(data_root)
    auc["chnm_canon"] = auc["chnm"].map(canonicalize_epa_chemical)
    auc["hitcall"] = pd.to_numeric(auc["hitcall"], errors="coerce")
    hit_map = (auc.groupby("chnm_canon")["hitcall"].max() >= 0.9).to_dict()

    grp = trt.groupby(["treatment", "conc", "acnm"]).agg(
        n_wells=("shift_sd", "count"),
        n_plates=("plate_id", "nunique"),
        mean_shift_sd=("shift_sd", "mean"),
        abs_shift_sd=("shift_sd", lambda s: abs(float(np.mean(s)))),
    ).reset_index()
    grp = grp[grp["n_plates"] >= 2].copy()
    grp["chem_canon"] = grp["treatment"].map(canonicalize_epa_chemical)
    grp["is_epa_active"] = grp["chem_canon"].map(hit_map)
    grp.to_csv(out_dir / "epa_empirical_effect_sizes.csv", index=False)

    # Stratified top-concentration summary: Active hits vs Inactive vs All chemicals
    max_conc = grp.groupby(["chem_canon", "acnm"])["conc"].transform("max")
    top_eff = grp[grp["conc"] == max_conc].copy()
    # Deduplicate any dual-named chemical at its max concentration (e.g., Loperamide)
    top_eff = top_eff.groupby(["chem_canon", "acnm"], as_index=False).agg(
        abs_shift_sd=("abs_shift_sd", "mean"),
        mean_shift_sd=("mean_shift_sd", "mean"),
        is_epa_active=("is_epa_active", "first"),
    )

    strat_rows = []
    for stratum, sub_df in [
        ("active_hits_hitcall_ge_0.9", top_eff[top_eff["is_epa_active"] == True]),
        ("inactive_chemicals", top_eff[top_eff["is_epa_active"] == False]),
        ("all_chemicals", top_eff),
    ]:
        print(f"  EPA NFA top-conc |shift_sd| [{stratum}]:")
        for acnm, g in sub_df.groupby("acnm"):
            q25, q50, q75, q90 = np.percentile(g["abs_shift_sd"], [25, 50, 75, 90])
            strat_rows.append({
                "stratum": stratum,
                "endpoint": acnm,
                "n_chemicals": int(len(g)),
                "q25_sd": float(q25),
                "median_sd": float(q50),
                "q75_sd": float(q75),
                "q90_sd": float(q90),
            })
            print(f"    {acnm:<30} n={len(g):3d} | Q25={q25:.2f}  Med={q50:.2f}  Q75={q75:.2f}  Q90={q90:.2f} SD")
    pd.DataFrame(strat_rows).to_csv(out_dir / "epa_effect_size_summary_stratified.csv", index=False)

    # 3B. Kapucu 2022 per-drug Hedges' g vs Control AND paired Pharma - Baseline
    kap = load_kapucu_meartools(data_root)
    kap_rows = []
    for sp in ["hPSC", "Rat"]:
        ph = kap[f"{sp}_Pharma"].copy()
        bl = kap[f"{sp}_Baseline"].copy()
        metrics = [
            ("mfr_active", True),
            ("bursts_per_min", True),
            ("per_spikes_in_burst", False),
            ("mean_dur", True),
            ("sttc", False),
        ]
        merged = ph.merge(bl[["well"] + [m for m, _ in metrics]], on="well", suffixes=("", "_bl"))
        ctrl = merged[merged["treatment"] == "Control"]
        for drug in sorted(merged["treatment"].unique()):
            if drug == "Control":
                continue
            sub = merged[merged["treatment"] == drug]
            for m, do_log in metrics:
                x_d = np.log1p(np.maximum(sub[m].dropna(), 0.0)) if do_log else sub[m].dropna()
                x_c = np.log1p(np.maximum(ctrl[m].dropna(), 0.0)) if do_log else ctrl[m].dropna()
                if len(x_d) >= 2 and len(x_c) >= 2:
                    s_pool = np.sqrt(
                        ((len(x_d) - 1) * x_d.var(ddof=1) + (len(x_c) - 1) * x_c.var(ddof=1))
                        / (len(x_d) + len(x_c) - 2)
                    )
                    J = 1.0 - 3.0 / (4.0 * (len(x_d) + len(x_c) - 2) - 1.0)
                    hedges_g = float(J * (x_d.mean() - x_c.mean()) / s_pool) if s_pool > 0 else float("nan")
                else:
                    hedges_g = float("nan")
                pair = sub[[m, f"{m}_bl"]].dropna()
                if len(pair) >= 2:
                    v1 = np.log1p(np.maximum(pair[m], 0.0)) if do_log else pair[m]
                    v0 = np.log1p(np.maximum(pair[f"{m}_bl"], 0.0)) if do_log else pair[f"{m}_bl"]
                    diff = v1 - v0
                    bl_sd = float(
                        (np.log1p(np.maximum(bl[m].dropna(), 0.0)) if do_log else bl[m].dropna()).std(ddof=1)
                    )
                    paired_sd = float(diff.mean() / bl_sd) if bl_sd > 0 else float("nan")
                else:
                    paired_sd = float("nan")
                kap_rows.append({
                    "species": sp,
                    "drug": drug,
                    "metric": m,
                    "n_drug_wells": len(x_d),
                    "n_ctrl_wells": len(x_c),
                    "hedges_g_vs_ctrl": hedges_g,
                    "paired_delta_in_bl_sd": paired_sd,
                })
    kap_eff_df = pd.DataFrame(kap_rows)
    kap_eff_df.to_csv(out_dir / "kapucu_empirical_effect_sizes.csv", index=False)
    print(
        f"  Kapucu 2022 median |Hedges' g| vs Control across 5 drugs x 5 metrics: "
        f"hPSC={kap_eff_df[kap_eff_df['species']=='hPSC']['hedges_g_vs_ctrl'].abs().median():.2f}, "
        f"Rat={kap_eff_df[kap_eff_df['species']=='Rat']['hedges_g_vs_ctrl'].abs().median():.2f}"
    )
    return grp, kap_eff_df


def _anchor_preserving_median_nonwell(
    top_vals: pd.Series,
    mid_vals: pd.Series,
    resid_vals: pd.Series,
) -> Tuple[float, float, float, float]:
    """Compute a consistent 3-component variance anchor (var_top, var_mid, var_resid)
    such that var_top + var_mid == median(1 - icc_residual) exactly and top:mid matches
    their median ratio. Avoids the median(A) + median(B) != median(A + B) artifact.
    """
    med_resid = float(resid_vals.median())
    med_non_well = max(1.0 - med_resid, 0.0)
    med_top = float(top_vals.median())
    med_mid = float(mid_vals.median())
    denom = med_top + med_mid
    if denom > 0:
        v_top = med_non_well * (med_top / denom)
        v_mid = med_non_well * (med_mid / denom)
    else:
        v_top, v_mid = 0.0, 0.0
    v_res = 1.0 - v_top - v_mid
    return v_top, v_mid, v_res, med_non_well


def run_kosnik_acute_part1(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_boot: int = 500,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Stratified Part 1 REML variance & convulsant-heterogeneity analysis on US EPA Kosnik 2020 acute MEA.

    Never pooled with EPA developmental NFA or Pavlinek human organoids. Uses ``plate_uid = Date + '__' + PlateID``
    to prevent conflating washed/reused Axion MEA hardware plates across separate recording dates.
    """
    acute_dir = data_root / "kosnik_2020_epa_acute" / "MEA_Data"
    if not (acute_dir / "MEA_Data_Input.csv").exists():
        print("\n=== 2C. EPA Kosnik 2020 Acute MEA not found under data_root; skipping ===")
        return None, None

    print("\n=== 2C. US EPA Kosnik 2020 Acute Rat Cortical MEA: Stratified Variance & BIC Heterogeneity ===")
    df = load_kosnik_acute_mea(data_root, min_active_electrodes=10)
    endpoints = [
        ("log1p_mfr", "MEA_MEAN_FIRING_RATE_HZ", True),
        ("log1p_burst_freq", "MEA_BURST_FREQUENCY_AVG_(HZ)", True),
        ("log1p_burst_dur", "MEA_BURST_DURATION_AVG_(SEC)", True),
        ("burst_pct", "MEA_BURST_PERCENTAGE_AVG_(SEC)", False),
        ("synchrony_index", "MEA_SYNCHRONY_INDEX", False),
        ("area_norm_xcorr", "MEA_AREA_UNDER_NORMALIZED_CROSS_CORRELATION", False),
    ]
    for canon, raw_base, do_log in endpoints:
        b_s = pd.to_numeric(df[f"{raw_base}_BASELINE"], errors="coerce")
        d_s = pd.to_numeric(df[f"{raw_base}_DOSE"], errors="coerce")
        if do_log:
            b_t, d_t = _safe_log1p(b_s), _safe_log1p(d_s)
        else:
            b_t, d_t = b_s, d_s
        df[f"{canon}_bl"] = b_t
        df[f"{canon}_dose"] = d_t
        df[f"{canon}_delta"] = d_t - b_t

    dmso = df[df["sample_id"] == "DMSO"].copy()
    comp_sums = {"non_well_total": ["date", "plate_uid"]}

    vc_tasks = []
    vc_meta = []
    seed_base = 6000
    for i, (canon, _, do_log) in enumerate(endpoints):
        scale = "log1p" if do_log else "raw"
        # 1) DMSO baseline (598 wells, ~205 plates, 69 dates)
        vc_tasks.append((dmso, f"{canon}_bl", [], ["date", "plate_uid"], f"dmso_bl_{canon}", n_boot, seed_base + i, comp_sums))
        vc_meta.append(("DMSO_baseline", canon, scale, n_boot))
        # 2) All QC wells baseline (9,053 wells, 206 plates, 69 dates — high-precision baseline hierarchy)
        nb_all = min(n_boot, 200)
        vc_tasks.append((df, f"{canon}_bl", [], ["date", "plate_uid"], f"all_bl_{canon}", nb_all, seed_base + 100 + i, comp_sums))
        vc_meta.append(("all_qc_baseline", canon, scale, nb_all))
        # 3) DMSO paired DOSE - BASELINE (quantifies residual non-well clustering after baseline subtraction)
        vc_tasks.append((dmso, f"{canon}_delta", [], ["date", "plate_uid"], f"dmso_delta_{canon}", n_boot, seed_base + 200 + i, comp_sums))
        vc_meta.append(("DMSO_paired_delta", canon, scale, n_boot))

    vc_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        futs = [(m_info, ex.submit(_fit_one_vc_task, task)) for m_info, task in zip(vc_meta, vc_tasks)]
        for (stratum, canon, scale, nb), fut in futs:
            fit, ci = fut.result()
            row = {
                "dataset": "EPA_Kosnik_2020_acute_rat",
                "stratum": stratum,
                "endpoint": canon,
                "scale": scale,
                "n_obs": fit.n_obs,
                "n_dates": fit.group_counts.get("date", 0),
                "n_plates": fit.group_counts.get("plate_uid", 0),
                "total_var": fit.total_var,
                "reml_loglik": fit.reml_loglik,
                "converged": fit.converged,
                "sm_converged": fit.statsmodels_converged,
                "sm_loglik": fit.statsmodels_loglik,
                "n_boot": nb,
                "icc_non_well_total": fit.iccs["date"] + fit.iccs["plate_uid"],
                "icc_non_well_total_ci_lo": ci["non_well_total"][0] if "non_well_total" in ci else np.nan,
                "icc_non_well_total_ci_hi": ci["non_well_total"][1] if "non_well_total" in ci else np.nan,
            }
            for k in fit.vc_names:
                row[f"var_{k}"] = fit.variances[k]
                row[f"icc_{k}"] = fit.iccs[k]
                if k in ci:
                    row[f"icc_{k}_ci_lo"] = ci[k][0]
                    row[f"icc_{k}_ci_hi"] = ci[k][1]
                if fit.statsmodels_variances is not None and k in fit.statsmodels_variances:
                    row[f"sm_var_{k}"] = fit.statsmodels_variances[k]
            vc_rows.append(row)
            if stratum in ("DMSO_baseline", "DMSO_paired_delta"):
                print(
                    f"  [Kosnik {stratum:<17}] {canon:<17} N={fit.n_obs:4d} | "
                    f"date={fit.iccs['date']:.3f} plate={fit.iccs['plate_uid']:.3f} "
                    f"non-well={row['icc_non_well_total']:.3f} "
                    f"[{row['icc_non_well_total_ci_lo']:.3f},{row['icc_non_well_total_ci_hi']:.3f}]"
                )
    vc_df = pd.DataFrame(vc_rows)
    vc_df.to_csv(out_dir / "kosnik_acute_variance_components.csv", index=False)

    # Empirical multi-plate acute convulsant (BIC vs DMSO) effect size & date x BIC heterogeneity
    bic_sub = df[df["sample_id"].isin(["DMSO", "BIC"])].copy()
    bic_sub["is_bic"] = (bic_sub["sample_id"] == "BIC").astype(int)
    bic_sub["date_x_arm"] = bic_sub["date"] + "__" + bic_sub["sample_id"]

    bic_rows = []
    for canon, _, do_log in endpoints:
        bl_var = float(vc_df[(vc_df["stratum"] == "DMSO_baseline") & (vc_df["endpoint"] == canon)]["total_var"].iloc[0])
        bl_sd = float(np.sqrt(max(bl_var, 1e-12)))
        for analysis, ycol in [("dose_raw", f"{canon}_dose"), ("paired_dose_minus_bl", f"{canon}_delta")]:
            # Well-level crossed REML
            fit_w = fit_reml_variance_components(
                bic_sub, y_col=ycol, fixed_cols=["is_bic"],
                vc_cols=["date", "plate_uid", "date_x_arm"], endpoint_label=f"bic_{analysis}_{canon}",
            )
            beta = fit_w.fixed_effects.get("is_bic_1", fit_w.fixed_effects.get("is_bic", np.nan))

            # Exact within-plate (BIC - DMSO) difference REML to directly identify var_top_x_trt
            # in the exact 1-to-1 parameterization of simulate_nested_power_cell
            pl_means = (
                bic_sub.groupby(["date", "plate_uid", "sample_id"])[ycol]
                .mean()
                .unstack("sample_id")
                .dropna(subset=["BIC", "DMSO"])
                .reset_index()
            )
            pl_means["diff_bic_minus_dmso"] = pl_means["BIC"] - pl_means["DMSO"]
            fit_diff = fit_reml_variance_components(
                pl_means, y_col="diff_bic_minus_dmso", fixed_cols=[],
                vc_cols=["date"], endpoint_label=f"bic_diff_{analysis}_{canon}",
            )
            var_date_x_bic_exact = fit_diff.variances["date"]
            bic_rows.append({
                "dataset": "EPA_Kosnik_2020_acute_BIC_vs_DMSO",
                "analysis": analysis,
                "endpoint": canon,
                "n_obs_wells": fit_w.n_obs,
                "n_paired_plates": fit_diff.n_obs,
                "n_dates": fit_diff.group_counts.get("date", 0),
                "dmso_baseline_sd": bl_sd,
                "beta_bic_raw": beta,
                "beta_bic_in_bl_sd": beta / bl_sd,
                "plate_diff_mean_in_bl_sd": fit_diff.fixed_effects["Intercept"] / bl_sd,
                "var_date_x_bic_plate_diff": var_date_x_bic_exact,
                "var_date_x_bic_in_bl_sd2": var_date_x_bic_exact / bl_var,
                "icc_date_of_plate_diff": fit_diff.iccs["date"],
                "well_reml_icc_date": fit_w.iccs["date"],
                "well_reml_icc_plate": fit_w.iccs["plate_uid"],
                "well_reml_icc_date_x_arm": fit_w.iccs["date_x_arm"],
                "well_reml_icc_residual": fit_w.iccs["residual"],
                "converged": bool(fit_w.converged and fit_diff.converged),
            })
            print(
                f"  [BIC vs DMSO | {analysis:<20}] {canon:<17} d={beta / bl_sd:+.2f} SD | "
                f"var(date*BIC)/bl_var={var_date_x_bic_exact / bl_var:.3f} (plate-diff date ICC={fit_diff.iccs['date']:.3f})"
            )

    bic_df = pd.DataFrame(bic_rows)
    bic_df.to_csv(out_dir / "kosnik_acute_bic_interaction.csv", index=False)
    return vc_df, bic_df


def run_power_simulations(
    pav_age29: pd.DataFrame,
    pav_e2: pd.DataFrame,
    epa_vc: pd.DataFrame,
    out_dir: pathlib.Path,
    n_sims: int = 2000,
    kosnik_vc: Optional[pd.DataFrame] = None,
    kosnik_bic: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"\n=== 4. Nested Monte Carlo Power & Type-I Error Grids (S={n_sims} sims/cell, 3 designs + REML LMM) ===")
    # Grid A (Human hiPSC anchored to Pavlinek DPD-29 true median non-well variance = 54.3%)
    v_top_h, v_mid_h, v_res_h, nonwell_h = _anchor_preserving_median_nonwell(
        pav_age29["icc_donor_line"],
        pav_age29["icc_plate_number"] + pav_age29["icc_batch_uid"],
        pav_age29["icc_residual"],
    )
    e2_tr = pav_e2[pav_e2["analysis"] == "treated_only"]
    v_int_h = float(e2_tr["icc_donor_x_e2"].median())
    print(
        f"  Grid A (Human hiPSC Pavlinek DPD-29, true median non-well={nonwell_h:.3f}): "
        f"var_donor={v_top_h:.4f}, var_batch+plate={v_mid_h:.4f}, var_well={v_res_h:.4f}, var_donor*trt={v_int_h:.4f}"
    )

    rows_h = []
    seed_i = 10000
    for design in ["within_plate", "between_plate", "unpaired_top"]:
        for eff in [0.0, 0.5, 0.8, 1.0, 1.5]:
            for n_don in [1, 2, 3, 4, 6, 8]:
                for n_pl in [1, 2, 3]:
                    for n_w in [2, 4, 6, 8, 12]:
                        seed_i += 1
                        r = simulate_nested_power_cell(
                            n_top=n_don,
                            n_mid_per_top=n_pl,
                            n_wells_per_cond_per_mid=n_w,
                            var_top=v_top_h,
                            var_mid=v_mid_h,
                            var_resid=v_res_h,
                            effect_sd=eff,
                            design=design,
                            var_top_x_trt=v_int_h,
                            n_sims=n_sims,
                            alpha=0.05,
                            seed=seed_i,
                        )
                        r["regime"] = "Human_hiPSC_Pavlinek"
                        rows_h.append(r)
    df_h = pd.DataFrame(rows_h)
    df_h.to_csv(out_dir / "power_grid_human_hipsc.csv", index=False)

    # Grid B (Rat cortical MEA anchored to ALL 6 pre-registered primary EPA DIV-12 vehicle endpoints!)
    epa_prim = epa_vc[epa_vc["tier"] == "Primary"]
    canon = epa_prim[
        ((epa_prim["endpoint"].isin(["firing_rate_mean", "burst_rate", "burst_duration_mean"])) & (epa_prim["scale"] == "log1p"))
        | ((epa_prim["endpoint"].isin(["per_burst_spike_percent", "mutual_information_norm", "correlation_coefficient_mean"])) & (epa_prim["scale"] == "raw"))
    ]
    if len(canon) != 6:
        raise RuntimeError(f"Expected 6 canonical primary EPA endpoints, got {len(canon)}: {canon['endpoint'].tolist()}")

    v_date_r, v_plate_r, v_res_r, nonwell_r = _anchor_preserving_median_nonwell(
        canon["icc_date"],
        canon["icc_plate_id"],
        canon["icc_residual"],
    )
    print(
        f"  Grid B (Rat cortical EPA DIV-12 all 6 primary, true median non-well={nonwell_r:.3f}): "
        f"var_date={v_date_r:.4f}, var_plate={v_plate_r:.4f}, var_well={v_res_r:.4f}"
    )

    rows_r = []
    for design in ["within_plate", "between_plate", "unpaired_top"]:
        for eff in [0.0, 0.5, 0.8, 1.0, 1.5]:
            for n_dt in [1, 2, 3, 4, 6]:
                for n_pl in [1, 2, 3]:
                    for n_w in [2, 3, 4, 6, 8]:
                        seed_i += 1
                        r = simulate_nested_power_cell(
                            n_top=n_dt,
                            n_mid_per_top=n_pl,
                            n_wells_per_cond_per_mid=n_w,
                            var_top=v_date_r,
                            var_mid=v_plate_r,
                            var_resid=v_res_r,
                            effect_sd=eff,
                            design=design,
                            var_top_x_trt=0.0,
                            n_sims=n_sims,
                            alpha=0.05,
                            seed=seed_i,
                        )
                        r["regime"] = "Rat_Cortical_EPA_NFA"
                        rows_r.append(r)
    df_r = pd.DataFrame(rows_r)
    df_r.to_csv(out_dir / "power_grid_rat_epa.csv", index=False)

    anchors = {
        "human_hipsc_pavlinek_dpd29": {
            "n_primary_endpoints": int(len(pav_age29)),
            "var_donor": v_top_h,
            "var_plate_plus_batch": v_mid_h,
            "var_well_resid": v_res_h,
            "median_non_well_icc": nonwell_h,
            "raw_median_donor_icc": float(pav_age29["icc_donor_line"].median()),
            "raw_median_batch_plus_plate_icc": float((pav_age29["icc_batch_uid"] + pav_age29["icc_plate_number"]).median()),
            "var_donor_x_trt_from_E2_treated": v_int_h,
        },
        "rat_cortical_epa_div12_vehicle": {
            "n_primary_endpoints": int(len(canon)),
            "primary_endpoints": sorted(canon["endpoint"].tolist()),
            "var_date": v_date_r,
            "var_plate": v_plate_r,
            "var_well_resid": v_res_r,
            "median_non_well_icc": nonwell_r,
            "raw_median_date_icc": float(canon["icc_date"].median()),
            "raw_median_plate_icc": float(canon["icc_plate_id"].median()),
        },
    }
    if kosnik_vc is not None and len(kosnik_vc):
        k_dmso = kosnik_vc[kosnik_vc["stratum"] == "DMSO_baseline"]
        k_all = kosnik_vc[kosnik_vc["stratum"] == "all_qc_baseline"]
        vk_date, vk_plate, vk_res, vk_nw = _anchor_preserving_median_nonwell(
            k_dmso["icc_date"], k_dmso["icc_plate_uid"], k_dmso["icc_residual"]
        )
        anchors["rat_cortical_kosnik_acute_dmso_baseline"] = {
            "n_primary_endpoints": int(len(k_dmso)),
            "n_wells_dmso": int(k_dmso["n_obs"].median()),
            "n_wells_all_qc": int(k_all["n_obs"].median()),
            "n_dates": int(k_dmso["n_dates"].max()),
            "n_plates": int(k_dmso["n_plates"].max()),
            "var_date": vk_date,
            "var_plate": vk_plate,
            "var_well_resid": vk_res,
            "median_non_well_icc": vk_nw,
            "all_qc_median_non_well_icc": float(k_all["icc_non_well_total"].median()),
        }
    if kosnik_bic is not None and len(kosnik_bic):
        kb_p = kosnik_bic[kosnik_bic["analysis"] == "paired_dose_minus_bl"]
        anchors["rat_cortical_kosnik_acute_bic_heterogeneity"] = {
            "n_paired_plates": int(kb_p["n_paired_plates"].max()),
            "n_dates": int(kb_p["n_dates"].max()),
            "median_var_date_x_bic_in_bl_sd2": float(kb_p["var_date_x_bic_in_bl_sd2"].median()),
            "max_var_date_x_bic_in_bl_sd2": float(kb_p["var_date_x_bic_in_bl_sd2"].max()),
            "median_abs_bic_effect_in_bl_sd": float(kb_p["beta_bic_in_bl_sd"].abs().median()),
        }
    (out_dir / "power_anchors.json").write_text(json.dumps(anchors, indent=2), encoding="utf-8")
    return df_h, df_r


def run_reference_panel_precision(data_root: pathlib.Path, out_dir: pathlib.Path) -> pd.DataFrame:
    print("\n=== 5. Reference-Compound Panel Precision (FDA March 2026 Section III.C–D) ===")
    ci_df = build_reference_panel_ci_table(
        panel_sizes=(3, 5, 10, 15, 20, 30, 50),
        rates=(0.70, 0.80, 0.85, 0.90),
    )
    ci_df.to_csv(out_dir / "reference_panel_ci_table.csv", index=False)

    kos = load_kosnik_2020_tables(data_root)
    s1 = kos["Table S1"]
    s3 = kos["Table S3"]
    n_neuro = int(s1.iloc[1:, 0].dropna().nunique())
    n_neg = int(s1.iloc[1:, 2].dropna().nunique())
    n_s3_chems = int(s3["ChemName"].dropna().nunique()) if "ChemName" in s3.columns else 0
    chem_class = load_epa_dnt_reference_list(data_root)
    auc = load_epa_auc_tcplfit2(data_root)
    meta = {
        "kosnik_2020_table_S1_neuroactives": n_neuro,
        "kosnik_2020_table_S1_negatives": n_neg,
        "kosnik_2020_table_S1_total_reference": n_neuro + n_neg,
        "kosnik_2020_table_S3_active_chemicals": n_s3_chems,
        "epa_243_chem_class_rows": len(chem_class),
        "epa_auc_tcplfit2_rows": len(auc),
        "epa_auc_tcplfit2_unique_chemicals": int(auc["chnm"].map(canonicalize_epa_chemical).nunique()),
    }
    (out_dir / "reference_datasets_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("  Reference panel metadata:", meta)
    return ci_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part 1 FDA NAMs variance & power analyses.")
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/part1"))
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--n-sims", type=int, default=2000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _, pav_age29, pav_e2 = run_pavlinek_variance(args.data_root, args.out_dir, n_boot=args.n_boot)
    epa_vc = run_epa_vehicle_variance(args.data_root, args.out_dir, n_boot=args.n_boot)
    kosnik_vc, kosnik_bic = run_kosnik_acute_part1(args.data_root, args.out_dir, n_boot=args.n_boot)
    run_empirical_effect_sizes(args.data_root, args.out_dir)
    run_power_simulations(
        pav_age29, pav_e2, epa_vc, args.out_dir, n_sims=args.n_sims,
        kosnik_vc=kosnik_vc, kosnik_bic=kosnik_bic,
    )
    run_reference_panel_precision(args.data_root, args.out_dir)
    print(f"\nPart 1 complete. Outputs saved to {args.out_dir}")


if __name__ == "__main__":
    main()
