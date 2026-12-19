"""Run all pre-registered Part 1 analyses (FDA March 2026 NAMs / ISTAND DDT-IST-000074
empirical variance components, effect-size distributions, nested Monte Carlo power &
Type-I error simulations, and exact reference-panel CI tables).

Usage:
    python -I -m pharma_nam.run_part1 --data-root ~/pharma_data --out-dir results\\part1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import sys
from typing import Dict, List, Tuple


import numpy as np
import pandas as pd

from meavalidate.loaders import (
    DEFAULT_DATA_ROOT,
    load_epa_auc_tcplfit2,
    load_epa_dnt_reference_list,
    load_epa_nfa_div12,
    load_epa_zprime_tables,
    load_kapucu_meartools,
    load_kosnik_2020_tables,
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
    df, y_col, fixed_cols, vc_cols, label, n_boot, seed = args
    fit = fit_reml_variance_components(
        df, y_col=y_col, fixed_cols=fixed_cols, vc_cols=vc_cols,
        endpoint_label=label, cross_check_statsmodels=True,
    )
    ci = bootstrap_variance_components(
        df, y_col=y_col, fixed_cols=fixed_cols, vc_cols=vc_cols,
        fit_res=fit, n_boot=n_boot, seed=seed,
    ) if n_boot > 0 else {}
    return fit, ci


def run_pavlinek_variance(data_root: pathlib.Path, out_dir: pathlib.Path, n_boot: int = 500) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("=== 1A. Pavlinek 2026: 6-line human baseline variance decomposition ===")
    df = load_pavlinek_development_nap(data_root)
    df["log1p_mfr"] = _safe_log1p(df["Mean Firing Rate (Hz)"])
    df["log1p_burst_freq"] = _safe_log1p(df["Burst Frequency - Avg (Hz)"])
    df["burst_pct"] = pd.to_numeric(df["Burst Percentage - Avg"], errors="coerce")
    df["log1p_burst_dur"] = _safe_log1p(df["Burst Duration - Avg (sec)"])
    # Note: 'Synchrony Index' has N=0 non-null rows in Well_averages_developmenttimecourse_withNAP.csv;
    # use Axion's populated synchrony metric 'Area Under Normalized Cross-Correlation' (N=920 finite).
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
    tasks = [
        (df, col, ["age_DPD"], vc_cols, col, nb, 20261218 + i)
        for i, (col, _, nb) in enumerate(endpoints)
    ]

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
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
            "converged": fit.converged,
            "n_boot": nb,
        }
            row["n_boot"] = nb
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
                f"well={fit.iccs['well_uid']:.3f} resid={fit.iccs['residual']:.3f}"
            )
    df_full = pd.DataFrame(rows)
    df_full.to_csv(out_dir / "pavlinek_variance_components.csv", index=False)

    # Mature-age cross-section (age_DPD == 29, all 6 lines present, no repeated-age correlation)
    print("=== 1B. Pavlinek 2026: Age-29 cross-section (no repeated-age correlation) ===")
    df29 = df[df["age_DPD"] == 29].copy()
    vc29 = ["donor_line", "batch_uid", "plate_number"]
    rows29 = []
    for col, tier, _ in endpoints[:5]:
        fit = fit_reml_variance_components(df29, y_col=col, fixed_cols=[], vc_cols=vc29, endpoint_label=col)
        ci = bootstrap_variance_components(df29, y_col=col, fixed_cols=[], vc_cols=vc29, fit_res=fit, n_boot=n_boot, seed=2026)
        r29 = {
            "dataset": "Pavlinek_2026_age29",
            "endpoint": col,
            "n_obs": fit.n_obs,
            "n_donors": fit.group_counts.get("donor_line", 0),
            "n_plates": fit.group_counts.get("plate_number", 0),
            "total_var": fit.total_var,
            "converged": fit.converged,
        }
        for k in fit.vc_names:
            r29[f"var_{k}"] = fit.variances[k]
            r29[f"icc_{k}"] = fit.iccs[k]
            r29[f"icc_{k}_ci_lo"] = ci[k][0]
            r29[f"icc_{k}_ci_hi"] = ci[k][1]
        rows29.append(r29)
        print(
            f"  [DPD29] {col:<18} N={fit.n_obs:3d} | ICC donor={fit.iccs['donor_line']:.3f} "
            f"batch={fit.iccs['batch_uid']:.3f} plate={fit.iccs['plate_number']:.3f} resid={fit.iccs['residual']:.3f}"
        )
    df_age29 = pd.DataFrame(rows29)
    df_age29.to_csv(out_dir / "pavlinek_age29_variance_components.csv", index=False)

    # Pavlinek E2 donor-by-treatment variance
    print("=== 1C. Pavlinek 2026: 4-line E2 pharmacological donor x treatment variance ===")
    e2 = load_pavlinek_e2(data_root)
    e2["log1p_mfr"] = _safe_log1p(e2["Mean Firing Rate (Hz)"])
    e2["log1p_burst_freq"] = _safe_log1p(e2["Burst Frequency - Avg (Hz)"])
    e2["burst_pct"] = pd.to_numeric(e2["Burst Percentage - Avg"], errors="coerce")
    e2["log1p_burst_dur"] = _safe_log1p(e2["Burst Duration - Avg (sec)"])
    e2["area_norm_xcorr"] = pd.to_numeric(e2["Area Under Normalized Cross-Correlation"], errors="coerce")
    e2["donor_x_e2"] = e2["donor_line"] + "_" + e2["treatment_clean"]

    e2_rows = []
    vc_e2 = ["donor_line", "batch_uid", "well_uid", "donor_x_e2"]
    for col in ["log1p_mfr", "log1p_burst_freq", "burst_pct", "log1p_burst_dur", "area_norm_xcorr"]:
        fit = fit_reml_variance_components(
            e2, y_col=col, fixed_cols=["is_e2", "treatment_day"], vc_cols=vc_e2, endpoint_label=col
        )
        r = {
            "dataset": "Pavlinek_2026_E2_4line",
            "endpoint": col,
            "n_obs": fit.n_obs,
            "beta_E2": fit.fixed_effects.get("is_e2_1", fit.fixed_effects.get("is_e2", np.nan)),
            "total_var": fit.total_var,
            "converged": fit.converged,
        }
        for k in fit.vc_names:
            r[f"var_{k}"] = fit.variances[k]
            r[f"icc_{k}"] = fit.iccs[k]
        e2_rows.append(r)
        print(
            f"  [E2] {col:<18} beta={r['beta_E2']:+.3f} | ICC donor={fit.iccs['donor_line']:.3f} "
            f"donor*E2={fit.iccs['donor_x_e2']:.3f} well={fit.iccs['well_uid']:.3f} resid={fit.iccs['residual']:.3f}"
        )
    df_e2 = pd.DataFrame(e2_rows)
    df_e2.to_csv(out_dir / "pavlinek_e2_donor_interaction.csv", index=False)
    return df_full, df_age29, df_e2


def run_epa_vehicle_variance(data_root: pathlib.Path, out_dir: pathlib.Path, n_boot: int = 500) -> pd.DataFrame:
    print("\n=== 2. EPA ToxCast MEA NFA: DIV-12 Vehicle Control Variance Decomposition (166 plates, 45 dates) ===")
    df = load_epa_nfa_div12(data_root)
    veh = df[df["wllt"] == "n"].copy()

    primary_acnms = {
        "firing_rate_mean",
        "burst_rate",
        "per_burst_spike_percent",
        "burst_duration_mean",
        "mutual_information",
        "correlation_coefficient",
    }
    log1p_acnms = {
        "firing_rate_mean",
        "burst_rate",
        "burst_duration_mean",
        "interburst_interval_mean",
        "per_burst_interspike_interval",
        "network_spike_number",
        "network_spike_peak",
        "network_spike_duration_mean",
        "network_spike_duration_std",
        "network_spike_spikes_mean",
        "network_spike_interspike_interval_mean",
    }

    tasks = []
    meta = []
    acnms = sorted(veh["acnm"].unique())
    for i, acnm in enumerate(acnms):
        sub = veh[veh["acnm"] == acnm].dropna(subset=["rval"]).copy()
        is_prim = acnm in primary_acnms
        nb = n_boot if is_prim else 0
        # Raw scale
        tasks.append((sub, "rval", [], ["date", "plate_id"], f"{acnm}__raw", nb, 3000 + i))
        meta.append((acnm, "raw", "Primary" if is_prim else "Secondary", nb))
        # log1p scale for right-skewed non-negative rate/count metrics
        if acnm in log1p_acnms:
            sub_log = sub.copy()
            sub_log["rval_log1p"] = _safe_log1p(sub_log["rval"])
            tasks.append((sub_log, "rval_log1p", [], ["date", "plate_id"], f"{acnm}__log1p", nb, 4000 + i))
            meta.append((acnm, "log1p", "Primary" if is_prim else "Secondary", nb))

    rows = []
    for (acnm, scale, tier, nb), task in zip(meta, tasks):
        fit, ci = _fit_one_vc_task(task)
        row = {
            "dataset": "EPA_NFA_DIV12_vehicle",
            "endpoint": acnm,
            "scale": scale,
            "tier": tier,
            "n_obs": fit.n_obs,
            "n_dates": fit.group_counts.get("date", 0),
            "n_plates": fit.group_counts.get("plate_id", 0),
            "total_var": fit.total_var,
            "converged": fit.converged,
            "n_boot": nb,
            "icc_non_well_total": fit.iccs["date"] + fit.iccs["plate_id"],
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
            print(
                f"  {acnm:<28} ({scale:<5}) N={fit.n_obs:3d} | ICC date={fit.iccs['date']:.3f} "
                f"plate={fit.iccs['plate_id']:.3f} non-well={row['icc_non_well_total']:.3f} resid={fit.iccs['residual']:.3f}"
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "epa_vehicle_variance_components.csv", index=False)

    # Also save official EPA Z'-factor summary
    zp = load_epa_zprime_tables(data_root)
    zp.to_csv(out_dir / "epa_official_zprime_summary.csv", index=False)
    return res_df


def run_empirical_effect_sizes(data_root: pathlib.Path, out_dir: pathlib.Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== 3. Empirical Pharmacological Effect-Size Distributions (EPA NFA & Kapucu 2022) ===")
    # 3A. EPA NFA DIV-12 standardized shifts vs same-plate vehicle controls
    df = load_epa_nfa_div12(data_root)
    prim = ["firing_rate_mean", "burst_rate", "per_burst_spike_percent", "burst_duration_mean", "mutual_information"]
    df = df[df["acnm"].isin(prim)].dropna(subset=["rval"]).copy()
    log_set = {"firing_rate_mean", "burst_rate", "burst_duration_mean"}
    df["val"] = np.where(df["acnm"].isin(log_set), np.log1p(np.maximum(df["rval"], 0.0)), df["rval"])

    veh = df[df["wllt"] == "n"]
    veh_stats = veh.groupby(["plate_id", "acnm"])["val"].agg(["mean", "std", "count"]).reset_index()
    veh_stats.columns = ["plate_id", "acnm", "veh_mean", "veh_sd", "veh_n"]
    global_veh_sd = veh.groupby("acnm")["val"].std().to_dict()

    trt = df[df["wllt"] == "t"].merge(veh_stats, on=["plate_id", "acnm"], how="inner")
    # Express shift in units of global vehicle SD (directly comparable to power-sim baseline SD units!)
    trt["shift_sd"] = (trt["val"] - trt["veh_mean"]) / trt["acnm"].map(global_veh_sd)

    # Group by (treatment, conc, acnm) where tested on >= 2 plates
    grp = trt.groupby(["treatment", "conc", "acnm"]).agg(
        n_wells=("shift_sd", "count"),
        n_plates=("plate_id", "nunique"),
        mean_shift_sd=("shift_sd", "mean"),
        abs_shift_sd=("shift_sd", lambda s: abs(float(np.mean(s)))),
    ).reset_index()
    grp = grp[grp["n_plates"] >= 2].copy()
    grp.to_csv(out_dir / "epa_empirical_effect_sizes.csv", index=False)

    # Top-concentration effect size per chemical x endpoint
    max_conc = grp.groupby(["treatment", "acnm"])["conc"].transform("max")
    top_eff = grp[grp["conc"] == max_conc]
    print("  EPA NFA top-concentration |shift_sd| quartiles across chemicals (n_plates >= 2):")
    for acnm, g in top_eff.groupby("acnm"):
        q25, q50, q75, q90 = np.percentile(g["abs_shift_sd"], [25, 50, 75, 90])
        print(f"    {acnm:<26} n_chems={len(g):3d} | Q25={q25:.2f}  Med={q50:.2f}  Q75={q75:.2f}  Q90={q90:.2f} SD")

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
                    s_pool = np.sqrt(((len(x_d) - 1) * x_d.var(ddof=1) + (len(x_c) - 1) * x_c.var(ddof=1)) / (len(x_d) + len(x_c) - 2))
                    J = 1.0 - 3.0 / (4.0 * (len(x_d) + len(x_c) - 2) - 1.0)
                    hedges_g = float(J * (x_d.mean() - x_c.mean()) / s_pool) if s_pool > 0 else float("nan")
                else:
                    hedges_g = float("nan")
                # Paired change vs own well baseline
                pair = sub[[m, f"{m}_bl"]].dropna()
                if len(pair) >= 2:
                    v1 = np.log1p(np.maximum(pair[m], 0.0)) if do_log else pair[m]
                    v0 = np.log1p(np.maximum(pair[f"{m}_bl"], 0.0)) if do_log else pair[f"{m}_bl"]
                    diff = v1 - v0
                    bl_sd = float((np.log1p(np.maximum(bl[m].dropna(), 0.0)) if do_log else bl[m].dropna()).std(ddof=1))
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
    print(f"  Kapucu 2022 median |Hedges' g| vs Control across 5 drugs x 5 metrics: "
          f"hPSC={kap_eff_df[kap_eff_df['species']=='hPSC']['hedges_g_vs_ctrl'].abs().median():.2f}, "
          f"Rat={kap_eff_df[kap_eff_df['species']=='Rat']['hedges_g_vs_ctrl'].abs().median():.2f}")
    return grp, kap_eff_df


def run_power_simulations(
    pav_age29: pd.DataFrame,
    pav_e2: pd.DataFrame,
    epa_vc: pd.DataFrame,
    out_dir: pathlib.Path,
    n_sims: int = 2000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"\n=== 4. Nested Monte Carlo Power & Type-I Error Grids (S={n_sims} sims/cell) ===")
    # Anchor Grid A (Human hiPSC) to Pavlinek mature (age 29) median primary ICCs
    # Combine donor + batch_uid into top-level donor/batch or keep explicit donor vs plate+batch
    icc_donor_med = float(pav_age29["icc_donor_line"].median())
    icc_plate_batch_med = float((pav_age29["icc_plate_number"] + pav_age29["icc_batch_uid"]).median())
    icc_resid_med = max(1.0 - icc_donor_med - icc_plate_batch_med, 0.05)
    # Normalize strictly to sum to 1
    s_tot = icc_donor_med + icc_plate_batch_med + icc_resid_med
    v_top_h, v_mid_h, v_res_h = icc_donor_med / s_tot, icc_plate_batch_med / s_tot, icc_resid_med / s_tot
    v_int_h = float(pav_e2["icc_donor_x_e2"].median())
    print(f"  Grid A (Human hiPSC anchored to Pavlinek DPD29 median): "
          f"var_donor={v_top_h:.3f}, var_plate+batch={v_mid_h:.3f}, var_well={v_res_h:.3f}, var_donor*trt={v_int_h:.3f}")

    rows_h = []
    seed_i = 10000
    for design in ["within_plate", "between_plate"]:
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

    # Anchor Grid B (Rat cortical MEA) to EPA NFA DIV-12 primary vehicle median ICCs
    epa_prim = epa_vc[(epa_vc["tier"] == "Primary") & (epa_vc["scale"].isin(["log1p", "raw"]))]
    # Pick canonical scale per endpoint (log1p for rates/durations, raw for % and synchrony)
    canon = epa_prim[
        ((epa_prim["endpoint"].isin(["firing_rate_mean", "burst_rate", "burst_duration_mean"])) & (epa_prim["scale"] == "log1p"))
        | ((epa_prim["endpoint"].isin(["per_burst_spike_percent", "mutual_information", "correlation_coefficient"])) & (epa_prim["scale"] == "raw"))
    ]
    v_date_r = float(canon["icc_date"].median())
    v_plate_r = float(canon["icc_plate_id"].median())
    v_res_r = max(1.0 - v_date_r - v_plate_r, 0.05)
    sr = v_date_r + v_plate_r + v_res_r
    v_date_r, v_plate_r, v_res_r = v_date_r / sr, v_plate_r / sr, v_res_r / sr
    print(f"  Grid B (Rat cortical MEA anchored to EPA DIV12 vehicle median): "
          f"var_date={v_date_r:.3f}, var_plate={v_plate_r:.3f}, var_well={v_res_r:.3f}")

    rows_r = []
    for design in ["within_plate", "between_plate"]:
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

    # Save exact anchor metadata
    anchors = {
        "human_hipsc_pavlinek_dpd29": {
            "var_donor": v_top_h,
            "var_plate_plus_batch": v_mid_h,
            "var_well_resid": v_res_h,
            "var_donor_x_trt_from_E2": v_int_h,
        },
        "rat_cortical_epa_div12_vehicle": {
            "var_date": v_date_r,
            "var_plate": v_plate_r,
            "var_well_resid": v_res_r,
        },
    }
    (out_dir / "power_anchors.json").write_text(json.dumps(anchors, indent=2), encoding="utf-8")
    return df_h, df_r


def run_reference_panel_precision(data_root: pathlib.Path, out_dir: pathlib.Path) -> pd.DataFrame:
    print("\n=== 5. Reference-Compound Panel Precision (FDA March 2026 Section III.D) ===")
    ci_df = build_reference_panel_ci_table(
        panel_sizes=(3, 5, 10, 15, 20, 30, 50),
        rates=(0.70, 0.80, 0.85, 0.90),
    )
    ci_df.to_csv(out_dir / "reference_panel_ci_table.csv", index=False)

    # Also summarize Kosnik 2020 Table S1 reference set & EPA 243-chem class counts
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
        "kosnik_2020_table_S3_active_chemicals": n_s3_chems,
        "epa_243_chem_class_rows": len(chem_class),
        "epa_auc_tcplfit2_rows": len(auc),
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
    run_empirical_effect_sizes(args.data_root, args.out_dir)
    run_power_simulations(pav_age29, pav_e2, epa_vc, args.out_dir, n_sims=args.n_sims)
    run_reference_panel_precision(args.data_root, args.out_dir)
    print(f"\nPart 1 complete. Outputs saved to {args.out_dir}")


if __name__ == "__main__":
    main()
