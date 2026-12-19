"""Generate 4 publication-grade figures from Part 1 & Part 2 CSV outputs.

Usage:
    python -I meavalidate/make_figures.py --results-dir results
"""
from __future__ import annotations

import argparse
import pathlib
import sys


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1_variance(part1_dir: pathlib.Path, fig_dir: pathlib.Path) -> None:
    pav = pd.read_csv(part1_dir / "pavlinek_variance_components.csv")
    epa = pd.read_csv(part1_dir / "epa_vehicle_variance_components.csv")

    # Canonical scale for EPA primary + key synchrony endpoints
    epa_p = epa[
        ((epa["endpoint"].isin(["firing_rate_mean", "burst_rate", "burst_duration_mean", "network_spike_number"])) & (epa["scale"] == "log1p"))
        | ((epa["endpoint"].isin(["per_burst_spike_percent", "mutual_information_norm", "correlation_coefficient_mean", "active_electrodes_number"])) & (epa["scale"] == "raw"))
    ].copy()
    epa_p = epa_p.sort_values("icc_non_well_total", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # Panel A: Pavlinek 6-donor human organoids
    ax = axes[0]
    pav_plot = pav.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(pav_plot))
    comps = [
        ("icc_donor_line", "Donor line", "#1b9e77"),
        ("icc_batch_uid", "Diff. batch (line x batch)", "#d95f02"),
        ("icc_plate_number", "Assay plate", "#7570b3"),
        ("icc_well_uid", "Repeated well", "#e7298a"),
        ("icc_residual", "Within-well / residual", "#bdbdbd"),
    ]
    left = np.zeros(len(pav_plot))
    for col, lbl, color in comps:
        vals = pav_plot[col].to_numpy()
        ax.barh(y, vals, left=left, label=lbl, color=color, edgecolor="white", linewidth=0.5)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(pav_plot["endpoint"])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Proportion of total variance (REML ICC)")
    ax.set_title("A. Human 6-Donor Organoid MEAs (Pavlinek 2026)\nCrossed donor x batch x plate x well")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)

    # Panel B: EPA NFA DIV-12 vehicle controls (955 wells, 166 plates, 45 dates)
    ax = axes[1]
    y2 = np.arange(len(epa_p))
    epa_comps = [
        ("icc_date", "Culture date (batch)", "#d95f02"),
        ("icc_plate_id", "Assay plate within date", "#7570b3"),
        ("icc_residual", "Within-plate well residual", "#bdbdbd"),
    ]
    left2 = np.zeros(len(epa_p))
    for col, lbl, color in epa_comps:
        vals = epa_p[col].to_numpy()
        ax.barh(y2, vals, left=left2, label=lbl, color=color, edgecolor="white", linewidth=0.5)
        left2 += vals
    ax.set_yticks(y2)
    labels_epa = [f"{r['endpoint']} ({r['scale']})" for _, r in epa_p.iterrows()]
    ax.set_yticklabels(labels_epa)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Proportion of total variance (REML ICC)")
    ax.set_title("B. Rat Cortical MEA Vehicle Controls (EPA NFA DIV-12)\n955 vehicle wells across 166 plates & 45 culture dates")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)

    fig.savefig(fig_dir / "fig1_variance_decompositions.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_power_and_type1(part1_dir: pathlib.Path, fig_dir: pathlib.Path) -> None:
    df_h = pd.read_csv(part1_dir / "power_grid_human_hipsc.csv")
    df_r = pd.read_csv(part1_dir / "power_grid_rat_epa.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    # Panel A: Type-I Error inflation under null (effect_sd == 0)
    ax = axes[0]
    h_null_bw = df_h[(df_h["effect_sd"] == 0.0) & (df_h["design"] == "between_plate") & (df_h["n_top"] == 4) & (df_h["n_mid_per_top"] == 2)]
    r_null_bw = df_r[(df_r["effect_sd"] == 0.0) & (df_r["design"] == "between_plate") & (df_r["n_top"] == 4) & (df_r["n_mid_per_top"] == 2)]
    h_null_wi = df_h[(df_h["effect_sd"] == 0.0) & (df_h["design"] == "within_plate") & (df_h["n_top"] == 4) & (df_h["n_mid_per_top"] == 2)]

    ax.plot(r_null_bw["n_wells_per_cond_per_mid"], r_null_bw["reject_naive_well"], "o-", color="#d95f02", lw=2, label="Naive well t-test (EPA Rat, between-plate)")
    ax.plot(h_null_bw["n_wells_per_cond_per_mid"], h_null_bw["reject_naive_well"], "s-", color="#e7298a", lw=2, label="Naive well t-test (Human hiPSC, between-plate)")
    ax.plot(h_null_wi["n_wells_per_cond_per_mid"], h_null_wi["reject_naive_well"], "^--", color="#7570b3", lw=1.8, label="Naive well t-test (Human hiPSC, within-plate)")
    ax.plot(r_null_bw["n_wells_per_cond_per_mid"], r_null_bw["reject_top_level"], "o--", color="#1b9e77", lw=2, label="Cluster-level paired test (EPA Rat)")
    ax.plot(h_null_bw["n_wells_per_cond_per_mid"], h_null_bw["reject_top_level"], "s:", color="#2c7fb8", lw=2, label="Donor-level paired test (Human hiPSC)")
    ax.axhline(0.05, color="black", linestyle=":", lw=1.2, label="Nominal alpha = 0.05")
    ax.set_xlabel("Wells per condition per plate (4 donors/dates x 2 plates each)")
    ax.set_ylabel("Empirical False-Positive Rate (Type-I error)")
    ax.set_ylim(0, 0.70)
    ax.set_title("A. Type-I Error Inflation Under Clustering (Null Effect = 0)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)

    # Panel B: Power curves vs number of donor lines / culture dates (within-plate vs between-plate, 6 wells/plate, 2 plates/unit)
    ax = axes[1]
    for eff, color in [(0.5, "#7570b3"), (0.8, "#1b9e77"), (1.0, "#d95f02")]:
        sub_wi = df_h[(df_h["effect_sd"] == eff) & (df_h["design"] == "within_plate") & (df_h["n_mid_per_top"] == 2) & (df_h["n_wells_per_cond_per_mid"] == 6) & (df_h["n_top"] >= 2)]
        sub_bw = df_h[(df_h["effect_sd"] == eff) & (df_h["design"] == "between_plate") & (df_h["n_mid_per_top"] == 2) & (df_h["n_wells_per_cond_per_mid"] == 6) & (df_h["n_top"] >= 2)]
        ax.plot(sub_wi["n_top"], sub_wi["reject_top_level"], "o-", color=color, lw=2, label=f"Within-plate paired (d={eff:.1f} SD)")
        ax.plot(sub_bw["n_top"], sub_bw["reject_top_level"], "s--", color=color, lw=1.6, alpha=0.75, label=f"Between-plate (d={eff:.1f} SD)")
    ax.axhline(0.80, color="black", linestyle="--", lw=1.0, alpha=0.7)
    ax.axhline(0.90, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax.text(8.05, 0.805, "80%", fontsize=8, va="bottom")
    ax.text(8.05, 0.905, "90%", fontsize=8, va="bottom")
    ax.set_xlabel("Number of independent human donor lines (2 plates/line, 6 wells/cond/plate)")
    ax.set_ylabel("Empirical Power (Donor-level paired test, alpha=0.05)")
    ax.set_ylim(0, 1.03)
    ax.set_xlim(1.8, 8.5)
    ax.set_title("B. Human hiPSC MEA Power (Pavlinek Empirical ICCs)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8, ncol=1)

    fig.savefig(fig_dir / "fig2_type1_inflation_and_power_curves.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_reference_panel_ci(part1_dir: pathlib.Path, fig_dir: pathlib.Path) -> None:
    ci = pd.read_csv(part1_dir / "reference_panel_ci_table.csv")
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)

    for rate, color, offset in [(0.80, "#d95f02", -0.35), (0.90, "#1b9e77", 0.35)]:
        sub = ci[np.isclose(ci["target_rate"], rate)].copy()
        x = sub["n_compounds"].to_numpy(dtype=float) + offset
        y = sub["observed_rate"].to_numpy()
        yerr_lo = y - sub["cp_ci_low"].to_numpy()
        yerr_hi = sub["cp_ci_high"].to_numpy() - y
        ax.errorbar(
            x, y, yerr=[yerr_lo, yerr_hi], fmt="o-", color=color, lw=1.8, capsize=4,
            label=f"Observed ~{int(rate*100)}% (exact Clopper-Pearson 95% CI)"
        )

    ax.axvline(3, color="#e7298a", linestyle="--", lw=1.1, alpha=0.8)
    ax.text(3.4, 0.22, "HESI NeuTox\nnegatives (N=3)", color="#e7298a", fontsize=8)
    ax.axvline(10, color="#7570b3", linestyle="--", lw=1.1, alpha=0.8)
    ax.text(10.5, 0.32, "HESI NeuTox\npositives (N=10)", color="#7570b3", fontsize=8)
    ax.axvline(30, color="#525252", linestyle=":", lw=1.1, alpha=0.8)
    ax.text(30.6, 0.42, "N=30\n(CI width ~0.27-0.31)", color="#525252", fontsize=8)

    ax.set_xlabel("Reference compounds in validation arm (N_pos or N_neg)")
    ax.set_ylabel("Sensitivity or Specificity (95% CI)")
    ax.set_ylim(0.05, 1.05)
    ax.set_xlim(0, 54)
    ax.set_title("FDA March 2026 Section III.D: Reference-Compound Panel Precision")
    ax.legend(frameon=False, loc="lower right")

    fig.savefig(fig_dir / "fig3_reference_panel_ci_widths.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_leakage_ladder(part2_dir: pathlib.Path, fig_dir: pathlib.Path) -> None:
    df = pd.read_csv(part2_dir / "leakage_ladder_all_results.csv")
    lr = df[df["classifier"] == "LogReg_L2"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), constrained_layout=True)

    # Panel A: Leakage drops across datasets (LogReg_L2 + RF markers)
    ax = axes[0]
    pairs = [
        ("Lonardoni BIC\n(4 cultures)", "Lonardoni_BIC", "BIC_vs_basal_30s_windows", "Rung1_Window_Random_Leaky", "Rung2_Culture_LOCO_4cultures"),
        ("Lonardoni APV\n(2 cultures)", "Lonardoni_APV", "APV_vs_basal_30s_windows", "Rung1_Window_Random_Leaky", "Rung2_Culture_LOCO_2cultures"),
        ("Kapucu Rat\n(6 drugs, 42w)", "Kapucu_Rat_spikes", "6class_drug_30s_windows", "Rung1_Window_Random_Leaky", "Rung2_Well_HeldOut"),
        ("Kapucu hPSC\n(6 drugs, 24w)", "Kapucu_hPSC_spikes", "6class_drug_30s_windows", "Rung1_Window_Random_Leaky", "Rung2_Well_HeldOut"),
        ("Pavlinek E2\n(4 donor lines)", "Pavlinek_E2_4lines", "E2_vs_Vehicle_raw", "Rung1_RowDay_Random_Leaky", "Rung4_DonorLine_LOGO"),
        ("EPA NFA Active\n(raw rval, 241c)", "EPA_NFA_DIV12", "EPA_Active_vs_Inactive_raw_rval", "Rung2_Well_Random", "Rung3c_Chemical_HeldOut"),
        ("EPA NFA Active\n(z-val, 241c)", "EPA_NFA_DIV12", "EPA_Active_vs_Inactive_plate_veh_zval", "Rung2_Well_Random", "Rung3c_Chemical_HeldOut"),
        ("EPA HighDose\n(raw rval)", "EPA_NFA_DIV12", "HighDose_vs_Vehicle_raw_rval", "Rung2_Well_Random", "Rung3b_CultureDate_HeldOut"),
    ]
    y_pos = np.arange(len(pairs))[::-1]
    for i, (label, ds, task, r_hi, r_lo) in enumerate(pairs):
        y = y_pos[i]
        v_hi = lr[(lr["dataset"] == ds) & (lr["task"] == task) & (lr["rung"] == r_hi)]["oof_auroc"]
        v_lo = lr[(lr["dataset"] == ds) & (lr["task"] == task) & (lr["rung"] == r_lo)]["oof_auroc"]
        if len(v_hi) and len(v_lo):
            hi, lo = float(v_hi.iloc[0]), float(v_lo.iloc[0])
            ax.plot([lo, hi], [y, y], color="#636363", lw=2.0, zorder=1)
            ax.scatter([hi], [y], color="#d95f02", s=70, zorder=3, label="Leaky / lower rung" if i == 0 else "")
            ax.scatter([lo], [y], color="#1b9e77", s=70, zorder=3, label="Strict group-held-out rung" if i == 0 else "")
            delta = lo - hi
            ax.text(max(hi, lo) + 0.015, y, f"{delta:+.2f}", va="center", fontsize=8.5, color="#333333")
    ax.axvline(0.50, color="gray", linestyle=":", lw=1.0, label="Chance (0.50)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([p[0] for p in pairs])
    ax.set_xlim(0.35, 1.09)
    ax.set_xlabel("Out-of-fold Macro-AUROC (LogReg L2)")
    ax.set_title("A. Split-Leakage AUROC Drops Across MEA Datasets")
    ax.legend(frameon=False, loc="lower left", fontsize=8.2)

    # Panel B: Rung 5 Cross-Species Transfer (Kapucu Rat <-> Human hPSC, 6 drugs)
    ax = axes[1]
    cs = df[df["dataset"] == "Kapucu_CrossSpecies"].copy()
    specs = [
        ("Rat -> Human\n(meaRtools)", "6class_drug_raw_meartools", "6class_drug_baseline_norm_meartools", "Rung5_Species_Rat_to_Human"),
        ("Human -> Rat\n(meaRtools)", "6class_drug_raw_meartools", "6class_drug_baseline_norm_meartools", "Rung5_Species_Human_to_Rat"),
        ("Rat -> Human\n(spike feats)", "6class_drug_raw_spike_well", "6class_drug_baseline_norm_spike_well", "Rung5_Species_Rat_to_Human"),
        ("Human -> Rat\n(spike feats)", "6class_drug_raw_spike_well", "6class_drug_baseline_norm_spike_well", "Rung5_Species_Human_to_Rat"),
    ]
    x = np.arange(len(specs))
    width = 0.25
    clfs = [("LogReg_L2", "#1b9e77"), ("RandomForest", "#7570b3"), ("SVM_RBF", "#d95f02")]
    for j, (clf, color) in enumerate(clfs):
        raw_vals = []
        norm_vals = []
        for _, t_raw, t_norm, rung in specs:
            r_v = cs[(cs["classifier"] == clf) & (cs["task"] == t_raw) & (cs["rung"] == rung)]["oof_auroc"]
            n_v = cs[(cs["classifier"] == clf) & (cs["task"] == t_norm) & (cs["rung"] == rung)]["oof_auroc"]
            raw_vals.append(float(r_v.iloc[0]) if len(r_v) else np.nan)
            norm_vals.append(float(n_v.iloc[0]) if len(n_v) else np.nan)
        pos = x + (j - 1) * width
        ax.bar(pos, norm_vals, width=width * 0.9, color=color, alpha=0.88, label=f"{clf} (baseline-norm)")
        ax.scatter(pos, raw_vals, color="black", marker="x", s=45, zorder=5, label="Raw post-drug (no baseline norm)" if j == 0 else "")

    ax.axhline(0.50, color="gray", linestyle=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs])
    ax.set_ylim(0.25, 0.99)
    ax.set_ylabel("Cross-Species 6-Class Macro-AUROC")
    ax.set_title("B. Rung 5 Species Transfer (Kapucu 2022: 6 Drugs)\nBars = Baseline-Normalized | X = Raw Post-Drug")
    ax.legend(frameon=False, loc="upper left", fontsize=8)

    fig.savefig(fig_dir / "fig4_mea_split_leakage_ladder.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=pathlib.Path, default=pathlib.Path("results"))
    args = parser.parse_args()
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_variance(args.results_dir / "part1", fig_dir)
    make_fig2_power_and_type1(args.results_dir / "part1", fig_dir)
    make_fig3_reference_panel_ci(args.results_dir / "part1", fig_dir)
    make_fig4_leakage_ladder(args.results_dir / "part2", fig_dir)
    print(f"Saved 4 figures to {fig_dir}")


if __name__ == "__main__":
    main()
