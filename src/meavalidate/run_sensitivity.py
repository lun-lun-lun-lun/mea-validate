"""Post-hoc / Reviewer-proofing Sensitivity Analyses:

1. Non-zero donor x drug interaction variance sweep (var_donor_x_trt in
   {0.00, 0.05, 0.15, 0.25}) across n_top in {2, 3, 4, 5, 6, 8, 12} and all 3 designs
   (within_plate, between_plate, unpaired_top), anchored to Pavlinek DPD-29 ICCs.
2. Per-drug confusion matrices (BOTH Rat -> Human and Human -> Rat) and baseline
   normalization / pseudocount sensitivity (eps in {1e-3, 1e-2, 1e-1} & log1p diff)
   for Kapucu 2022 Rung 5 cross-species 6-drug transfer.

Usage:
    meavalidate-sensitivity --data-root ~/pharma_data --results-dir results
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from meavalidate.leakage_ladder import (
    WINDOW_FEATURE_NAMES,
    adjust_pvalues_bh_holm,
    evaluate_cross_species_transfer,
)
from meavalidate.loaders import DEFAULT_DATA_ROOT
from meavalidate.variance_power import simulate_multisite_power_cell, simulate_nested_power_cell

DRUG_ORDER = ["Control", "CNQX", "D-AP5", "GABA", "Gabazine", "KainicAcid"]
MECHANISM_MAP = {
    "Control": "Control",
    "Gabazine": "Hyperexcitable",
    "CNQX": "NetworkSilencer",
    "D-AP5": "NetworkSilencer",
    "GABA": "NetworkSilencer",
    "KainicAcid": "NetworkSilencer",
}


def run_donor_x_drug_sweep(part1_dir: pathlib.Path, out_dir: pathlib.Path, n_sims: int = 2000) -> pd.DataFrame:
    anchors = json.loads((part1_dir / "power_anchors.json").read_text(encoding="utf-8"))
    h = anchors["human_hipsc_pavlinek_dpd29"]
    v_top, v_mid, v_res = h["var_donor"], h["var_plate_plus_batch"], h["var_well_resid"]

    rows = []
    seed = 50000
    for design in ["within_plate", "between_plate", "unpaired_top"]:
        for v_int in [0.0, 0.05, 0.15, 0.25]:
            for eff in [0.5, 0.8, 1.0]:
                for n_don in [2, 3, 4, 5, 6, 8, 12]:
                    seed += 1
                    r = simulate_nested_power_cell(
                        n_top=n_don,
                        n_mid_per_top=2,
                        n_wells_per_cond_per_mid=6,
                        var_top=v_top,
                        var_mid=v_mid,
                        var_resid=v_res,
                        effect_sd=eff,
                        design=design,
                        var_top_x_trt=v_int,
                        n_sims=n_sims,
                        alpha=0.05,
                        seed=seed,
                    )
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sensitivity_donor_x_drug_power.csv", index=False)
    print("=== Sensitivity 1: Donor x Drug heterogeneity (within-plate, 2 plates/donor, 6 wells/arm/plate, d=1.0 SD) ===")
    sub = df[(df["design"] == "within_plate") & (df["effect_sd"] == 1.0)]
    piv = sub.pivot(index="n_top", columns="var_top_x_trt", values="reject_top_level")
    print(piv.round(3).to_string())
    return df


def _build_kapucu_spike_well_tables(part2_dir: pathlib.Path) -> Dict[str, pd.DataFrame]:
    wins = pd.read_csv(part2_dir / "kapucu_30s_window_features.csv")
    agg: Dict[str, pd.DataFrame] = {}
    for sp in ["Rat", "hPSC"]:
        ph = wins[(wins["species"] == sp) & (wins["condition"] == "Pharma")].groupby(
            ["well", "treatment"], as_index=False
        )[WINDOW_FEATURE_NAMES].mean()
        bl = wins[(wins["species"] == sp) & (wins["condition"] == "Baseline")].groupby(
            "well", as_index=False
        )[WINDOW_FEATURE_NAMES].mean()
        m = ph.merge(bl, on="well", suffixes=("", "_bl"))
        for eps_tag, eps in [("1e-3", 1e-3), ("1e-2", 1e-2), ("1e-1", 1e-1)]:
            for c in WINDOW_FEATURE_NAMES:
                col_name = f"logratio_{eps_tag}_{c}"
                if c == "mean_pair_corr_100ms":
                    m[col_name] = m[c] - m[f"{c}_bl"]
                else:
                    v1 = np.maximum(m[c].fillna(0.0), 0.0)
                    v0 = np.maximum(m[f"{c}_bl"].fillna(0.0), 0.0)
                    m[col_name] = np.log((v1 + eps) / (v0 + eps))
        for c in WINDOW_FEATURE_NAMES:
            if c == "mean_pair_corr_100ms":
                m[f"log1pdiff_{c}"] = m[c] - m[f"{c}_bl"]
            else:
                v1 = np.maximum(m[c].fillna(0.0), 0.0)
                v0 = np.maximum(m[f"{c}_bl"].fillna(0.0), 0.0)
                m[f"log1pdiff_{c}"] = np.log1p(v1) - np.log1p(v0)
        agg[sp] = m
    return agg


def run_kapucu_per_drug_confusion(
    part2_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    agg = _build_kapucu_spike_well_tables(part2_dir)
    norm_cols = [f"logratio_1e-3_{c}" for c in WINDOW_FEATURE_NAMES]

    cms: Dict[str, np.ndarray] = {}
    per_drug_rows = []
    for direction, tr_sp, te_sp in [("Rat_to_Human", "Rat", "hPSC"), ("Human_to_Rat", "hPSC", "Rat")]:
        for tag, fcols in [("raw_spike_well", WINDOW_FEATURE_NAMES), ("baseline_norm_spike_well", norm_cols)]:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            ])
            X_tr = agg[tr_sp][fcols].to_numpy(dtype=np.float64)
            y_tr = agg[tr_sp]["treatment"].astype(str).to_numpy()
            X_te = agg[te_sp][fcols].to_numpy(dtype=np.float64)
            y_te = agg[te_sp]["treatment"].astype(str).to_numpy()
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_te)
            cm = confusion_matrix(y_te, y_pred, labels=DRUG_ORDER)
            cms[f"{direction}__{tag}"] = cm
            for i, drug in enumerate(DRUG_ORDER):
                n_tot = int(cm[i].sum())
                n_ok = int(cm[i, i])
                top_pred = DRUG_ORDER[int(np.argmax(cm[i]))]
                per_drug_rows.append({
                    "direction": direction,
                    "feature_set": tag,
                    "drug": drug,
                    "n_test_wells": n_tot,
                    "n_correct": n_ok,
                    "recall": n_ok / n_tot if n_tot else np.nan,
                    "most_predicted_as": top_pred,
                })

    pd_df = pd.DataFrame(per_drug_rows)
    pd_df.to_csv(out_dir / "sensitivity_kapucu_rat_to_human_per_drug.csv", index=False)
    for fname, key in [
        ("cm_rat_to_human_raw.csv", "Rat_to_Human__raw_spike_well"),
        ("cm_rat_to_human_baseline_norm.csv", "Rat_to_Human__baseline_norm_spike_well"),
        ("cm_human_to_rat_baseline_norm.csv", "Human_to_Rat__baseline_norm_spike_well"),
    ]:
        pd.DataFrame(cms[key], index=DRUG_ORDER, columns=DRUG_ORDER).to_csv(
            out_dir / fname, index_label="true_drug"
        )

    # Normalization / pseudocount sensitivity across eps in {1e-3, 1e-2, 1e-1} & log1p_diff
    norm_sens_frames = []
    for tag, fcols in [
        ("raw", WINDOW_FEATURE_NAMES),
        ("logratio_eps_1e-3", [f"logratio_1e-3_{c}" for c in WINDOW_FEATURE_NAMES]),
        ("logratio_eps_1e-2", [f"logratio_1e-2_{c}" for c in WINDOW_FEATURE_NAMES]),
        ("logratio_eps_1e-1", [f"logratio_1e-1_{c}" for c in WINDOW_FEATURE_NAMES]),
        ("log1p_diff", [f"log1pdiff_{c}" for c in WINDOW_FEATURE_NAMES]),
    ]:
        norm_sens_frames.append(evaluate_cross_species_transfer(
            agg["Rat"], agg["hPSC"], fcols, "treatment",
            dataset_name="Kapucu_NormSens", task_name=tag,
            rung_name="Rat_to_Human", n_permutations=100,
        ))
        norm_sens_frames.append(evaluate_cross_species_transfer(
            agg["hPSC"], agg["Rat"], fcols, "treatment",
            dataset_name="Kapucu_NormSens", task_name=tag,
            rung_name="Human_to_Rat", n_permutations=100,
        ))
    norm_sens_df = pd.concat(norm_sens_frames, ignore_index=True)
    norm_sens_df.to_csv(out_dir / "sensitivity_kapucu_normalization_sweep.csv", index=False)

    print("\n=== Sensitivity 2A: Kapucu Rat -> Human hPSC per-drug recall (LogReg, 4 human wells/drug) ===")
    print(pd_df[pd_df["direction"] == "Rat_to_Human"].to_string(index=False))
    print("\n=== Sensitivity 2B: Kapucu normalization/pseudocount sweep (LogReg_L2) ===")
    print(
        norm_sens_df[norm_sens_df["classifier"] == "LogReg_L2"][
            ["rung", "task", "oof_auroc", "oof_bal_acc", "perm_p_value"]
        ].round(3).to_string(index=False)
    )
    return (
        cms["Rat_to_Human__raw_spike_well"],
        cms["Rat_to_Human__baseline_norm_spike_well"],
        pd_df,
        norm_sens_df,
    )


def _eval_3class_job(kwargs: dict) -> pd.DataFrame:
    return evaluate_cross_species_transfer(**kwargs)


def run_kapucu_3class_mechanism_transfer(
    part2_dir: pathlib.Path,
    out_dir: pathlib.Path,
    n_perm: int = 1000,
    workers: int = 6,
) -> pd.DataFrame:
    """Post-hoc / Exploratory 3-class mechanism transfer (Control vs Hyperexcitable vs NetworkSilencer)."""
    agg = _build_kapucu_spike_well_tables(part2_dir)
    for sp in ("Rat", "hPSC"):
        agg[sp]["mechanism"] = agg[sp]["treatment"].map(MECHANISM_MAP)

    jobs = []
    for tag, fcols in [
        ("raw", WINDOW_FEATURE_NAMES),
        ("logratio_eps_1e-3", [f"logratio_1e-3_{c}" for c in WINDOW_FEATURE_NAMES]),
        ("log1p_diff", [f"log1pdiff_{c}" for c in WINDOW_FEATURE_NAMES]),
    ]:
        jobs.append(dict(
            train_df=agg["Rat"], test_df=agg["hPSC"], feature_cols=fcols, label_col="mechanism",
            dataset_name="Kapucu_Exploratory_3ClassMechanism", task_name=tag,
            rung_name="Rat_to_Human", n_permutations=n_perm,
        ))
        jobs.append(dict(
            train_df=agg["hPSC"], test_df=agg["Rat"], feature_cols=fcols, label_col="mechanism",
            dataset_name="Kapucu_Exploratory_3ClassMechanism", task_name=tag,
            rung_name="Human_to_Rat", n_permutations=n_perm,
        ))
    if workers > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            frames = list(ex.map(_eval_3class_job, jobs))
    else:
        frames = [_eval_3class_job(j) for j in jobs]
    res = pd.concat(frames, ignore_index=True)
    res["perm_q_bh"] = np.nan
    res["perm_p_holm"] = np.nan
    for tag in ("raw", "logratio_eps_1e-3", "log1p_diff"):
        m = res["task"] == tag
        q_bh, p_holm = adjust_pvalues_bh_holm(res.loc[m, "perm_p_value"].to_numpy())
        res.loc[m, "perm_q_bh"] = q_bh
        res.loc[m, "perm_p_holm"] = p_holm

    res.to_csv(out_dir / "sensitivity_kapucu_3class_mechanism.csv", index=False)
    print("\n=== Sensitivity 2C (Exploratory): Kapucu 3-Class Mechanism Transfer (1000 perms) ===")
    print(
        res[res["task"] != "raw"][
            ["rung", "task", "classifier", "oof_auroc", "oof_bal_acc", "perm_p_value", "perm_q_bh", "perm_p_holm"]
        ].round(4).to_string(index=False)
    )
    return res


def run_multisite_power_sweep(part1_dir: pathlib.Path, out_dir: pathlib.Path, n_sims: int = 2000) -> pd.DataFrame:
    """Sensitivity S3: 4-level multi-site FDA ISTAND power & donor-pooled Type-I error sweep."""
    anchors = json.loads((part1_dir / "power_anchors.json").read_text(encoding="utf-8"))
    h = anchors["human_hipsc_pavlinek_dpd29"]
    regimes = [
        (
            "Human_hiPSC_Pavlinek_MultiSite",
            0.15, h["var_donor"], h["var_plate_plus_batch"], h["var_well_resid"], 0.05,
        ),
    ]
    if "rat_cortical_kosnik_acute_dmso_baseline" in anchors:
        k = anchors["rat_cortical_kosnik_acute_dmso_baseline"]
        kb = anchors.get("rat_cortical_kosnik_acute_bic_heterogeneity", {})
        v_tt = float(kb.get("median_var_date_x_bic_in_bl_sd2", 0.30))
        regimes.append((
            "Rat_Acute_Kosnik_BIC_MultiSite",
            0.15, k["var_date"], k["var_plate"], k["var_well_resid"], v_tt,
        ))

    rows = []
    seed = 90000
    for rname, v_site, v_top, v_mid, v_res, v_tt in regimes:
        for design in ["within_plate", "between_plate", "unpaired_site"]:
            for v_st in [0.0, 0.05, 0.15, 0.25]:
                for eff in [0.0, 0.8, 1.0]:
                    for n_sites in [2, 3, 4, 5, 6, 8]:
                        seed += 1
                        r = simulate_multisite_power_cell(
                            n_sites=n_sites,
                            n_top_per_site=3,
                            n_mid_per_top=2,
                            n_wells_per_cond_per_mid=6,
                            var_site=v_site,
                            var_top=v_top,
                            var_mid=v_mid,
                            var_resid=v_res,
                            effect_sd=eff,
                            design=design,
                            var_site_x_trt=v_st,
                            var_top_x_trt=v_tt,
                            n_sims=n_sims,
                            alpha=0.05,
                            seed=seed,
                        )
                        r["regime"] = rname
                        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sensitivity_multisite_power.csv", index=False)
    print("\n=== Sensitivity 3: 4-Level Multi-Site Power (Human hiPSC within-plate, K=3 donors/lab, d=1.0 SD) ===")
    sub = df[(df["regime"] == "Human_hiPSC_Pavlinek_MultiSite") & (df["design"] == "within_plate") & (df["effect_sd"] == 1.0)]
    print(sub.pivot(index="n_sites", columns="var_site_x_trt", values="reject_site_level").round(3).to_string())
    sub0 = df[(df["regime"] == "Human_hiPSC_Pavlinek_MultiSite") & (df["design"] == "within_plate") & (df["effect_sd"] == 0.0) & (df["n_sites"] == 4)]
    print("  Null Type-I at L=4 labs (donor-pooled ignoring site vs site-level):")
    for _, rr in sub0.iterrows():
        print(f"    var_site*trt={rr['var_site_x_trt']:.2f}: donor_pooled={rr['reject_donor_pooled']:.3f}, site_level={rr['reject_site_level']:.3f}, reml={rr['reject_reml_lmm']:.3f}")
    return df


def make_fig6(
    part1_dir: pathlib.Path,
    part2_dir: pathlib.Path,
    ms_df: pd.DataFrame,
    mech3_df: pd.DataFrame,
    fig_path: pathlib.Path,
) -> None:
    """Figure 6: Multi-site ISTAND power, Cross-Preparation Variance + Pavlinek Identifiability, and 1,000-Perm FDR Rung 5."""
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.8,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)

    # Panel A: 4-Level Multi-Site Power (Human hiPSC within-plate, K=3 donors/lab, d=1.0 SD)
    ax = axes[0]
    sub = ms_df[(ms_df["regime"] == "Human_hiPSC_Pavlinek_MultiSite") & (ms_df["design"] == "within_plate") & (ms_df["effect_sd"] == 1.0)]
    sub0 = ms_df[(ms_df["regime"] == "Human_hiPSC_Pavlinek_MultiSite") & (ms_df["design"] == "within_plate") & (ms_df["effect_sd"] == 0.0) & (ms_df["n_sites"] == 4)]
    palette = {0.0: "#1b9e77", 0.05: "#7570b3", 0.15: "#d95f02", 0.25: "#e7298a"}
    for v_st, color in palette.items():
        g = sub[np.isclose(sub["var_site_x_trt"], v_st)].sort_values("n_sites")
        t1_dp = float(sub0[np.isclose(sub0["var_site_x_trt"], v_st)]["reject_donor_pooled"].iloc[0])
        ax.plot(
            g["n_sites"], g["reject_site_level"], "o-", color=color, lw=2.0,
            label=rf"$\sigma^2_{{\mathrm{{site}}\times\mathrm{{trt}}}}={v_st:.2f}$ (pool T1={t1_dp*100:.0f}%)",
        )
    ax.axhline(0.80, color="black", linestyle="--", lw=1.0, alpha=0.7)
    ax.axhline(0.90, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("Independent laboratories / sites (L; K=3 donors/lab)")
    ax.set_ylabel("Site-level paired power (d = 1.0 SD)")
    ax.set_xlim(1.7, 8.4)
    ax.set_ylim(0, 1.05)
    ax.set_title("A. 4-Level Multi-Site ISTAND Power\n(Donor-pooled null Type-I in legend)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6)

    # Panel B: Cross-preparation non-well ICC with exact bootstrap 95% CIs + Pavlinek Comp-1 identifiability
    ax = axes[1]
    pav29 = pd.read_csv(part1_dir / "pavlinek_age29_variance_components.csv")
    ident = pd.read_csv(part1_dir / "pavlinek_identifiability_audit.csv")
    epa = pd.read_csv(part1_dir / "epa_vehicle_variance_components.csv")
    kos_path = part1_dir / "kosnik_acute_variance_components.csv"

    p_mfr = pav29[pav29["endpoint"] == "log1p_mfr"].iloc[0]
    p_c1 = ident[(ident["model"] == "age29_component1_connected") & (ident["endpoint"] == "log1p_mfr")].iloc[0]
    e_mfr = epa[(epa["endpoint"] == "firing_rate_mean") & (epa["scale"] == "log1p")].iloc[0]

    bars = [
        ("Human Organoid\nPavlinek DPD-29 (6 lines)", p_mfr["icc_non_well_total"], p_mfr["icc_non_well_total_ci_lo"], p_mfr["icc_non_well_total_ci_hi"], "#1b9e77"),
        ("Human Organoid\nPavlinek Comp-1 (4 lines)", p_c1["icc_non_well_total"], np.nan, np.nan, "#66c2a5"),
        ("Rat Dev. NFA DIV-12\nEPA Vehicle (166 pl.)", e_mfr["icc_non_well_total"], e_mfr["icc_non_well_total_ci_lo"], e_mfr["icc_non_well_total_ci_hi"], "#d95f02"),
    ]
    if kos_path.exists():
        kos = pd.read_csv(kos_path)
        k_bl = kos[(kos["stratum"] == "DMSO_baseline") & (kos["endpoint"] == "log1p_mfr")].iloc[0]
        k_all = kos[(kos["stratum"] == "all_qc_baseline") & (kos["endpoint"] == "log1p_mfr")].iloc[0]
        k_del = kos[(kos["stratum"] == "DMSO_paired_delta") & (kos["endpoint"] == "log1p_mfr")].iloc[0]
        bars.extend([
            ("Rat Acute Baseline\nKosnik DMSO (205 pl.)", k_bl["icc_non_well_total"], k_bl["icc_non_well_total_ci_lo"], k_bl["icc_non_well_total_ci_hi"], "#7570b3"),
            ("Rat Acute Baseline\nKosnik All-QC (9,053 w)", k_all["icc_non_well_total"], k_all["icc_non_well_total_ci_lo"], k_all["icc_non_well_total_ci_hi"], "#8da0cb"),
            ("Rat Acute Paired Δ\nKosnik DMSO (DOSE−BL)", k_del["icc_non_well_total"], k_del["icc_non_well_total_ci_lo"], k_del["icc_non_well_total_ci_hi"], "#e7298a"),
        ])
    yp = np.arange(len(bars))[::-1]
    for y, (lbl, val, lo, hi, col) in zip(yp, bars):
        ax.barh(y, val, color=col, alpha=0.88, height=0.62)
        if np.isfinite(lo) and np.isfinite(hi):
            ax.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor="#111111", capsize=3.5, lw=1.4)
            ax.text(hi + 0.015, y, f"{val:.2f}", va="center", fontsize=8.3, color="#222222")
        else:
            ax.text(val + 0.015, y, f"{val:.2f}", va="center", fontsize=8.3, color="#222222")
    ax.set_yticks(yp)
    ax.set_yticklabels([b[0] for b in bars], fontsize=8.2)
    ax.set_xlim(0, 0.92)
    ax.set_xlabel("Non-well variance share on log1p(MFR) [95% boot CI]")
    ax.set_title("B. Cross-Preparation Non-Well ICC\n(3 Stratified Preparations + Comp-1 Check)")

    # Panel C: 1,000-Perm Rung 5 BH-FDR (6-class & exploratory 3-class mechanism transfer)
    ax = axes[2]
    p2 = pd.read_csv(part2_dir / "leakage_ladder_all_results.csv")
    r5 = p2[(p2["dataset"] == "Kapucu_CrossSpecies") & (p2["task"] == "6class_drug_baseline_norm_spike_well")]
    m3 = mech3_df[mech3_df["task"] == "logratio_eps_1e-3"]

    groups_c = [
        ("6-Class\nRat→Hum", r5[r5["rung"] == "Rung5_Species_Rat_to_Human"]),
        ("6-Class\nHum→Rat", r5[r5["rung"] == "Rung5_Species_Human_to_Rat"]),
        ("3-Mech*\nRat→Hum", m3[m3["rung"] == "Rat_to_Human"]),
        ("3-Mech*\nHum→Rat", m3[m3["rung"] == "Human_to_Rat"]),
    ]
    xc = np.arange(len(groups_c))
    w = 0.25
    clfs = [("LogReg_L2", "#1b9e77"), ("RandomForest", "#7570b3"), ("SVM_RBF", "#d95f02")]
    for j, (clf, col) in enumerate(clfs):
        vals, qs = [], []
        for _, gdf in groups_c:
            sub_c = gdf[gdf["classifier"] == clf]
            vals.append(float(sub_c["oof_auroc"].iloc[0]) if len(sub_c) else np.nan)
            qs.append(float(sub_c["perm_q_bh"].iloc[0]) if len(sub_c) else np.nan)
        pos = xc + (j - 1) * w
        ax.bar(pos, vals, width=w * 0.9, color=col, alpha=0.88, label=clf)
        for px, nv, qv in zip(pos, vals, qs):
            if np.isfinite(nv) and np.isfinite(qv):
                mark = "**" if qv < 0.01 else ("*" if qv < 0.05 else "")
                if mark:
                    ax.text(px, nv + 0.015, mark, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.axhline(0.50, color="gray", linestyle=":", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([g[0] for g in groups_c], fontsize=8.5)
    ax.set_ylim(0.35, 1.15)
    ax.set_ylabel("Baseline-Norm Macro-AUROC (1,000 perms)")
    ax.set_title("C. Rung 5 BH-FDR (*q<0.05, **q<0.01)\n(*3-Mech = Exploratory Control/Hyp/Silencer)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path}")


def make_fig5(sens_df: pd.DataFrame, cm_raw: np.ndarray, cm_norm: np.ndarray, fig_path: pathlib.Path) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(
        1, 3, figsize=(15.4, 4.7), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]}
    )

    # Panel A: Donor x Drug heterogeneity power curves (within-plate, d=1.0 SD)
    ax = axes[0]
    sub = sens_df[(sens_df["design"] == "within_plate") & (sens_df["effect_sd"] == 1.0)]
    palette = {0.0: "#1b9e77", 0.05: "#7570b3", 0.15: "#d95f02", 0.25: "#e7298a"}
    for v_int, color in palette.items():
        g = sub[np.isclose(sub["var_top_x_trt"], v_int)].sort_values("n_top")
        ax.plot(
            g["n_top"], g["reject_top_level"], "o-", color=color, lw=2,
            label=rf"$\sigma^2_{{\mathrm{{donor}}\times\mathrm{{drug}}}} = {v_int:.2f}$",
        )
    ax.axhline(0.80, color="black", linestyle="--", lw=1.0, alpha=0.7)
    ax.axhline(0.90, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax.text(12.15, 0.805, "80%", fontsize=8)
    ax.text(12.15, 0.905, "90%", fontsize=8)
    ax.set_xlabel("Independent human donor lines (2 plates/line, 6 wells/arm/plate)")
    ax.set_ylabel("Donor-level paired power (d = 1.0 SD)")
    ax.set_xlim(1.7, 12.8)
    ax.set_ylim(0, 1.04)
    ax.set_title("A. Sensitivity to Donor × Drug Heterogeneity\n(Human hiPSC within-plate paired)")
    ax.legend(frameon=False, loc="lower right")

    # Panel B & C: Raw vs Baseline-Normalized Rat -> Human confusion matrices (dynamically formatted!)
    def _cm_stats(cm: np.ndarray) -> Tuple[int, int, float]:
        ok = int(np.trace(cm))
        tot = int(cm.sum())
        recalls = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        return ok, tot, 100.0 * float(np.mean(recalls))

    ok_r, tot_r, ba_r = _cm_stats(cm_raw)
    ok_n, tot_n, ba_n = _cm_stats(cm_norm)
    for idx, (cm, title) in enumerate([
        (cm_raw, f"B. Rat → Human Transfer: Raw\n(BalAcc = {ba_r:.1f}%, {ok_r}/{tot_r} correct)"),
        (cm_norm, f"C. Rat → Human: Baseline Log-Ratio\n(BalAcc = {ba_n:.1f}%, {ok_n}/{tot_n} correct)"),
    ]):
        ax = axes[idx + 1]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 4))
        ax.set_xticks(range(len(DRUG_ORDER)))
        ax.set_yticks(range(len(DRUG_ORDER)))
        ax.set_xticklabels(DRUG_ORDER, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticklabels(DRUG_ORDER, fontsize=8.5)
        ax.set_xlabel("Predicted (trained on Rat)")
        if idx == 0:
            ax.set_ylabel("True Human hPSC drug")
        ax.set_title(title)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                ax.text(
                    c, r, str(val), ha="center", va="center",
                    color="white" if val >= 3 else "#222222",
                    fontsize=9, fontweight="bold" if r == c else "normal",
                )

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run post-hoc sensitivity analyses and Fig 5.")
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-dir", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--n-sims", type=int, default=2000)
    args = parser.parse_args()

    out_dir = args.results_dir / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    sens_df = run_donor_x_drug_sweep(args.results_dir / "part1", out_dir, n_sims=args.n_sims)
    cm_raw, cm_norm, _, _ = run_kapucu_per_drug_confusion(args.results_dir / "part2", out_dir)
    mech3_df = run_kapucu_3class_mechanism_transfer(args.results_dir / "part2", out_dir, n_perm=1000)
    ms_df = run_multisite_power_sweep(args.results_dir / "part1", out_dir, n_sims=args.n_sims)
    make_fig5(sens_df, cm_raw, cm_norm, args.results_dir / "figures" / "fig5_sensitivity_and_confusion.png")
    make_fig6(
        args.results_dir / "part1",
        args.results_dir / "part2",
        ms_df,
        mech3_df,
        args.results_dir / "figures" / "fig6_multisite_identifiability_and_fdr.png",
    )


if __name__ == "__main__":
    main()
