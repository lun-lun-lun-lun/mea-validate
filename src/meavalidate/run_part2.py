"""Run all pre-registered Part 2 analyses (5-rung MEA split-leakage & cross-hierarchy
generalization ladder across Kapucu 2022, Lonardoni 2018, Pavlinek 2026 E2,
EPA ToxCast MEA NFA DIV-12, and Trujillo 2019 sanity benchmark).

Usage:
    python -I -m pharma_nam.run_part2 --data-root ~/pharma_data --out-dir results\\part2
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import warnings
from typing import List

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

import numpy as np
import pandas as pd

from meavalidate.leakage_ladder import (
    GroupedMEACV,
    WINDOW_FEATURE_NAMES,
    evaluate_cross_species_transfer,
    evaluate_cv_rung,
    extract_window_features_from_unit,
)
from meavalidate.loaders import (
    DEFAULT_DATA_ROOT,
    load_epa_auc_tcplfit2,
    load_epa_nfa_rval_zval,
    load_kapucu_meartools,
    load_kapucu_spikes_by_well,
    load_lonardoni_recordings,
    load_pavlinek_e2,
    load_trujillo_spikes,
)


def run_kapucu_ladder(data_root: pathlib.Path, out_dir: pathlib.Path, n_perm: int) -> pd.DataFrame:
    print("=== 2A. Kapucu 2022: Rung 1 (Window) -> Rung 2 (Well) -> Rung 5 (Rat <-> Human) ===")
    results: List[pd.DataFrame] = []

    # Extract (or load cached) 30 s window features for Rat & Human (Pharma + Baseline)
    cache_kap = out_dir / "kapucu_30s_window_features.csv"
    win_tables = {}
    if cache_kap.exists():
        cached = pd.read_csv(cache_kap)
        if "condition" in cached.columns:
            for (sp, cond), grp in cached.groupby(["species", "condition"]):
                win_tables[(sp, cond)] = grp.reset_index(drop=True)
            print(f"  Loaded cached {len(cached)} Kapucu 30s windows from {cache_kap.name}")
    if len(win_tables) < 4:
        win_tables = {}
        for sp in ["Rat", "hPSC"]:
            for cond in ["Pharma", "Baseline"]:
                spikes_by_well, exp_log, dur = load_kapucu_spikes_by_well(data_root, species=sp, condition=cond)
                well_to_trt = dict(zip(exp_log["well"], exp_log["treatment"]))
                dfs = []
                for w, ch_dict in sorted(spikes_by_well.items()):
                    wdf = extract_window_features_from_unit(ch_dict, duration_sec=dur, window_sec=30.0, n_total_channels=16)
                    wdf["well"] = w
                    wdf["species"] = sp
                    wdf["condition"] = cond
                    wdf["treatment"] = well_to_trt[w]
                    dfs.append(wdf)
                win_tables[(sp, cond)] = pd.concat(dfs, ignore_index=True)
                print(f"  Extracted {len(win_tables[(sp, cond)])} windows ({dur:.1f}s) for {sp}_{cond} ({len(spikes_by_well)} wells)")
        pd.concat(win_tables.values(), ignore_index=True).to_csv(cache_kap, index=False)

    # Rung 1 (leaky window random) vs Rung 2 (well-held-out) on 30 s spike windows (6-class drug ID)
    for sp in ["Rat", "hPSC"]:
        df_w = win_tables[(sp, "Pharma")].copy()
        n_splits = 4 if sp == "hPSC" else 5  # hPSC has 4 wells per drug class
        r1 = evaluate_cv_rung(
            df_w, WINDOW_FEATURE_NAMES, "treatment",
            GroupedMEACV("random_leaky", n_splits=n_splits, random_state=42),
            group_col=None, perm_unit_col="well", n_permutations=n_perm,
            dataset_name=f"Kapucu_{sp}_spikes", task_name="6class_drug_30s_windows", rung_name="Rung1_Window_Random_Leaky",
        )
        r2 = evaluate_cv_rung(
            df_w, WINDOW_FEATURE_NAMES, "treatment",
            GroupedMEACV("group_kfold", n_splits=n_splits, random_state=42),
            group_col="well", perm_unit_col="well", n_permutations=n_perm,
            dataset_name=f"Kapucu_{sp}_spikes", task_name="6class_drug_30s_windows", rung_name="Rung2_Well_HeldOut",
        )
        results.extend([r1, r2])
        print(f"  [Kapucu {sp} 30s windows] LogReg AUROC: Rung1(Window)={r1.loc[0,'oof_auroc']:.3f} -> Rung2(Well)={r2.loc[0,'oof_auroc']:.3f}")

    # Well-level meaRtools features: Rung 2 (within-species well CV) & Rung 5 (Rat <-> Human transfer)
    kap = load_kapucu_meartools(data_root)
    mea_cols = ["mfr_active", "bursts_per_min", "mean_dur", "mean_freq_in_burst", "mean_spikes_in_burst", "nae", "per_spikes_in_burst", "sttc"]
    norm_cols = [f"logratio_{c}" for c in mea_cols]

    well_dfs = {}
    for sp in ["Rat", "hPSC"]:
        ph = kap[f"{sp}_Pharma"].copy()
        bl = kap[f"{sp}_Baseline"].copy()
        m = ph.merge(bl[["well"] + mea_cols], on="well", suffixes=("", "_bl"))
        for c in mea_cols:
            # Handle NA/negative STTC gracefully: shift/clip before log ratio for non-negative, diff for STTC
            if c == "sttc":
                m[f"logratio_{c}"] = m[c] - m[f"{c}_bl"]
            else:
                v1 = np.maximum(m[c].fillna(0.0), 0.0)
                v0 = np.maximum(m[f"{c}_bl"].fillna(0.0), 0.0)
                m[f"logratio_{c}"] = np.log((v1 + 1e-3) / (v0 + 1e-3))
        well_dfs[sp] = m

        n_splits = 4 if sp == "hPSC" else 5
        for fset_name, fcols in [("raw_meartools", mea_cols), ("baseline_norm_meartools", norm_cols)]:
            r2w = evaluate_cv_rung(
                m, fcols, "treatment",
                GroupedMEACV("group_kfold", n_splits=n_splits, random_state=42),
                group_col="well", perm_unit_col="well", n_permutations=n_perm,
                dataset_name=f"Kapucu_{sp}_well", task_name=f"6class_drug_{fset_name}", rung_name="Rung2_Well_HeldOut",
            )
            results.append(r2w)

    # Rung 5: Cross-species transfer (Rat -> Human and Human -> Rat)
    for fset_name, fcols in [("raw_meartools", mea_cols), ("baseline_norm_meartools", norm_cols)]:
        r5_rh = evaluate_cross_species_transfer(
            well_dfs["Rat"], well_dfs["hPSC"], fcols, "treatment",
            dataset_name="Kapucu_CrossSpecies", task_name=f"6class_drug_{fset_name}", rung_name="Rung5_Species_Rat_to_Human",
            n_permutations=n_perm,
        )
        r5_hr = evaluate_cross_species_transfer(
            well_dfs["hPSC"], well_dfs["Rat"], fcols, "treatment",
            dataset_name="Kapucu_CrossSpecies", task_name=f"6class_drug_{fset_name}", rung_name="Rung5_Species_Human_to_Rat",
            n_permutations=n_perm,
        )
        results.extend([r5_rh, r5_hr])
        print(
            f"  [Kapucu Rung5 {fset_name}] LogReg AUROC: Rat->Human={r5_rh.loc[0,'oof_auroc']:.3f} "
            f"(BalAcc={r5_rh.loc[0,'oof_bal_acc']:.3f}), Human->Rat={r5_hr.loc[0,'oof_auroc']:.3f} "
            f"(BalAcc={r5_hr.loc[0,'oof_bal_acc']:.3f})"
        )

    # Also Rung 5 on well-averaged 30s spike features (raw & baseline log-ratio)
    agg_dfs = {}
    for sp in ["Rat", "hPSC"]:
        ph_agg = win_tables[(sp, "Pharma")].groupby(["well", "treatment"], as_index=False)[WINDOW_FEATURE_NAMES].mean()
        bl_agg = win_tables[(sp, "Baseline")].groupby("well", as_index=False)[WINDOW_FEATURE_NAMES].mean()
        m = ph_agg.merge(bl_agg, on="well", suffixes=("", "_bl"))
        for c in WINDOW_FEATURE_NAMES:
            if c == "mean_pair_corr_100ms":
                m[f"logratio_{c}"] = m[c] - m[f"{c}_bl"]
            else:
                v1 = np.maximum(m[c].fillna(0.0), 0.0)
                v0 = np.maximum(m[f"{c}_bl"].fillna(0.0), 0.0)
                m[f"logratio_{c}"] = np.log((v1 + 1e-3) / (v0 + 1e-3))
        agg_dfs[sp] = m

    win_norm_cols = [f"logratio_{c}" for c in WINDOW_FEATURE_NAMES]
    for fset_name, fcols in [("raw_spike_well", WINDOW_FEATURE_NAMES), ("baseline_norm_spike_well", win_norm_cols)]:
        results.append(evaluate_cross_species_transfer(
            agg_dfs["Rat"], agg_dfs["hPSC"], fcols, "treatment",
            dataset_name="Kapucu_CrossSpecies", task_name=f"6class_drug_{fset_name}", rung_name="Rung5_Species_Rat_to_Human",
            n_permutations=n_perm,
        ))
        results.append(evaluate_cross_species_transfer(
            agg_dfs["hPSC"], agg_dfs["Rat"], fcols, "treatment",
            dataset_name="Kapucu_CrossSpecies", task_name=f"6class_drug_{fset_name}", rung_name="Rung5_Species_Human_to_Rat",
            n_permutations=n_perm,
        ))

    return pd.concat(results, ignore_index=True)


def run_lonardoni_ladder(data_root: pathlib.Path, out_dir: pathlib.Path, n_perm: int) -> pd.DataFrame:
    print("\n=== 2B. Lonardoni 2018 (4,096-ch CMOS MEA): Rung 1 (Window) -> Rung 2 (Culture-Held-Out) ===")
    results: List[pd.DataFrame] = []
    for drug in ["BIC", "APV"]:
        cache_lon = out_dir / f"lonardoni_{drug}_30s_windows.csv"
        if cache_lon.exists():
            df = pd.read_csv(cache_lon)
        else:
            recs = load_lonardoni_recordings(data_root, drug=drug)
            dfs = []
            for cid, cond, ch_dict, dur in recs:
                wdf = extract_window_features_from_unit(ch_dict, duration_sec=dur, window_sec=30.0)
                wdf["culture"] = cid
                wdf["condition"] = cond
                wdf["rec_unit"] = f"{cid}_{cond}"
                dfs.append(wdf)
            df = pd.concat(dfs, ignore_index=True)
            df.to_csv(cache_lon, index=False)

        n_cult = df["culture"].nunique()
        r1 = evaluate_cv_rung(
            df, WINDOW_FEATURE_NAMES, "condition",
            GroupedMEACV("random_leaky", n_splits=5, random_state=42),
            group_col=None, perm_unit_col="culture", n_permutations=n_perm,
            dataset_name=f"Lonardoni_{drug}", task_name=f"{drug}_vs_basal_30s_windows", rung_name="Rung1_Window_Random_Leaky",
        )
        r2 = evaluate_cv_rung(
            df, WINDOW_FEATURE_NAMES, "condition",
            GroupedMEACV("leave_one_group_out", random_state=42),
            group_col="culture", perm_unit_col="culture", n_permutations=n_perm,
            dataset_name=f"Lonardoni_{drug}", task_name=f"{drug}_vs_basal_30s_windows", rung_name=f"Rung2_Culture_LOCO_{n_cult}cultures",
        )
        results.extend([r1, r2])
        print(f"  [Lonardoni {drug}, {n_cult} cultures, {len(df)} windows] LogReg AUROC: Rung1(Window)={r1.loc[0,'oof_auroc']:.3f} -> Rung2(Culture)={r2.loc[0,'oof_auroc']:.3f}")
    return pd.concat(results, ignore_index=True)


def run_pavlinek_e2_ladder(data_root: pathlib.Path, out_dir: pathlib.Path, n_perm: int) -> pd.DataFrame:
    print("\n=== 2C. Pavlinek 2026 E2 (4 human donor lines): Rung 1 (Day) -> Rung 2 (Well) -> Rung 4 (Donor-Line) ===")
    df = load_pavlinek_e2(data_root)
    # Fixed core Axion well features (pre-specified, zero outcome peeking)
    core_cols = [
        "Number of Spikes",
        "Mean Firing Rate (Hz)",
        "ISI Coefficient of Variation - Avg",
        "Number of Active Electrodes",
        "Weighted Mean Firing Rate (Hz)",
        "Number of Bursts",
        "Number of Bursting Electrodes",
        "Burst Duration - Avg (sec)",
        "Number of Spikes per Burst - Avg",
        "Mean ISI within Burst - Avg (sec)",
        "Inter-Burst Interval - Avg (sec)",
        "Burst Frequency - Avg (Hz)",
        "Burst Percentage - Avg",
        "Number of Network Bursts",
        "Network Burst Frequency",
        "Area Under Normalized Cross-Correlation",
        "Kreuz SPIKE Distance",
    ]
    for c in core_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    results: List[pd.DataFrame] = []

    # Raw features: Rung 1 (random row/day) -> Rung 2 (well-held-out) -> Rung 4 (donor-line-held-out)
    r1 = evaluate_cv_rung(
        df, core_cols, "treatment_clean",
        GroupedMEACV("random_leaky", n_splits=5, random_state=42),
        group_col=None, perm_unit_col="well_uid", n_permutations=n_perm,
        dataset_name="Pavlinek_E2_4lines", task_name="E2_vs_Vehicle_raw", rung_name="Rung1_RowDay_Random_Leaky",
    )
    r2 = evaluate_cv_rung(
        df, core_cols, "treatment_clean",
        GroupedMEACV("group_kfold", n_splits=5, random_state=42),
        group_col="well_uid", perm_unit_col="well_uid", n_permutations=n_perm,
        dataset_name="Pavlinek_E2_4lines", task_name="E2_vs_Vehicle_raw", rung_name="Rung2_Well_HeldOut",
    )
    r4 = evaluate_cv_rung(
        df, core_cols, "treatment_clean",
        GroupedMEACV("leave_one_group_out", random_state=42),
        group_col="donor_line", perm_unit_col="well_uid", n_permutations=n_perm,
        dataset_name="Pavlinek_E2_4lines", task_name="E2_vs_Vehicle_raw", rung_name="Rung4_DonorLine_LOGO",
    )
    results.extend([r1, r2, r4])
    print(f"  [Pavlinek E2 raw] LogReg AUROC: Rung1(Day)={r1.loc[0,'oof_auroc']:.3f} -> Rung2(Well)={r2.loc[0,'oof_auroc']:.3f} -> Rung4(Donor)={r4.loc[0,'oof_auroc']:.3f}")

    # Donor-line-centered (vehicle-baseline-adjusted per donor line) check for Rung 4
    df_norm = df.copy()
    veh_means = df[df["treatment_clean"] == "Vehicle"].groupby("donor_line")[core_cols].transform("mean")
    veh_map = df[df["treatment_clean"] == "Vehicle"].groupby("donor_line")[core_cols].mean()
    veh_sd_map = df[df["treatment_clean"] == "Vehicle"].groupby("donor_line")[core_cols].std().replace(0, np.nan)
    for c in core_cols:
        mu = df_norm["donor_line"].map(veh_map[c])
        sd = df_norm["donor_line"].map(veh_sd_map[c]).fillna(1.0)
        df_norm[c] = (df_norm[c] - mu) / sd

    r4_norm = evaluate_cv_rung(
        df_norm, core_cols, "treatment_clean",
        GroupedMEACV("leave_one_group_out", random_state=42),
        group_col="donor_line", perm_unit_col="well_uid", n_permutations=n_perm,
        dataset_name="Pavlinek_E2_4lines", task_name="E2_vs_Vehicle_donorVehZscore", rung_name="Rung4_DonorLine_LOGO",
    )
    results.append(r4_norm)
    print(f"  [Pavlinek E2 donor-veh-zscore] LogReg AUROC: Rung4(Donor)={r4_norm.loc[0,'oof_auroc']:.3f}")
    return pd.concat(results, ignore_index=True)


def run_epa_nfa_ladder(data_root: pathlib.Path, out_dir: pathlib.Path, n_perm: int) -> pd.DataFrame:
    print("\n=== 2D. EPA ToxCast MEA NFA DIV-12: Rung 2 (Well) -> Rung 3 (Plate / Date / Chemical) ===")
    raw = load_epa_nfa_rval_zval(data_root)
    # Assign deterministic per-well index within (plate_id, spid, treatment, conc, wllt, acnm)
    key_cols = ["date", "plate_id", "spid", "treatment", "conc", "wllt"]
    raw["rep_idx"] = raw.groupby(key_cols + ["acnm"]).cumcount()

    wide_rval = raw.pivot_table(index=key_cols + ["rep_idx"], columns="acnm", values="rval", aggfunc="first").reset_index()
    wide_zval = raw.pivot_table(index=key_cols + ["rep_idx"], columns="acnm", values="z.val", aggfunc="first").reset_index()
    acnm_cols = sorted(raw["acnm"].unique().tolist())

    # Attach EPA tcplfit2 AUC active-hit label (max hitcall >= 0.9 across endpoints per chemical)
    auc = load_epa_auc_tcplfit2(data_root)
    auc["chnm_lower"] = auc["chnm"].astype(str).str.strip().str.lower()
    auc["hitcall"] = pd.to_numeric(auc["hitcall"], errors="coerce")
    hit_map = (auc.groupby("chnm_lower")["hitcall"].max() >= 0.9).astype(int).to_dict()

    results: List[pd.DataFrame] = []
    for scale_name, wdf in [("raw_rval", wide_rval), ("plate_veh_zval", wide_zval)]:
        wdf = wdf.copy()
        wdf["well_uid"] = [f"epa_w{i}" for i in range(len(wdf))]

        # Task A: High-dose treated (top conc per chemical) vs Vehicle controls (wllt == 'n')
        max_c = wdf[wdf["wllt"] == "t"].groupby("treatment")["conc"].transform("max")
        is_top = pd.Series(False, index=wdf.index)
        is_top.loc[max_c.index] = (wdf.loc[max_c.index, "conc"] == max_c)
        df_a = wdf[(wdf["wllt"] == "n") | is_top].copy()
        df_a["label"] = np.where(df_a["wllt"] == "t", "HighDose_Treated", "Vehicle")

        for rung_name, mode, gcol in [
            ("Rung2_Well_Random", "random_leaky", None),
            ("Rung3a_Plate_HeldOut", "group_kfold", "plate_id"),
            ("Rung3b_CultureDate_HeldOut", "group_kfold", "date"),
        ]:
            r = evaluate_cv_rung(
                df_a, acnm_cols, "label",
                GroupedMEACV(mode, n_splits=5, random_state=42),
                group_col=gcol, perm_unit_col="plate_id" if gcol == "plate_id" else "well_uid",
                n_permutations=n_perm,
                dataset_name="EPA_NFA_DIV12", task_name=f"HighDose_vs_Vehicle_{scale_name}", rung_name=rung_name,
            )
            results.append(r)

        # Task B: EPA tcplfit2 Active (max hitcall >= 0.9) vs Inactive high-dose treated wells
        df_b = wdf[is_top].copy()
        df_b["active_hit"] = df_b["treatment"].astype(str).str.strip().str.lower().map(hit_map)
        df_b = df_b[df_b["active_hit"].isin([0, 1])].copy()
        df_b["label"] = np.where(df_b["active_hit"] == 1, "EPA_Active", "EPA_Inactive")

        for rung_name, mode, gcol in [
            ("Rung2_Well_Random", "random_leaky", None),
            ("Rung3a_Plate_HeldOut", "group_kfold", "plate_id"),
            ("Rung3b_CultureDate_HeldOut", "group_kfold", "date"),
            ("Rung3c_Chemical_HeldOut", "group_kfold", "treatment"),
        ]:
            r = evaluate_cv_rung(
                df_b, acnm_cols, "label",
                GroupedMEACV(mode, n_splits=5, random_state=42),
                group_col=gcol, perm_unit_col="treatment",
                n_permutations=n_perm,
                dataset_name="EPA_NFA_DIV12", task_name=f"EPA_Active_vs_Inactive_{scale_name}", rung_name=rung_name,
            )
            results.append(r)

    out_df = pd.concat(results, ignore_index=True)
    for tname, grp in out_df[out_df["classifier"] == "LogReg_L2"].groupby("task"):
        summary = ", ".join(f"{r['rung']}={r['oof_auroc']:.3f}" for _, r in grp.iterrows())
        print(f"  [EPA {tname}] LogReg AUROC: {summary}")
    return out_df


def run_trujillo_sanity(data_root: pathlib.Path, out_dir: pathlib.Path, n_perm: int) -> pd.DataFrame:
    print("\n=== 2E. Trujillo 2019 (Single-Pair Session-Confound Sanity Benchmark, Ontiveros Stage C) ===")
    spikes_by_well, dur = load_trujillo_spikes(data_root)
    dfs = []
    for wkey, ch_dict in sorted(spikes_by_well.items()):
        cond = wkey.split("_", 1)[0]
        wdf = extract_window_features_from_unit(ch_dict, duration_sec=dur, window_sec=30.0, n_total_channels=64)
        wdf["well"] = wkey
        wdf["condition"] = cond
        dfs.append(wdf)
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(out_dir / "trujillo_30s_windows.csv", index=False)

    r1 = evaluate_cv_rung(
        df, WINDOW_FEATURE_NAMES, "condition",
        GroupedMEACV("random_leaky", n_splits=5, random_state=42),
        group_col=None, perm_unit_col="well", n_permutations=n_perm,
        dataset_name="Trujillo_2019_SessionConfoundSanity", task_name="Drugs_vs_Control_30s_windows",
        rung_name="Rung1_Window_Random_Leaky",
    )
    r2 = evaluate_cv_rung(
        df, WINDOW_FEATURE_NAMES, "condition",
        GroupedMEACV("group_kfold", n_splits=4, random_state=42),
        group_col="well", perm_unit_col="well", n_permutations=n_perm,
        dataset_name="Trujillo_2019_SessionConfoundSanity", task_name="Drugs_vs_Control_30s_windows",
        rung_name="Rung2_Well_HeldOut_StillSessionConfounded",
    )
    print(f"  [Trujillo 12+12 wells, {len(df)} windows] LogReg AUROC: Rung1(Window)={r1.loc[0,'oof_auroc']:.3f}, Rung2(Well, same 2 files)={r2.loc[0,'oof_auroc']:.3f}")
    return pd.concat([r1, r2], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part 2 MEA split-leakage ladder audit.")
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/part2"))
    parser.add_argument("--n-perm", type=int, default=100)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = [
        run_kapucu_ladder(args.data_root, args.out_dir, n_perm=args.n_perm),
        run_lonardoni_ladder(args.data_root, args.out_dir, n_perm=args.n_perm),
        run_pavlinek_e2_ladder(args.data_root, args.out_dir, n_perm=args.n_perm),
        run_epa_nfa_ladder(args.data_root, args.out_dir, n_perm=args.n_perm),
        run_trujillo_sanity(args.data_root, args.out_dir, n_perm=args.n_perm),
    ]
    full = pd.concat(frames, ignore_index=True)
    full.to_csv(args.out_dir / "leakage_ladder_all_results.csv", index=False)
    print(f"\nPart 2 complete. Saved {len(full)} rows to {args.out_dir / 'leakage_ladder_all_results.csv'}")


if __name__ == "__main__":
    main()
