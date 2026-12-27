"""Run all Part 2 analyses (5-rung MEA split-leakage & cross-hierarchy generalization
ladder across Kapucu 2022, Lonardoni 2018, Pavlinek 2026 E2, EPA ToxCast MEA NFA DIV-12,
and Trujillo 2019 sanity benchmark).

Usage:
    meavalidate-part2 --data-root ~/pharma_data --out-dir results/part2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
from typing import Dict, List

import numpy as np
import pandas as pd

from meavalidate.leakage_ladder import (
    LFP_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    GroupedMEACV,
    adjust_pvalues_bh_holm,
    evaluate_cross_species_transfer,
    evaluate_cv_rung,
    extract_lfp_window_features,
    extract_window_features_from_unit,
)
from meavalidate.loaders import (
    DEFAULT_DATA_ROOT,
    canonicalize_epa_chemical,
    load_epa_auc_tcplfit2,
    load_epa_nfa_rval_zval,
    load_kapucu_meartools,
    load_kapucu_spikes_by_well,
    load_kosnik_acute_mea,
    load_lonardoni_recordings,
    load_pavlinek_e2,
    load_trujillo_lfp,
    load_trujillo_spikes,
)


def _eval_cv_job(kwargs: dict) -> pd.DataFrame:
    return evaluate_cv_rung(**kwargs)


def _eval_cs_job(kwargs: dict) -> pd.DataFrame:
    return evaluate_cross_species_transfer(**kwargs)


def _run_jobs(fn, job_list: List[dict], max_workers: int = 6) -> List[pd.DataFrame]:
    if max_workers <= 1 or len(job_list) <= 1:
        return [fn(j) for j in job_list]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(job_list))) as ex:
        return list(ex.map(fn, job_list))


def _heavy_perm_counts(n_perm: int) -> Dict[str, int]:
    """Per-classifier permutation budget for large N > 500 tables."""
    if n_perm <= 0:
        return {"LogReg_L2": 0, "RandomForest": 0, "SVM_RBF": 0}
    return {
        "LogReg_L2": n_perm,
        "RandomForest": min(n_perm, 20),
        "SVM_RBF": min(n_perm, 20),
    }


def _med_perm_counts(n_perm: int) -> Dict[str, int]:
    """Per-classifier permutation budget for medium N tables."""
    if n_perm <= 0:
        return {"LogReg_L2": 0, "RandomForest": 0, "SVM_RBF": 0}
    return {
        "LogReg_L2": n_perm,
        "RandomForest": min(n_perm, 40),
        "SVM_RBF": n_perm,
    }


def run_kapucu_ladder(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_perm: int,
    use_cache: bool = False,
    workers: int = 6,
) -> pd.DataFrame:
    print("=== 2A. Kapucu 2022: Rung 1 (Window) -> Rung 2 (Well) -> Rung 5 (Rat <-> Human) ===", flush=True)
    cache_kap = out_dir / "kapucu_30s_window_features.csv"
    win_tables = {}
    if use_cache and cache_kap.exists():
        cached = pd.read_csv(cache_kap)
        if "condition" in cached.columns and all(c in cached.columns for c in WINDOW_FEATURE_NAMES):
            for (sp, cond), grp in cached.groupby(["species", "condition"]):
                win_tables[(sp, cond)] = grp.reset_index(drop=True)
            print(f"  Loaded cached {len(cached)} Kapucu 30s windows from {cache_kap.name}", flush=True)

    if len(win_tables) < 4:
        win_tables = {}
        for sp in ["Rat", "hPSC"]:
            for cond in ["Pharma", "Baseline"]:
                spikes_by_well, exp_log, dur = load_kapucu_spikes_by_well(data_root, species=sp, condition=cond)
                well_to_trt = dict(zip(exp_log["well"], exp_log["treatment"]))
                dfs = []
                for w, ch_dict in sorted(spikes_by_well.items()):
                    wdf = extract_window_features_from_unit(
                        ch_dict, duration_sec=dur, window_sec=30.0, n_total_channels=16
                    )
                    wdf["well"] = w
                    wdf["species"] = sp
                    wdf["condition"] = cond
                    wdf["treatment"] = well_to_trt[w]
                    dfs.append(wdf)
                win_tables[(sp, cond)] = pd.concat(dfs, ignore_index=True)
                print(
                    f"  Extracted {len(win_tables[(sp, cond)])} windows ({dur:.1f}s) "
                    f"for {sp}_{cond} ({len(spikes_by_well)} wells)",
                    flush=True,
                )
        pd.concat(win_tables.values(), ignore_index=True).to_csv(cache_kap, index=False)

    # Queue all Kapucu CV jobs in parallel
    heavy_perms = _heavy_perm_counts(n_perm)
    med_perms = _med_perm_counts(n_perm)
    cv_jobs: List[dict] = []
    for sp in ["Rat", "hPSC"]:
        df_w = win_tables[(sp, "Pharma")].copy()
        n_splits = 4 if sp == "hPSC" else 5
        cv_jobs.append(dict(
            df=df_w, feature_cols=WINDOW_FEATURE_NAMES, label_col="treatment",
            splitter=GroupedMEACV("random_leaky", n_splits=n_splits, random_state=42),
            group_col=None, perm_unit_col="well", n_permutations=n_perm,
            perm_counts_by_clf=heavy_perms,
            dataset_name=f"Kapucu_{sp}_spikes", task_name="6class_drug_30s_windows",
            rung_name="Rung1_Window_Random_Leaky",
        ))
        cv_jobs.append(dict(
            df=df_w, feature_cols=WINDOW_FEATURE_NAMES, label_col="treatment",
            splitter=GroupedMEACV("group_kfold", n_splits=n_splits, random_state=42),
            group_col="well", perm_unit_col="well", n_permutations=n_perm,
            perm_counts_by_clf=heavy_perms,
            dataset_name=f"Kapucu_{sp}_spikes", task_name="6class_drug_30s_windows",
            rung_name="Rung2_Well_HeldOut",
        ))

    kap = load_kapucu_meartools(data_root)
    mea_cols = [
        "mfr_active", "bursts_per_min", "mean_dur", "mean_freq_in_burst",
        "mean_spikes_in_burst", "nae", "per_spikes_in_burst", "sttc",
    ]
    norm_cols = [f"logratio_{c}" for c in mea_cols]

    well_dfs = {}
    for sp in ["Rat", "hPSC"]:
        ph = kap[f"{sp}_Pharma"].copy()
        bl = kap[f"{sp}_Baseline"].copy()
        m = ph.merge(bl[["well"] + mea_cols], on="well", suffixes=("", "_bl"))
        for c in mea_cols:
            if c == "sttc":
                m[f"logratio_{c}"] = m[c] - m[f"{c}_bl"]
            else:
                v1 = np.maximum(m[c].fillna(0.0), 0.0)
                v0 = np.maximum(m[f"{c}_bl"].fillna(0.0), 0.0)
                m[f"logratio_{c}"] = np.log((v1 + 1e-3) / (v0 + 1e-3))
        well_dfs[sp] = m

        n_splits = 4 if sp == "hPSC" else 5
        for fset_name, fcols in [("raw_meartools", mea_cols), ("baseline_norm_meartools", norm_cols)]:
            cv_jobs.append(dict(
                df=m, feature_cols=fcols, label_col="treatment",
                splitter=GroupedMEACV("group_kfold", n_splits=n_splits, random_state=42),
                group_col="well", perm_unit_col="well", n_permutations=n_perm,
                perm_counts_by_clf=med_perms,
                dataset_name=f"Kapucu_{sp}_well", task_name=f"6class_drug_{fset_name}",
                rung_name="Rung2_Well_HeldOut",
            ))

    cv_results = _run_jobs(_eval_cv_job, cv_jobs, max_workers=workers)

    # Queue all 8 Rung 5 cross-species transfer jobs in parallel (full n_perm for ALL 3 classifiers!)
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
    n_perm_r5 = max(n_perm * 10, 1000) if n_perm > 0 else 0
    cs_jobs: List[dict] = []
    for fset_name, fcols, src in [
        ("raw_meartools", mea_cols, well_dfs),
        ("baseline_norm_meartools", norm_cols, well_dfs),
        ("raw_spike_well", WINDOW_FEATURE_NAMES, agg_dfs),
        ("baseline_norm_spike_well", win_norm_cols, agg_dfs),
    ]:
        cs_jobs.append(dict(
            train_df=src["Rat"], test_df=src["hPSC"], feature_cols=fcols, label_col="treatment",
            dataset_name="Kapucu_CrossSpecies", task_name=f"6class_drug_{fset_name}",
            rung_name="Rung5_Species_Rat_to_Human", n_permutations=n_perm_r5,
        ))
        cs_jobs.append(dict(
            train_df=src["hPSC"], test_df=src["Rat"], feature_cols=fcols, label_col="treatment",
            dataset_name="Kapucu_CrossSpecies", task_name=f"6class_drug_{fset_name}",
            rung_name="Rung5_Species_Human_to_Rat", n_permutations=n_perm_r5,
        ))

    cs_df = pd.concat(_run_jobs(_eval_cs_job, cs_jobs, max_workers=workers), ignore_index=True)
    # Apply exact BH-FDR & Holm-Bonferroni adjustment strictly within pre-specified 12-test families
    cs_df["perm_q_bh"] = np.nan
    cs_df["perm_p_holm"] = np.nan
    for fam_mask in [
        cs_df["task"].str.contains("baseline_norm"),
        cs_df["task"].str.contains("_raw_"),
    ]:
        q_bh, p_holm = adjust_pvalues_bh_holm(cs_df.loc[fam_mask, "perm_p_value"].to_numpy())
        cs_df.loc[fam_mask, "perm_q_bh"] = q_bh
        cs_df.loc[fam_mask, "perm_p_holm"] = p_holm

    out = pd.concat(cv_results + [cs_df], ignore_index=True)
    for _, r in cs_df[cs_df["task"].str.contains("baseline_norm")].iterrows():
        print(
            f"  [Kapucu Rung5 {r['task']} | {r['rung']} | {r['classifier']}] "
            f"AUROC={r['oof_auroc']:.3f} BalAcc={r['oof_bal_acc']:.3f} "
            f"p={r['perm_p_value']:.4f} q_BH={r['perm_q_bh']:.4f} p_Holm={r['perm_p_holm']:.4f}",
            flush=True,
        )
    return out


def run_lonardoni_ladder(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_perm: int,
    use_cache: bool = False,
    workers: int = 6,
) -> pd.DataFrame:
    print("\n=== 2B. Lonardoni 2018 (4,096-ch CMOS, exact per-file fs_hz & 4096-ch denom): Rung 1 -> Rung 2 ===", flush=True)
    jobs: List[dict] = []
    for drug in ["BIC", "APV"]:
        cache_lon = out_dir / f"lonardoni_{drug}_30s_windows.csv"
        if use_cache and cache_lon.exists():
            df = pd.read_csv(cache_lon)
        else:
            recs = load_lonardoni_recordings(data_root, drug=drug)
            dfs = []
            for cid, cond, ch_dict, dur in recs:
                wdf = extract_window_features_from_unit(
                    ch_dict, duration_sec=dur, window_sec=30.0, n_total_channels=4096
                )
                wdf["culture"] = cid
                wdf["condition"] = cond
                wdf["rec_unit"] = f"{cid}_{cond}"
                dfs.append(wdf)
            df = pd.concat(dfs, ignore_index=True)
            df.to_csv(cache_lon, index=False)

        n_cult = df["culture"].nunique()
        jobs.append(dict(
            df=df, feature_cols=WINDOW_FEATURE_NAMES, label_col="condition",
            splitter=GroupedMEACV("random_leaky", n_splits=5, random_state=42),
            group_col=None, perm_unit_col="culture", n_permutations=n_perm,
            dataset_name=f"Lonardoni_{drug}", task_name=f"{drug}_vs_basal_30s_windows",
            rung_name="Rung1_Window_Random_Leaky",
        ))
        jobs.append(dict(
            df=df, feature_cols=WINDOW_FEATURE_NAMES, label_col="condition",
            splitter=GroupedMEACV("leave_one_group_out", random_state=42),
            group_col="culture", perm_unit_col="culture", n_permutations=n_perm,
            dataset_name=f"Lonardoni_{drug}", task_name=f"{drug}_vs_basal_30s_windows",
            rung_name=f"Rung2_Culture_LOCO_{n_cult}cultures",
        ))
    out = pd.concat(_run_jobs(_eval_cv_job, jobs, max_workers=workers), ignore_index=True)
    for _, r in out[out["classifier"].isin(["LogReg_L2", "RandomForest"])].iterrows():
        print(
            f"  [{r['dataset']} | {r['rung']} | {r['classifier']}] "
            f"OOF={r['oof_auroc']:.3f} fold_mean={r['fold_auroc_mean']:.3f} "
            f"null={r['perm_auroc_mean']:.3f} ({r['perm_mode']}, p={r['perm_p_value']:.3f})",
            flush=True,
        )
    return out


def run_pavlinek_e2_ladder(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_perm: int,
    workers: int = 6,
) -> pd.DataFrame:
    print("\n=== 2C. Pavlinek 2026 E2 (3 treated human donor lines, measurement=='treated' + paired delta) ===", flush=True)
    e2_all = load_pavlinek_e2(data_root, measurement=None)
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
    ]
    for c in core_cols:
        e2_all[c] = pd.to_numeric(e2_all[c], errors="coerce")

    df = e2_all[e2_all["measurement"] == "treated"].copy().reset_index(drop=True)
    bl = e2_all[(e2_all["measurement"] == "baseline") & (~e2_all["is_duplicate_well_day_meas"])].copy()

    paired = df.merge(
        bl[["well_uid", "treatment_day"] + core_cols],
        on=["well_uid", "treatment_day"],
        suffixes=("", "_bl"),
        how="inner",
    )
    delta_cols = []
    for c in core_cols:
        dc = f"delta_{c}"
        paired[dc] = paired[c] - paired[f"{c}_bl"]
        delta_cols.append(dc)

    df_lf = df.copy()
    don_mu = df_lf.groupby("donor_line")[core_cols].transform("mean")
    don_sd = df_lf.groupby("donor_line")[core_cols].transform("std").replace(0, np.nan).fillna(1.0)
    for c in core_cols:
        df_lf[c] = (df_lf[c] - don_mu[c]) / don_sd[c]

    med_perms = _med_perm_counts(n_perm)
    jobs = [
        dict(
            df=df, feature_cols=core_cols, label_col="treatment_clean",
            splitter=GroupedMEACV("random_leaky", n_splits=5, random_state=42),
            group_col=None, perm_unit_col="well_uid", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Pavlinek_E2_3treated_lines", task_name="E2_vs_Vehicle_treated_raw",
            rung_name="Rung1_RowDay_Random_Leaky",
        ),
        dict(
            df=df, feature_cols=core_cols, label_col="treatment_clean",
            splitter=GroupedMEACV("group_kfold", n_splits=5, random_state=42),
            group_col="well_uid", perm_unit_col="well_uid", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Pavlinek_E2_3treated_lines", task_name="E2_vs_Vehicle_treated_raw",
            rung_name="Rung2_Well_HeldOut",
        ),
        dict(
            df=df, feature_cols=core_cols, label_col="treatment_clean",
            splitter=GroupedMEACV("leave_one_group_out", random_state=42),
            group_col="donor_line", perm_unit_col="well_uid", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Pavlinek_E2_3treated_lines", task_name="E2_vs_Vehicle_treated_raw",
            rung_name="Rung4_DonorLine_LOGO",
        ),
        dict(
            df=paired, feature_cols=delta_cols, label_col="treatment_clean",
            splitter=GroupedMEACV("group_kfold", n_splits=5, random_state=42),
            group_col="well_uid", perm_unit_col="well_uid", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Pavlinek_E2_3treated_lines", task_name="E2_vs_Vehicle_treated_minus_baseline",
            rung_name="Rung2_Well_HeldOut",
        ),
        dict(
            df=paired, feature_cols=delta_cols, label_col="treatment_clean",
            splitter=GroupedMEACV("leave_one_group_out", random_state=42),
            group_col="donor_line", perm_unit_col="well_uid", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Pavlinek_E2_3treated_lines", task_name="E2_vs_Vehicle_treated_minus_baseline",
            rung_name="Rung4_DonorLine_LOGO",
        ),
        dict(
            df=df_lf, feature_cols=core_cols, label_col="treatment_clean",
            splitter=GroupedMEACV("leave_one_group_out", random_state=42),
            group_col="donor_line", perm_unit_col="well_uid", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Pavlinek_E2_3treated_lines", task_name="E2_vs_Vehicle_labelFreeDonorZscore",
            rung_name="Rung4_DonorLine_LOGO",
        ),
    ]
    out = pd.concat(_run_jobs(_eval_cv_job, jobs, max_workers=workers), ignore_index=True)
    for _, r in out[out["classifier"] == "LogReg_L2"].iterrows():
        print(f"  [Pavlinek E2 | {r['task']} | {r['rung']}] LogReg={r['oof_auroc']:.3f} (null={r['perm_auroc_mean']:.3f})", flush=True)
    return out


def run_epa_nfa_ladder(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_perm: int,
    workers: int = 6,
) -> pd.DataFrame:
    print("\n=== 2D. EPA ToxCast MEA NFA DIV-12: Rung 2 (Well) -> Rung 3 (Plate / Date / Chemical) ===", flush=True)
    raw = load_epa_nfa_rval_zval(data_root)
    key_cols = ["date", "plate_id", "spid", "treatment", "conc", "wllt"]
    raw["rep_idx"] = raw.groupby(key_cols + ["acnm"]).cumcount()

    wide_rval = raw.pivot_table(index=key_cols + ["rep_idx"], columns="acnm", values="rval", aggfunc="first").reset_index()
    wide_zval = raw.pivot_table(index=key_cols + ["rep_idx"], columns="acnm", values="z.val", aggfunc="first").reset_index()
    acnm_cols = sorted(raw["acnm"].unique().tolist())

    # Label-FREE plate robust z-score using ALL wells on each plate (zero Vehicle-label access!)
    wide_lf = wide_rval.copy()
    plate_med = wide_rval.groupby("plate_id")[acnm_cols].median()
    plate_mad = (
        wide_rval.groupby("plate_id")[acnm_cols]
        .apply(lambda g: (g - g.median()).abs().median())
        .replace(0.0, np.nan)
    )
    for c in acnm_cols:
        med = wide_lf["plate_id"].map(plate_med[c])
        mad = wide_lf["plate_id"].map(plate_mad[c])
        plate_sd = wide_rval.groupby("plate_id")[c].std().replace(0.0, np.nan)
        scale = (1.4826 * mad).fillna(wide_lf["plate_id"].map(plate_sd)).fillna(1.0)
        wide_lf[c] = (wide_lf[c] - med) / scale

    auc = load_epa_auc_tcplfit2(data_root)
    auc["chnm_canon"] = auc["chnm"].map(canonicalize_epa_chemical)
    auc["hitcall"] = pd.to_numeric(auc["hitcall"], errors="coerce")
    hit_map = (auc.groupby("chnm_canon")["hitcall"].max() >= 0.9).astype(int).to_dict()

    heavy_perms = _heavy_perm_counts(n_perm)
    jobs: List[dict] = []

    for scale_name, wdf in [
        ("raw_rval", wide_rval),
        ("label_free_plate_zscore", wide_lf),
        ("plate_veh_zval_LEAKY_AUDIT", wide_zval),
    ]:
        wdf = wdf.copy()
        wdf["well_uid"] = [f"epa_w{i}" for i in range(len(wdf))]
        wdf["chem_canon"] = wdf["treatment"].map(canonicalize_epa_chemical)
        max_c = wdf[wdf["wllt"] == "t"].groupby("chem_canon")["conc"].transform("max")
        is_top = pd.Series(False, index=wdf.index)
        is_top.loc[max_c.index] = (wdf.loc[max_c.index, "conc"] == max_c)
        df_a = wdf[(wdf["wllt"] == "n") | is_top].copy()
        df_a["label"] = np.where(df_a["wllt"] == "t", "HighDose_Treated", "Vehicle")

        for rung_name, mode, gcol, pcol in [
            ("Rung2_Well_Random", "random_leaky", None, "well_uid"),
            ("Rung3a_Plate_HeldOut", "group_kfold", "plate_id", "plate_id"),
            ("Rung3b_CultureDate_HeldOut", "group_kfold", "date", "date"),
        ]:
            jobs.append(dict(
                df=df_a, feature_cols=acnm_cols, label_col="label",
                splitter=GroupedMEACV(mode, n_splits=5, random_state=42),
                group_col=gcol, perm_unit_col=pcol, n_permutations=n_perm,
                perm_counts_by_clf=heavy_perms,
                dataset_name="EPA_NFA_DIV12", task_name=f"HighDose_vs_Vehicle_{scale_name}",
                rung_name=rung_name,
            ))

    for scale_name, wdf in [
        ("raw_rval", wide_rval),
        ("label_free_plate_zscore", wide_lf),
        ("plate_veh_zval", wide_zval),
    ]:
        wdf = wdf.copy()
        wdf["chem_canon"] = wdf["treatment"].map(canonicalize_epa_chemical)
        max_c = wdf[wdf["wllt"] == "t"].groupby("chem_canon")["conc"].transform("max")
        is_top = pd.Series(False, index=wdf.index)
        is_top.loc[max_c.index] = (wdf.loc[max_c.index, "conc"] == max_c)
        df_b = wdf[is_top].copy()
        df_b["active_hit"] = df_b["chem_canon"].map(hit_map)
        df_b = df_b[df_b["active_hit"].isin([0, 1])].copy()
        df_b["label"] = np.where(df_b["active_hit"] == 1, "EPA_Active", "EPA_Inactive")

        for rung_name, mode, gcol in [
            ("Rung2_Well_Random", "random_leaky", None),
            ("Rung3a_Plate_HeldOut", "group_kfold", "plate_id"),
            ("Rung3b_CultureDate_HeldOut", "group_kfold", "date"),
            ("Rung3c_Chemical_HeldOut", "group_kfold", "chem_canon"),
        ]:
            jobs.append(dict(
                df=df_b, feature_cols=acnm_cols, label_col="label",
                splitter=GroupedMEACV(mode, n_splits=5, random_state=42),
                group_col=gcol, perm_unit_col="chem_canon", n_permutations=n_perm,
                perm_counts_by_clf=heavy_perms,
                dataset_name="EPA_NFA_DIV12", task_name=f"EPA_Active_vs_Inactive_{scale_name}",
                rung_name=rung_name,
            ))

    out_df = pd.concat(_run_jobs(_eval_cv_job, jobs, max_workers=workers), ignore_index=True)
    for tname, grp in out_df[out_df["classifier"] == "RandomForest"].groupby("task"):
        summary = ", ".join(f"{r['rung']}={r['oof_auroc']:.3f}" for _, r in grp.iterrows())
        print(f"  [EPA {tname}] RF AUROC: {summary}", flush=True)
    return out_df


def run_trujillo_sanity(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_perm: int,
    workers: int = 6,
) -> pd.DataFrame:
    print("\n=== 2E. Trujillo 2019 (8 Active Physical Wells, Empty w00..w03 Dropped, Physical-Well Held-Out) ===", flush=True)
    spikes_by_well, dur = load_trujillo_spikes(data_root, drop_empty_wells=True)
    dfs = []
    for wkey, ch_dict in sorted(spikes_by_well.items()):
        cond, phys_well = wkey.split("_", 1)
        wdf = extract_window_features_from_unit(ch_dict, duration_sec=dur, window_sec=30.0, n_total_channels=64)
        wdf["well_session"] = wkey
        wdf["phys_well"] = phys_well
        wdf["condition"] = cond
        dfs.append(wdf)
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(out_dir / "trujillo_30s_windows.csv", index=False)

    med_perms = _med_perm_counts(n_perm)
    jobs = [
        dict(
            df=df, feature_cols=WINDOW_FEATURE_NAMES, label_col="condition",
            splitter=GroupedMEACV("random_leaky", n_splits=5, random_state=42),
            group_col=None, perm_unit_col="phys_well", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Trujillo_2019_SessionConfoundSanity", task_name="Drugs_vs_Control_30s_windows",
            rung_name="Rung1_Window_Random_Leaky",
        ),
        dict(
            df=df, feature_cols=WINDOW_FEATURE_NAMES, label_col="condition",
            splitter=GroupedMEACV("group_kfold", n_splits=4, random_state=42),
            group_col="phys_well", perm_unit_col="phys_well", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Trujillo_2019_SessionConfoundSanity", task_name="Drugs_vs_Control_30s_windows",
            rung_name="Rung2_PhysicalWell_HeldOut_StillSessionConfounded",
        ),
    ]
    out = pd.concat(_run_jobs(_eval_cv_job, jobs, max_workers=workers), ignore_index=True)
    print(
        f"  [Trujillo Spikes: 8 active wells, {len(df)} windows] "
        f"LogReg={out.loc[0,'oof_auroc']:.3f}->{out.loc[3,'oof_auroc']:.3f} | "
        f"RF={out.loc[1,'oof_auroc']:.3f}->{out.loc[4,'oof_auroc']:.3f}",
        flush=True,
    )

    # 2E-LFP: Trujillo 2019 LFP spectral bandpower sanity audit (exact fs_ds=1000 Hz, 60 Hz notch-masked)
    lfp_by_well, fs_ds = load_trujillo_lfp(data_root, drop_empty_wells=True)
    lfp_dfs = []
    for wkey, arr in sorted(lfp_by_well.items()):
        cond, phys_well = wkey.split("_", 1)
        wdf = extract_lfp_window_features(arr, fs_hz=fs_ds, window_sec=30.0, line_freq_hz=60.0)
        wdf["well_session"] = wkey
        wdf["phys_well"] = phys_well
        wdf["condition"] = cond
        lfp_dfs.append(wdf)
    df_lfp = pd.concat(lfp_dfs, ignore_index=True)
    df_lfp.to_csv(out_dir / "trujillo_lfp_30s_windows.csv", index=False)

    lfp_jobs = [
        dict(
            df=df_lfp, feature_cols=LFP_FEATURE_NAMES, label_col="condition",
            splitter=GroupedMEACV("random_leaky", n_splits=5, random_state=42),
            group_col=None, perm_unit_col="phys_well", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Trujillo_2019_SessionConfoundSanity", task_name="Drugs_vs_Control_LFP_30s_windows",
            rung_name="Rung1_Window_Random_Leaky",
        ),
        dict(
            df=df_lfp, feature_cols=LFP_FEATURE_NAMES, label_col="condition",
            splitter=GroupedMEACV("group_kfold", n_splits=4, random_state=42),
            group_col="phys_well", perm_unit_col="phys_well", n_permutations=n_perm,
            perm_counts_by_clf=med_perms,
            dataset_name="Trujillo_2019_SessionConfoundSanity", task_name="Drugs_vs_Control_LFP_30s_windows",
            rung_name="Rung2_PhysicalWell_HeldOut_StillSessionConfounded",
        ),
    ]
    out_lfp = pd.concat(_run_jobs(_eval_cv_job, lfp_jobs, max_workers=workers), ignore_index=True)
    print(
        f"  [Trujillo LFP (fs={fs_ds:.0f} Hz, 60 Hz notch, {len(df_lfp)} windows)] "
        f"LogReg={out_lfp.loc[0,'oof_auroc']:.3f}->{out_lfp.loc[3,'oof_auroc']:.3f} | "
        f"RF={out_lfp.loc[1,'oof_auroc']:.3f}->{out_lfp.loc[4,'oof_auroc']:.3f}",
        flush=True,
    )
    return pd.concat([out, out_lfp], ignore_index=True)


def run_kosnik_acute_ladder(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    n_perm: int,
    workers: int = 6,
) -> pd.DataFrame:
    """2F. US EPA Kosnik 2020 Acute Rat Cortical MEA generalization ladder (BIC vs DMSO & 73 Truth Chemicals)."""
    acute_dir = data_root / "kosnik_2020_epa_acute" / "MEA_Data"
    if not (acute_dir / "MEA_Data_Input.csv").exists():
        print("\n=== 2F. EPA Kosnik 2020 Acute MEA not found under data_root; skipping ===", flush=True)
        return pd.DataFrame()

    print("\n=== 2F. US EPA Kosnik 2020 Acute Rat Cortical MEA (206 plates, 69 dates): Raw DOSE vs Paired (DOSE-BL) ===", flush=True)
    df = load_kosnik_acute_mea(data_root, min_active_electrodes=10)
    bl_cols = sorted([c for c in df.columns if c.endswith("_BASELINE") and c.startswith("MEA_")])
    base_names = [c[: -len("_BASELINE")] for c in bl_cols if f"{c[: -len('_BASELINE')]}_DOSE" in df.columns]
    dose_cols = [f"{b}_DOSE" for b in base_names]
    delta_cols = [f"{b}_DELTA" for b in base_names]
    dose_dict = {f"{b}_DOSE": pd.to_numeric(df[f"{b}_DOSE"], errors="coerce") for b in base_names}
    delta_dict = {
        f"{b}_DELTA": dose_dict[f"{b}_DOSE"] - pd.to_numeric(df[f"{b}_BASELINE"], errors="coerce")
        for b in base_names
    }
    df = pd.concat(
        [df.drop(columns=dose_cols), pd.DataFrame(dose_dict, index=df.index), pd.DataFrame(delta_dict, index=df.index)],
        axis=1,
    )

    heavy_perms = _heavy_perm_counts(n_perm)
    med_perms = _med_perm_counts(n_perm)
    jobs: List[dict] = []

    # Task A: Acute convulsant BIC vs DMSO (1,001 wells, 205 plates, 69 dates)
    df_bic = df[df["sample_id"].isin(["DMSO", "BIC"])].copy().reset_index(drop=True)
    for feat_tag, fcols in [("raw_dose", dose_cols), ("paired_dose_minus_bl", delta_cols)]:
        for rung_name, mode, gcol, pcol in [
            ("Rung2_Well_Random", "random_leaky", None, "well_uid"),
            ("Rung3a_Plate_HeldOut", "group_kfold", "plate_uid", "plate_uid"),
            ("Rung3b_CultureDate_HeldOut", "group_kfold", "date", "date"),
        ]:
            jobs.append(dict(
                df=df_bic, feature_cols=fcols, label_col="sample_id",
                splitter=GroupedMEACV(mode, n_splits=5, random_state=42),
                group_col=gcol, perm_unit_col=pcol, n_permutations=n_perm,
                perm_counts_by_clf=heavy_perms,
                dataset_name="EPA_Kosnik_2020_Acute", task_name=f"BIC_vs_DMSO_{feat_tag}",
                rung_name=rung_name,
            ))

    # Task B: 73 Kosnik Truth Reference Chemicals (41 Neuroactive vs 32 Negative, highest tested conc)
    df_tr = df[df["truth_type"].isin(["Neuroactive", "Negative"])].copy()
    max_c = df_tr.groupby("casrn")["conc"].transform("max")
    df_tr = df_tr[df_tr["conc"] == max_c].copy().reset_index(drop=True)
    for feat_tag, fcols in [("raw_dose", dose_cols), ("paired_dose_minus_bl", delta_cols)]:
        for rung_name, mode, gcol in [
            ("Rung2_Well_Random", "random_leaky", None),
            ("Rung3a_Plate_HeldOut", "group_kfold", "plate_uid"),
            ("Rung3b_CultureDate_HeldOut", "group_kfold", "date"),
            ("Rung3c_Chemical_HeldOut", "group_kfold", "casrn"),
        ]:
            jobs.append(dict(
                df=df_tr, feature_cols=fcols, label_col="truth_type",
                splitter=GroupedMEACV(mode, n_splits=5, random_state=42),
                group_col=gcol, perm_unit_col="casrn", n_permutations=n_perm,
                perm_counts_by_clf=med_perms,
                dataset_name="EPA_Kosnik_2020_Acute", task_name=f"Truth73_Neuroactive_vs_Negative_{feat_tag}",
                rung_name=rung_name,
            ))

    out_k = pd.concat(_run_jobs(_eval_cv_job, jobs, max_workers=workers), ignore_index=True)
    for tname, grp in out_k[out_k["classifier"] == "RandomForest"].groupby("task"):
        summary = ", ".join(f"{r['rung']}={r['oof_auroc']:.3f}" for _, r in grp.iterrows())
        print(f"  [Kosnik Acute {tname}] RF AUROC: {summary}", flush=True)
    return out_k


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part 2 MEA split-leakage ladder audit.")
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/part2"))
    parser.add_argument("--n-perm", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached window CSVs if present.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = [
        run_kapucu_ladder(args.data_root, args.out_dir, n_perm=args.n_perm, use_cache=args.use_cache, workers=args.workers),
        run_lonardoni_ladder(args.data_root, args.out_dir, n_perm=args.n_perm, use_cache=args.use_cache, workers=args.workers),
        run_pavlinek_e2_ladder(args.data_root, args.out_dir, n_perm=args.n_perm, workers=args.workers),
        run_epa_nfa_ladder(args.data_root, args.out_dir, n_perm=args.n_perm, workers=args.workers),
        run_trujillo_sanity(args.data_root, args.out_dir, n_perm=args.n_perm, workers=args.workers),
        run_kosnik_acute_ladder(args.data_root, args.out_dir, n_perm=args.n_perm, workers=args.workers),
    ]
    full = pd.concat([f for f in frames if len(f) > 0], ignore_index=True)
    full.to_csv(args.out_dir / "leakage_ladder_all_results.csv", index=False)
    print(f"\nPart 2 complete. Saved {len(full)} rows to {args.out_dir / 'leakage_ladder_all_results.csv'}", flush=True)


if __name__ == "__main__":
    main()
