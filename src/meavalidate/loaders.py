"""Read-only, safe data loaders for all public neural MEA datasets.

Follows repository safety rules:
- Never modifies raw data directories.
- Never uses pickle / allow_pickle=True.
- Applies documented canonicalization, QC, sampling-rate, and exclusion rules.
"""
from __future__ import annotations

import io
import math
import os
import pathlib
import warnings
import zipfile
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.io

DEFAULT_DATA_ROOT = pathlib.Path(
    os.environ.get("MEA_VALIDATE_DATA_ROOT", str(pathlib.Path.home() / "pharma_data"))
)

# Canonical Kapucu 2022 treatment name mapping (Rat uses DAP5, Human uses D-AP5)
KAPUCU_TREATMENT_MAP = {
    "DAP5": "D-AP5",
    "D-AP5": "D-AP5",
    "CNQX": "CNQX",
    "Control": "Control",
    "GABA": "GABA",
    "Gabazine": "Gabazine",
    "KainicAcid": "KainicAcid",
    "TTX": "TTX",
    "NoTreatment": "NoTreatment",
    "ExcludedWell": "ExcludedWell",
}

# Canonical EPA chemical name aliases reconciling spelling/IUPAC differences between
# rval_zval_table.csv / dat2_apid.date.csv and AUC_analysis_tcplfit2_res_30Apr2025.xlsx
EPA_CHEM_ALIASES = {
    "tributyltin methylacrylate": "tributyltin methacrylate",
    "4-(4-chlorophenyl)-4-hydroxy-n,n-dimethyl-alpha,alpha-diphenylpiperidine-1-butyramide monohydrochloride": "loperamide",
}


def canonicalize_epa_chemical(name: str) -> str:
    """Normalize an EPA chemical name (lowercase, stripped, with known spelling aliases)."""
    key = str(name).strip().lower()
    return EPA_CHEM_ALIASES.get(key, key)


def load_pavlinek_development_nap(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load Pavlinek et al. 2026 6-donor-line development timecourse with NAP metrics.

    Returns DataFrame with clean hierarchy columns:
      donor_line, batch, batch_uid, plate_number, well_id, well_uid, age_DPD
    and numeric electrophysiological metrics.
    """
    path = data_root / "pavlinek_2026" / "Well_averages_developmenttimecourse_withNAP.csv"
    df = pd.read_csv(path, na_values=["NA", "NaN", ""])
    df["donor_line"] = df["cell_line"].astype(str).str.strip()
    df["batch"] = df["batch"].astype(str).str.strip()
    df["plate_number"] = df["plate_number"].astype(str).str.strip()
    df["well_id"] = df["well_id"].astype(str).str.strip()
    df["age_DPD"] = pd.to_numeric(df["age_DPD"], errors="coerce")
    df["batch_uid"] = df["donor_line"] + "_b" + df["batch"]
    df["well_uid"] = "p" + df["plate_number"] + "_" + df["well_id"]
    return df


def load_pavlinek_e2(
    data_root: pathlib.Path = DEFAULT_DATA_ROOT,
    measurement: Optional[str] = None,
) -> pd.DataFrame:
    """Load Pavlinek et al. 2026 17beta-estradiol (E2 vs Vehicle) dataset.

    Important data-hygiene detail discovered in audit:
      Well_Averages_E2.csv contains BOTH pre-treatment 'baseline' rows (408/744 = 54.8%)
      and post-dosing 'treated' rows (336/744 = 45.2%). Only 3 donor lines (H9, KOLF, SCT)
      have 'treated' recordings; H1 (batch 1, 12 rows) and SCT (batch 2, 12 rows) have
      baseline rows only, and KOLF_b1 day 8 contains 12 pairs of duplicated (well_uid,
      treatment_day, measurement) baseline rows from two unnumbered plates.

    Args:
      data_root: Path to pharma_data root directory.
      measurement: Optional filter ('treated', 'baseline', or None for all rows).
    """
    path = data_root / "pavlinek_2026" / "Well_Averages_E2.csv"
    df = pd.read_csv(path, na_values=["NA", "NaN", ""])
    df["donor_line"] = df["cell_line"].astype(str).str.strip()
    df["batch"] = df["batch"].astype(str).str.strip()
    df["well_id"] = df["well_id"].astype(str).str.strip()
    df["measurement"] = df["measurement"].astype(str).str.strip().str.lower()
    df["treatment_clean"] = df["treatment"].astype(str).str.strip().map(
        lambda s: "E2" if s.startswith("E2") else ("Vehicle" if s.startswith("Vehicle") else s)
    )
    df["is_e2"] = (df["treatment_clean"] == "E2").astype(int)
    df["batch_uid"] = df["donor_line"] + "_b" + df["batch"]
    df["well_uid"] = df["donor_line"] + "_b" + df["batch"] + "_" + df["well_id"]
    df["treatment_day"] = pd.to_numeric(df["treatment_day"], errors="coerce")
    df["age_DPD"] = pd.to_numeric(df["age_DPD"], errors="coerce")
    df["is_duplicate_well_day_meas"] = df.duplicated(
        subset=["well_uid", "treatment_day", "measurement"], keep=False
    )
    if measurement is not None:
        m_clean = str(measurement).strip().lower()
        if m_clean not in ("treated", "baseline"):
            raise ValueError(f"measurement must be 'treated', 'baseline', or None; got {measurement!r}")
        df = df[df["measurement"] == m_clean].copy()
    return df


def load_epa_nfa_div12(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load EPA ToxCast MEA NFA DIV-12 long-format table (dat2_apid.date.csv)."""
    path = data_root / "epa_nfa" / "dat2_apid.date.csv"
    df = pd.read_csv(path, na_values=["NA", "NaN", ""])
    df["date"] = df["date"].astype(str).str.strip()
    df["plate_id"] = df["apid.date"].astype(str).str.strip()
    df["wllt"] = df["wllt"].astype(str).str.strip()
    df["acnm"] = df["acnm"].astype(str).str.strip()
    df["rval"] = pd.to_numeric(df["rval"], errors="coerce")
    df["conc"] = pd.to_numeric(df["conc"], errors="coerce")
    return df


def load_epa_nfa_rval_zval(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load EPA ToxCast MEA NFA DIV-12 table with per-plate vehicle median/MAD & z-values."""
    path = data_root / "epa_nfa" / "rval_zval_table.csv"
    df = pd.read_csv(path, na_values=["NA", "NaN", ""])
    df["date"] = df["date"].astype(str).str.strip()
    df["plate_id"] = df["apid.date"].astype(str).str.strip()
    df["wllt"] = df["wllt"].astype(str).str.strip()
    df["acnm"] = df["acnm"].astype(str).str.strip()
    for col in ["rval", "conc", "z.val", "z.val.2", "median.veh.controls", "mad.veh.controls"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_epa_nfa_well_tables(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load all 5 EPA NFA per-DIV well-level parameter CSVs, keeping wllq == 1 only."""
    in_dir = data_root / "epa_nfa" / "input_data"
    studies = [
        "Brown2014_parameters_by_DIV.csv",
        "Frank2017_parameters_by_DIV.csv",
        "NTP91_parameters_by_DIV.csv",
        "OPP2015_parameters_by_DIV.csv",
        "ToxCast2016_parameters_by_DIV.csv",
    ]
    frames = []
    for fname in studies:
        df = pd.read_csv(in_dir / fname, na_values=["NA", "NaN", ""])
        df["study"] = fname.replace("_parameters_by_DIV.csv", "")
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full["wllq"] = pd.to_numeric(full["wllq"], errors="coerce")
    full = full[full["wllq"] == 1].copy()
    full["date"] = full["date"].astype(str).str.strip()
    full["plate_sn"] = full["Plate.SN"].astype(str).str.strip()
    full["plate_id"] = full["plate_sn"] + "_" + full["date"]
    full["dose"] = pd.to_numeric(full["dose"], errors="coerce")
    full["DIV"] = pd.to_numeric(full["DIV"], errors="coerce")
    return full


def load_epa_zprime_tables(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load official EPA plate Z'-factor tables across DIV5, DIV7, DIV9, DIV12, and AUC."""
    zdir = data_root / "epa_nfa" / "zprime"
    frames = []
    for tag in ["div5", "div7", "div9", "div12", "auc"]:
        path = zdir / f"{tag}_zprime.xlsx"
        df = pd.read_excel(path, engine="openpyxl")
        df["readout"] = tag.upper()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_epa_dnt_reference_list(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load EPA DNT reference chemical list and 243-chemical class annotations."""
    return pd.read_excel(
        data_root / "epa_nfa" / "Chem_243_mfr_chem_class_Jul_21_TJS.xlsx",
        engine="openpyxl",
    )


def load_epa_auc_tcplfit2(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Load EPA tcplfit2 AUC potency/hitcall summary table."""
    return pd.read_excel(
        data_root / "epa_nfa" / "AUC_analysis_tcplfit2_res_30Apr2025.xlsx",
        engine="openpyxl",
    )


def load_kosnik_2020_tables(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> Dict[str, pd.DataFrame]:
    """Load Kosnik et al. 2020 acute MEA supplementary tables (S1 reference list & S3 AC50s)."""
    path = data_root / "kosnik_2020_acute_mea" / "NIHMS1594951-supplement-Supplementary_file1.xlsx"
    s1 = pd.read_excel(path, sheet_name="Table S1", engine="openpyxl")
    s3 = pd.read_excel(path, sheet_name="Table S3", engine="openpyxl")
    return {"Table S1": s1, "Table S3": s3}


def load_kosnik_acute_mea(
    data_root: pathlib.Path = DEFAULT_DATA_ROOT,
    min_active_electrodes: int = 10,
) -> pd.DataFrame:
    """Load US EPA Kosnik et al. 2020 acute rat cortical MEA well-level dataset (DOI: 10.23719/1504294).

    Contains 9,327 wells (9,053 passing baseline QC >= 10 active electrodes) with paired
    ``_BASELINE`` and ``_DOSE`` measurements across 43 Axion MEA endpoints, 384 ToxCast
    chemicals, 598 QC-passing DMSO vehicle controls, and 403 QC-passing Bicuculline (BIC)
    positive convulsant controls.

    Critical hierarchy fix: 29 physical Axion MEA plates (``PlateID``) were washed and reused
    on 2–3 distinct recording ``Date``s, so this loader constructs ``plate_uid = Date + '__' + PlateID``
    (206 unique assay plate runs strictly nested within 69 recording dates; 0 duplicate wells).
    """
    base = data_root / "kosnik_2020_epa_acute" / "MEA_Data"
    df = pd.read_csv(base / "MEA_Data_Input.csv", low_memory=False)
    # Normalize awkward embedded spaces around parentheses/underscores in raw EPA headers
    df.columns = [
        c.strip().replace("_ (", "_(").replace("_ ", "_").replace(" ", "_")
        for c in df.columns
    ]
    df["date"] = df["Date"].astype(str).str.strip()
    df["plate_hw_id"] = df["PlateID"].astype(str).str.strip()
    df["plate_uid"] = df["date"] + "__" + df["plate_hw_id"]
    df["well_id"] = df["WellID"].astype(str).str.strip()
    df["well_uid"] = df["plate_uid"] + "__" + df["well_id"]
    df["sample_id"] = df["SampleID"].astype(str).str.strip()
    df["conc"] = pd.to_numeric(df["Conc"], errors="coerce")

    chem_path = base / "MEA_Chemicals.csv"
    if chem_path.exists():
        chem = pd.read_csv(chem_path, low_memory=False)
        chem["spid"] = chem["spid"].astype(str).str.strip()
        chem["casn"] = chem["casn"].astype(str).str.strip()
        df = df.merge(
            chem.rename(columns={"spid": "sample_id", "casn": "casrn", "chnm": "chemical_name"}),
            on="sample_id",
            how="left",
        )
    truth_path = base / "MEA_Truth_Chemicals.csv"
    if truth_path.exists() and "casrn" in df.columns:
        truth = pd.read_csv(truth_path, low_memory=False)
        truth["CASRN"] = truth["CASRN"].astype(str).str.strip()
        truth["Type"] = truth["Type"].astype(str).str.strip()
        df = df.merge(
            truth[["CASRN", "Type"]].rename(columns={"CASRN": "casrn", "Type": "truth_type"}),
            on="casrn",
            how="left",
        )

    if min_active_electrodes > 0:
        n_act = pd.to_numeric(df["MEA_NUMBER_OF_ACTIVE_ELECTRODES_BASELINE"], errors="coerce")
        df = df[n_act >= min_active_electrodes].copy()
    return df.reset_index(drop=True)


def _load_kapucu_recording_meartools(rec_dir: pathlib.Path) -> pd.DataFrame:
    """Merge the 8 meaRtools well-level feature CSVs + expLog for one Kapucu recording."""
    exp_logs = list(rec_dir.rglob("*_expLog.csv"))
    if len(exp_logs) != 1:
        raise FileNotFoundError(f"Expected 1 expLog.csv in {rec_dir}, found {len(exp_logs)}")
    exp = pd.read_csv(exp_logs[0], na_values=["NA", "NaN", ""])
    exp["well"] = exp["Well"].astype(str).str.strip()
    exp["treatment"] = exp["Treatment"].astype(str).str.strip().map(
        lambda s: KAPUCU_TREATMENT_MAP.get(s, s)
    )
    exp["dose"] = exp["Dose"].fillna("").astype(str).str.strip()
    exp = exp[exp["treatment"] != "ExcludedWell"].copy()

    mea_dir = next(rec_dir.glob("*_meaRtools_output"))
    metric_suffixes = {
        "bursts_per_min": "bursts_per_min",
        "mean_dur": "mean_dur",
        "mean_freq_in_burst": "mean_freq_in_burst",
        "mean_spikes_in_burst": "mean_spikes_in_burst",
        "meanfiringrate_by_active_electordes": "mfr_active",
        "nae": "nae",
        "per_spikes_in_burst": "per_spikes_in_burst",
        "STTC": "sttc",
    }
    out = exp[["Project", "Plate.SN", "DIV", "well", "treatment", "dose"]].copy()
    for csv_path in sorted(mea_dir.glob("*.csv")):
        stem = csv_path.stem
        matched = None
        for suffix, col_name in metric_suffixes.items():
            if stem.endswith(suffix):
                matched = col_name
                break
        if matched is None:
            continue
        mdf = pd.read_csv(csv_path, na_values=["NA", "NaN", ""])
        val_col = [c for c in mdf.columns if c.startswith("div")][0]
        mdf = mdf[["well", val_col]].rename(columns={val_col: matched})
        mdf["well"] = mdf["well"].astype(str).str.strip()
        mdf[matched] = pd.to_numeric(mdf[matched], errors="coerce")
        out = out.merge(mdf, on="well", how="left")
    return out


def load_kapucu_meartools(data_root: pathlib.Path = DEFAULT_DATA_ROOT) -> Dict[str, pd.DataFrame]:
    """Load Kapucu 2022 meaRtools well-level tables for Human and Rat (Baseline, Pharma, TTX)."""
    kap = data_root / "kapucu_2022"
    mapping = {
        "hPSC_Baseline": kap / "hPSC_MEA3_Pharmacology" / "hPSC_MEA3Baseline_DIV29",
        "hPSC_Pharma": kap / "hPSC_MEA3_Pharmacology" / "hPSC_MEA3Pharma_DIV29",
        "hPSC_TTX": kap / "hPSC_MEA3_Pharmacology" / "hPSC_MEA3TTX_DIV29",
        "Rat_Baseline": kap / "Rat_MEA2_Pharmacology" / "Rat_MEA2Baseline_DIV22",
        "Rat_Pharma": kap / "Rat_MEA2_Pharmacology" / "Rat_MEA2Pharma_DIV22",
        "Rat_TTX": kap / "Rat_MEA2_Pharmacology" / "Rat_MEA2TTX_DIV22",
    }
    return {k: _load_kapucu_recording_meartools(v) for k, v in mapping.items()}


def load_kapucu_noisy_electrodes(rec_dir: pathlib.Path) -> set[str]:
    """Load noisy electrode list (`Well_Elec` strings) for one Kapucu recording."""
    paths = list(rec_dir.rglob("noisy_electrodes_*.csv"))
    noisy: set[str] = set()
    for p in paths:
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
        # Skip header line like 'DIV29'
        for ln in lines[1:]:
            noisy.add(ln.split(",")[0].strip())
    return noisy


def load_kapucu_spikes_by_well(
    data_root: pathlib.Path,
    species: str,
    condition: str = "Pharma",
) -> Tuple[Dict[str, Dict[str, np.ndarray]], pd.DataFrame, float]:
    """Load clean (noisy-electrode-filtered) Kapucu spike times grouped by well -> channel.

    Note: Kapucu recordings are nominal 30-minute (1800 s) acquisitions whose last spike
    can occur milliseconds before 1800.0 s (e.g., 1799.75–1799.998 s). When `t_max` lies
    within 2.0 s below a clean 30 s boundary, duration is snapped up to that boundary so
    the final 30 s window is not silently dropped.
    """
    kap = data_root / "kapucu_2022"
    if species == "hPSC":
        rec_dir = kap / "hPSC_MEA3_Pharmacology" / f"hPSC_MEA3{condition}_DIV29"
    elif species == "Rat":
        rec_dir = kap / "Rat_MEA2_Pharmacology" / f"Rat_MEA2{condition}_DIV22"
    else:
        raise ValueError(f"Unknown species: {species}")

    exp_log = _load_kapucu_recording_meartools(rec_dir)
    active_wells = set(exp_log["well"].tolist())
    noisy = load_kapucu_noisy_electrodes(rec_dir)

    spike_csv = next(rec_dir.rglob("*_spikes.csv"))
    sdf = pd.read_csv(spike_csv, usecols=["Channel", "Time"])
    sdf["Channel"] = sdf["Channel"].astype(str).str.strip()
    sdf = sdf[~sdf["Channel"].isin(noisy)]
    sdf["well"] = sdf["Channel"].str.split("_").str[0]
    sdf = sdf[sdf["well"].isin(active_wells)]
    t_max = float(sdf["Time"].max()) if len(sdf) else 0.0
    if t_max > 0.0:
        ceil_30 = math.ceil(t_max / 30.0) * 30.0
        if 0.0 < ceil_30 - t_max <= 2.0:
            t_max = ceil_30

    spikes_by_well: Dict[str, Dict[str, np.ndarray]] = {w: {} for w in sorted(active_wells)}
    for (w, ch), grp in sdf.groupby(["well", "Channel"], sort=False):
        times = np.sort(grp["Time"].to_numpy(dtype=np.float64))
        spikes_by_well[w][ch] = times
    return spikes_by_well, exp_log, t_max


def _extract_lonardoni_fs_hz(mat: dict, max_len: int, default_fs_hz: float) -> float:
    """Resolve exact per-file sampling rate from Lonardoni 2018 .mat metadata.

    Lonardoni et al. 2018 recordings use different BioCAM APS frame rates across cultures:
      - BIC/d2, BIC/d3, APV/d2: SamplingFrequency = 7022.0 Hz
      - APV/d1:                 SamplingFrequency = 7021.0 Hz (10,531,500 samples = 1500.0 s)
      - BIC/d4:                 SamplingFrequency = 7702.0 Hz (4,621,201 samples = 600.0 s)
      - BIC/d1:                 omits the SamplingFrequency key, but has identical length
                                (4,621,201 samples = 600.0 s at 7702.0 Hz).
    """
    if "SamplingFrequency" in mat:
        sf_arr = np.asarray(mat["SamplingFrequency"], dtype=np.float64).ravel()
        if sf_arr.size > 0 and np.isfinite(sf_arr[0]) and sf_arr[0] > 0:
            return float(sf_arr[0])
    if max_len == 4621201:
        return 7702.0
    return float(default_fs_hz)


def load_lonardoni_recordings(
    data_root: pathlib.Path = DEFAULT_DATA_ROOT,
    drug: str = "BIC",
    fs_hz: float = 7022.0,
) -> List[Tuple[str, str, Dict[str, np.ndarray], float]]:
    """Load Lonardoni et al. 2018 4,096-ch CMOS spike matrices from zip.

    Reads exact per-file `SamplingFrequency` from each .mat archive when available
    (7702 Hz for BIC/d1 & d4, 7022 Hz for BIC/d2 & d3 & APV/d2, 7021 Hz for APV/d1).
    Returns list of (culture_id, condition, {channel: spike_times_sec}, duration_sec).
    """
    zpath = data_root / "lonardoni_2018" / f"{drug}_recordings.zip"
    records: List[Tuple[str, str, Dict[str, np.ndarray], float]] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".mat"):
                continue
            stem = pathlib.Path(name).stem  # e.g., d1_basal or d1_BIC
            culture_id, cond = stem.split("_", 1)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*spmatrix.*")
                mat = scipy.io.loadmat(io.BytesIO(zf.read(name)))
            max_len = 0
            raw_nz: Dict[str, np.ndarray] = {}
            for k, v in mat.items():
                if not k.startswith("Ch"):
                    continue
                max_len = max(max_len, int(v.shape[0]))
                nz = v.nonzero()[0]
                if len(nz) > 0:
                    raw_nz[k] = np.sort(nz.astype(np.float64))
            file_fs = _extract_lonardoni_fs_hz(mat, max_len, default_fs_hz=fs_hz)
            ch_spikes = {k: arr / file_fs for k, arr in raw_nz.items()}
            dur_sec = max_len / file_fs if max_len > 0 else 0.0
            records.append((culture_id, cond, ch_spikes, dur_sec))
    return records


def load_trujillo_spikes(
    data_root: pathlib.Path = DEFAULT_DATA_ROOT,
    drop_empty_wells: bool = True,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], float]:
    """Load Trujillo et al. 2019 Control vs Drugs spike times per well from HDF5 .mat files.

    When `drop_empty_wells=True` (default), removes physical wells that have 0 spikes
    across all 64 channels in BOTH Control and Drugs recordings (wells w00..w03 in
    LFP_Sp_161217*.mat are unseeded/silent, which otherwise inject 33% identical all-zero
    rows with opposite labels).

    Returns:
      ({ 'Control_w04': {ch: times}, ..., 'Drugs_w11': ... }, duration_sec)
    """
    tdir = data_root / "trujillo_2019"
    files = [("Control", tdir / "LFP_Sp_161217.mat"), ("Drugs", tdir / "LFP_Sp_161217_Drugs.mat")]
    out: Dict[str, Dict[str, np.ndarray]] = {}
    dur_max = 0.0
    n_wells_seen = 0
    for label, path in files:
        with h5py.File(path, "r") as f:
            t_s = f["t_s"][:].ravel()
            dur = float(t_s[-1] - t_s[0]) if len(t_s) > 1 else 0.0
            t0 = float(t_s[0]) if len(t_s) else 0.0
            dur_max = max(dur_max, dur)
            spikes_ds = f["spikes"]  # shape (64, 12) object references
            n_ch, n_wells = spikes_ds.shape
            n_wells_seen = max(n_wells_seen, n_wells)
            for w in range(n_wells):
                wkey = f"{label}_w{w:02d}"
                ch_dict: Dict[str, np.ndarray] = {}
                for ch in range(n_ch):
                    ref = spikes_ds[ch, w]
                    arr = np.asarray(f[ref], dtype=np.float64).ravel()
                    # In MATLAB HDF5, empty cell is often shape (2,) uint64 zeros [0, 0]
                    if arr.size == 2 and np.all(arr == 0):
                        continue
                    if arr.size > 0:
                        if arr.max() > dur * 2.0 and len(t_s) > 1:
                            idx = np.clip(arr.astype(np.int64) - 1, 0, len(t_s) - 1)
                            times = np.sort(t_s[idx] - t0)
                        else:
                            times = np.sort(arr - t0)
                        ch_dict[f"ch{ch:02d}"] = times
                out[wkey] = ch_dict

    if drop_empty_wells:
        for w in range(n_wells_seen):
            ctrl_k = f"Control_w{w:02d}"
            drug_k = f"Drugs_w{w:02d}"
            n_sp_ctrl = sum(len(v) for v in out.get(ctrl_k, {}).values())
            n_sp_drug = sum(len(v) for v in out.get(drug_k, {}).values())
            if n_sp_ctrl == 0 and n_sp_drug == 0:
                out.pop(ctrl_k, None)
                out.pop(drug_k, None)

    return out, dur_max


def load_trujillo_lfp(
    data_root: pathlib.Path = DEFAULT_DATA_ROOT,
    drop_empty_wells: bool = True,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Load Trujillo et al. 2019 Control vs Drugs downsampled LFP arrays per well.

    Reads exact ``fs_ds`` (1000.0 Hz) from each HDF5 ``.mat`` file. When ``drop_empty_wells=True``
    (default), skips unseeded/empty wells whose HDF5 cell entry is a 1D MATLAB null sentinel
    (wells ``w00..w03``), retaining the exact same 8 active physical wells (``w04..w11``, shape
    ``(64, n_samples)``) as ``load_trujillo_spikes``.

    Returns:
      ({ 'Control_w04': float64[64, T], ..., 'Drugs_w11': float64[64, T] }, fs_ds_hz)
    """
    tdir = data_root / "trujillo_2019"
    files = [("Control", tdir / "LFP_Sp_161217.mat"), ("Drugs", tdir / "LFP_Sp_161217_Drugs.mat")]
    out: Dict[str, np.ndarray] = {}
    fs_out: Optional[float] = None
    for label, path in files:
        with h5py.File(path, "r") as f:
            fs_file = float(np.asarray(f["fs_ds"]).ravel()[0])
            if fs_out is None:
                fs_out = fs_file
            elif abs(fs_out - fs_file) > 1e-6:
                raise ValueError(f"Mismatched fs_ds across Trujillo files: {fs_out} vs {fs_file}")
            lfp_ds = f["LFP"]  # shape (1, 12)
            n_wells = lfp_ds.shape[1]
            for w in range(n_wells):
                ref = lfp_ds[0, w]
                arr = np.asarray(f[ref])
                if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 100:
                    if drop_empty_wells:
                        continue
                out[f"{label}_w{w:02d}"] = arr.astype(np.float64, copy=False)
    return out, float(fs_out or 1000.0)
