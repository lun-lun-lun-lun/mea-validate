"""Unit and regression tests for data loaders (synthetic fixtures, zero external data needed)."""
from __future__ import annotations

import io
import pathlib
import zipfile

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

from meavalidate.loaders import (
    canonicalize_epa_chemical,
    load_kapucu_noisy_electrodes,
    load_kosnik_acute_mea,
    load_lonardoni_recordings,
    load_pavlinek_e2,
    load_trujillo_lfp,
    load_trujillo_spikes,
)


def test_canonicalize_epa_chemical_aliases():
    assert canonicalize_epa_chemical(" Tributyltin methylacrylate ") == "tributyltin methacrylate"
    assert (
        canonicalize_epa_chemical(
            "4-(4-Chlorophenyl)-4-hydroxy-N,N-dimethyl-alpha,alpha-diphenylpiperidine-1-butyramide monohydrochloride"
        )
        == "loperamide"
    )
    assert canonicalize_epa_chemical("Haloperidol") == "haloperidol"


def test_load_pavlinek_e2_measurement_filter_and_duplicate_flag(tmp_path: pathlib.Path):
    pdir = tmp_path / "pavlinek_2026"
    pdir.mkdir()
    df = pd.DataFrame([
        {"cell_line": "H1", "batch": 1, "well_id": "A1", "treatment": "E2 [10 nM]", "treatment_day": 8, "age_DPD": 37, "measurement": "baseline"},
        {"cell_line": "KOLF", "batch": 1, "well_id": "A1", "treatment": "E2 [10 nM]", "treatment_day": 1, "age_DPD": 30, "measurement": "baseline"},
        {"cell_line": "KOLF", "batch": 1, "well_id": "A1", "treatment": "E2 [10 nM]", "treatment_day": 1, "age_DPD": 30, "measurement": "treated"},
        {"cell_line": "KOLF", "batch": 1, "well_id": "A1", "treatment": "Vehicle [0 ]", "treatment_day": 8, "age_DPD": 37, "measurement": "baseline"},
        {"cell_line": "KOLF", "batch": 1, "well_id": "A1", "treatment": "Vehicle [0 ]", "treatment_day": 8, "age_DPD": 37, "measurement": "baseline"},
    ])
    df.to_csv(pdir / "Well_Averages_E2.csv", index=False)

    all_df = load_pavlinek_e2(tmp_path, measurement=None)
    assert len(all_df) == 5
    assert int(all_df["is_duplicate_well_day_meas"].sum()) == 2

    tr_df = load_pavlinek_e2(tmp_path, measurement="treated")
    assert len(tr_df) == 1
    assert tr_df["donor_line"].tolist() == ["KOLF"]
    assert tr_df["is_e2"].tolist() == [1]

    with pytest.raises(ValueError, match="measurement must be"):
        load_pavlinek_e2(tmp_path, measurement="bogus")


def test_load_lonardoni_reads_embedded_sampling_frequency(tmp_path: pathlib.Path):
    ldir = tmp_path / "lonardoni_2018"
    ldir.mkdir()
    zpath = ldir / "BIC_recordings.zip"

    def _mat_bytes(n_samples: int, spike_idx: int, fs: float | None) -> bytes:
        col = sp.csc_matrix(([1.0], ([spike_idx], [0])), shape=(n_samples, 1))
        d = {"Ch01": col}
        if fs is not None:
            d["SamplingFrequency"] = np.array([[fs]])
        buf = io.BytesIO()
        scipy.io.savemat(buf, d)
        return buf.getvalue()

    with zipfile.ZipFile(zpath, "w") as zf:
        # d4-like: explicit 7702 Hz, 600 s
        zf.writestr("d4_BIC.mat", _mat_bytes(4621201, 7702, 7702.0))
        # d1-like: missing SamplingFrequency but exact 4621201 length -> inferred 7702 Hz
        zf.writestr("d1_basal.mat", _mat_bytes(4621201, 7702, None))
        # d2-like: explicit 7021 Hz
        zf.writestr("d2_BIC.mat", _mat_bytes(70210, 7021, 7021.0))

    recs = load_lonardoni_recordings(tmp_path, drug="BIC")
    by_id = {(cid, cond): (ch, dur) for cid, cond, ch, dur in recs}
    assert np.isclose(by_id[("d4", "BIC")][1], 600.0, atol=1e-3)
    assert np.isclose(by_id[("d4", "BIC")][0]["Ch01"][0], 1.0, atol=1e-6)
    assert np.isclose(by_id[("d1", "basal")][1], 600.0, atol=1e-3)
    assert np.isclose(by_id[("d1", "basal")][0]["Ch01"][0], 1.0, atol=1e-6)
    assert np.isclose(by_id[("d2", "BIC")][1], 10.0, atol=1e-3)
    assert np.isclose(by_id[("d2", "BIC")][0]["Ch01"][0], 1.0, atol=1e-6)


def test_load_trujillo_drops_empty_wells(tmp_path: pathlib.Path):
    tdir = tmp_path / "trujillo_2019"
    tdir.mkdir()

    for fname in ("LFP_Sp_161217.mat", "LFP_Sp_161217_Drugs.mat"):
        with h5py.File(tdir / fname, "w") as f:
            f.create_dataset("t_s", data=np.linspace(0.0, 60.0, 6001))
            dt = h5py.special_dtype(ref=h5py.Reference)
            sp_ds = f.create_dataset("spikes", shape=(2, 3), dtype=dt)
            grp = f.create_group("#refs#")
            for ch in range(2):
                for w in range(3):
                    if w == 0:
                        # Empty MATLAB HDF5 cell representation: uint64 [0, 0]
                        ds = grp.create_dataset(f"c{ch}_w{w}", data=np.array([0, 0], dtype=np.uint64))
                    else:
                        ds = grp.create_dataset(f"c{ch}_w{w}", data=np.array([100, 500, 1200], dtype=np.float64))
                    sp_ds[ch, w] = ds.ref

    clean, dur = load_trujillo_spikes(tmp_path, drop_empty_wells=True)
    assert np.isclose(dur, 60.0)
    assert "Control_w00" not in clean
    assert "Drugs_w00" not in clean
    assert set(clean.keys()) == {"Control_w01", "Control_w02", "Drugs_w01", "Drugs_w02"}

    raw_all, _ = load_trujillo_spikes(tmp_path, drop_empty_wells=False)
    assert len(raw_all) == 6


def test_load_kapucu_noisy_electrodes(tmp_path: pathlib.Path):
    (tmp_path / "noisy_electrodes_test.csv").write_text("DIV29\nF2_31,noise\nA4_21\n", encoding="utf-8")
    noisy = load_kapucu_noisy_electrodes(tmp_path)
    assert noisy == {"F2_31", "A4_21"}


def test_load_kosnik_acute_mea_disambiguates_reused_plates(tmp_path: pathlib.Path):
    kdir = tmp_path / "kosnik_2020_epa_acute" / "MEA_Data"
    kdir.mkdir(parents=True)
    pd.DataFrame([
        {
            "SampleID": "DMSO", "PlateID": "MW 1001", "WellID": "A01", "Conc": np.nan, "Row": "A", "Run": 1,
            "Date": "2015-06-01", "MEA_NUMBER_OF_ACTIVE_ELECTRODES_BASELINE": 12,
            "MEA_BURST_DURATION_AVG_ (SEC)_BASELINE": 0.12, "MEA_BURST_DURATION_AVG_ (SEC)_DOSE": 0.13,
        },
        {
            # Same physical PlateID & WellID reused on a different recording Date!
            "SampleID": "TX001", "PlateID": "MW 1001", "WellID": "A01", "Conc": 10.0, "Row": "A", "Run": 2,
            "Date": "2015-07-01", "MEA_NUMBER_OF_ACTIVE_ELECTRODES_BASELINE": 14,
            "MEA_BURST_DURATION_AVG_ (SEC)_BASELINE": 0.15, "MEA_BURST_DURATION_AVG_ (SEC)_DOSE": 0.25,
        },
        {
            # Low active electrode well -> filtered out by QC >= 10
            "SampleID": "DMSO", "PlateID": "MW 1001", "WellID": "A02", "Conc": np.nan, "Row": "A", "Run": 1,
            "Date": "2015-06-01", "MEA_NUMBER_OF_ACTIVE_ELECTRODES_BASELINE": 4,
            "MEA_BURST_DURATION_AVG_ (SEC)_BASELINE": 0.10, "MEA_BURST_DURATION_AVG_ (SEC)_DOSE": 0.10,
        },
    ]).to_csv(kdir / "MEA_Data_Input.csv", index=False)
    pd.DataFrame([{"spid": "TX001", "casn": "116-06-3", "chnm": "Aldicarb"}]).to_csv(
        kdir / "MEA_Chemicals.csv", index=False
    )
    pd.DataFrame([{"Type": "Neuroactive", "CASRN": "116-06-3", "Name": "Aldicarb"}]).to_csv(
        kdir / "MEA_Truth_Chemicals.csv", index=False
    )

    df = load_kosnik_acute_mea(tmp_path, min_active_electrodes=10)
    assert len(df) == 2
    assert df["plate_uid"].nunique() == 2
    assert df["well_uid"].nunique() == 2
    assert "MEA_BURST_DURATION_AVG_(SEC)_BASELINE" in df.columns
    tx_row = df[df["sample_id"] == "TX001"].iloc[0]
    assert tx_row["truth_type"] == "Neuroactive"
    assert tx_row["chemical_name"] == "Aldicarb"


def test_load_trujillo_lfp_drops_empty_wells(tmp_path: pathlib.Path):
    tdir = tmp_path / "trujillo_2019"
    tdir.mkdir()
    for fname in ("LFP_Sp_161217.mat", "LFP_Sp_161217_Drugs.mat"):
        with h5py.File(tdir / fname, "w") as f:
            f.create_dataset("fs_ds", data=np.array([[1000.0]]))
            dt = h5py.special_dtype(ref=h5py.Reference)
            lfp_ds = f.create_dataset("LFP", shape=(1, 3), dtype=dt)
            grp = f.create_group("#refs#")
            for w in range(3):
                if w == 0:
                    ds = grp.create_dataset(f"w{w}", data=np.array([0, 0], dtype=np.uint64))
                else:
                    ds = grp.create_dataset(f"w{w}", data=np.ones((4, 200), dtype=np.float64) * w)
                lfp_ds[0, w] = ds.ref

    lfp, fs = load_trujillo_lfp(tmp_path, drop_empty_wells=True)
    assert np.isclose(fs, 1000.0)
    assert set(lfp.keys()) == {"Control_w01", "Control_w02", "Drugs_w01", "Drugs_w02"}
    assert lfp["Control_w01"].shape == (4, 200)
