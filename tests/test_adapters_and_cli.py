"""Tests for real-world MEA ecosystem adapters (Axion AxIS/NMT, SpikeInterface, NWB) and user CLI."""
from __future__ import annotations

import json
import pathlib

import h5py
import numpy as np
import pandas as pd
import pytest

from meavalidate.adapters import (
    load_axion_nmt_csv,
    load_axion_spike_list_csv,
    load_cortical_labs_metadata,
    spikes_from_cortical_labs_h5,
    spikes_from_cortical_labs_recording,
    spikes_from_maxwell_h5,
    spikes_from_mcs_h5,
    spikes_from_nwb,
    spikes_from_spikeinterface,
)
from meavalidate.cli import main as cli_main
from meavalidate.leakage_ladder import EXTENDED_WINDOW_FEATURE_NAMES, extract_window_features_from_unit


def test_load_axion_nmt_csv_transposed_and_tabular(tmp_path: pathlib.Path):
    # 1. Transposed AxIS / NMT block with metadata preamble, quoted commas in metric names, and summary footer
    transposed = tmp_path / "plate01_nmt.csv"
    transposed.write_text(
        "Axion BioSystems Neural Metric Tool Export\n"
        "Plate Type,48-Well\n"
        "\n"
        "Well,A1,A2,B1,B2\n"
        "Number of Spikes,1200,950,2400,2100\n"
        '"Mean Firing Rate, Active (Hz)",2.5,1.9,5.0,4.4\n'
        "Burst Percentage - Avg,40.0,35.5,72.1,68.0\n"
        "Treatment/Well Averages,DMSO,DMSO,BIC,BIC\n",
        encoding="utf-8",
    )
    df_t = load_axion_nmt_csv(transposed)
    assert len(df_t) == 4
    assert df_t["well_id"].tolist() == ["A1", "A2", "B1", "B2"]
    assert df_t["plate_id"].unique().tolist() == ["plate01_nmt"]
    # Quoted comma must NOT shift columns across wells
    assert np.allclose(df_t["Mean Firing Rate, Active (Hz)"].to_numpy(float), [2.5, 1.9, 5.0, 4.4])

    # 2. Tidy well-per-row CSV
    tidy = tmp_path / "tidy_nmt.csv"
    pd.DataFrame([
        {"WellID": "a1", "Mean Firing Rate (Hz)": 1.2, "treatment": "DMSO"},
        {"WellID": "a2", "Mean Firing Rate (Hz)": 3.4, "treatment": "BIC"},
    ]).to_csv(tidy, index=False)
    df_w = load_axion_nmt_csv(tidy, plate_id="P99")
    assert df_w["well_id"].tolist() == ["A1", "A2"]
    assert df_w["plate_id"].unique().tolist() == ["P99"]

    # 3. 384-well Axion Maestro plate (A1..P24) + Treatment metadata row above metrics
    nmt_384 = tmp_path / "plate384_nmt.csv"
    nmt_384.write_text(
        "Axion BioSystems Neural Metric Tool Export\n"
        "Plate Type,384-Well\n"
        "Measurement,A1,A24,H12,I1,P24\n"
        "Treatment,DMSO,DMSO,BIC,BIC,PTX\n"
        "Number of Spikes,1000,1100,2500,2600,3200\n"
        "Mean Firing Rate (Hz),1.5,1.6,3.8,4.0,5.2\n"
        "Plate Averages,2.0,2.0,2.0,2.0,2.0\n",
        encoding="utf-8",
    )
    df_384 = load_axion_nmt_csv(nmt_384)
    assert df_384["well_id"].tolist() == ["A1", "A24", "H12", "I1", "P24"]
    assert df_384["treatment"].tolist() == ["DMSO", "DMSO", "BIC", "BIC", "PTX"]
    assert np.allclose(df_384["Mean Firing Rate (Hz)"].to_numpy(float), [1.5, 1.6, 3.8, 4.0, 5.2])

    # 4. Multi-section NMT export: Concentration BEFORE Treatment above metrics, plus
    #    Well Std Dev & Electrode Averages secondary blocks below metrics must NOT contaminate output.
    multi_sec = tmp_path / "plate_multisection_nmt.csv"
    multi_sec.write_text(
        "Axion BioSystems Neural Metric Tool Export\n"
        "Well,A1,A2,B1,B2\n"
        "Concentration (uM),0,0,10,10\n"
        "Treatment,DMSO,DMSO,BIC,BIC\n"
        "Number of Spikes,100,120,300,320\n"
        "Mean Firing Rate (Hz),1.0,1.2,3.0,3.2\n"
        "Electrode Impedance (kOhm),50,51,52,53\n"
        "\n"
        "Well Std Dev\n"
        "Number of Spikes,5,6,7,8\n"
        "Std Only Metric,99,99,99,99\n"
        "\n"
        "Electrode Averages\n"
        "Electrode,A1_11,A1_12,A2_11,A2_12\n"
        "Electrode Only Metric,77,77,77,77\n",
        encoding="utf-8",
    )
    df_ms = load_axion_nmt_csv(multi_sec)
    assert df_ms["well_id"].tolist() == ["A1", "A2", "B1", "B2"]
    assert df_ms["treatment"].tolist() == ["DMSO", "DMSO", "BIC", "BIC"]
    assert np.allclose(df_ms["Concentration (uM)"].to_numpy(float), [0.0, 0.0, 10.0, 10.0])
    assert np.allclose(df_ms["Number of Spikes"].to_numpy(float), [100.0, 120.0, 300.0, 320.0])
    assert np.allclose(df_ms["Electrode Impedance (kOhm)"].to_numpy(float), [50.0, 51.0, 52.0, 53.0])
    assert "Std Only Metric" not in df_ms.columns
    assert "Electrode Only Metric" not in df_ms.columns

    # 5. Repeated Well header row immediately starting a second block (no section title line)
    rep_hdr = tmp_path / "plate_rep_hdr_nmt.csv"
    rep_hdr.write_text(
        "Well,A1,A2,B1,B2\n"
        "Number of Spikes,100,120,300,320\n"
        "\n"
        "Well,A1,A2,B1,B2\n"
        "Second Block Metric,9,9,9,9\n",
        encoding="utf-8",
    )
    df_rh = load_axion_nmt_csv(rep_hdr)
    assert "Number of Spikes" in df_rh.columns
    assert "Second Block Metric" not in df_rh.columns

    # 6. Zero-padded well IDs (A01..B02) normalize canonically to A1..B2 + European semicolon/comma-decimal CSV
    euro_csv = tmp_path / "plate_eu_nmt.csv"
    euro_csv.write_text(
        "Axion BioSystems Neural Metric Tool Export\n"
        "Well;A01;A02;B01;B02\n"
        "Treatment;DMSO;DMSO;BIC;BIC\n"
        "Mean Firing Rate (Hz);1,25;1,50;4,75;5,00\n",
        encoding="utf-8",
    )
    df_eu = load_axion_nmt_csv(euro_csv)
    assert df_eu["well_id"].tolist() == ["A1", "A2", "B1", "B2"]
    assert df_eu["treatment"].tolist() == ["DMSO", "DMSO", "BIC", "BIC"]
    assert np.allclose(df_eu["Mean Firing Rate (Hz)"].to_numpy(float), [1.25, 1.50, 4.75, 5.00])

    # Tabular zero-padded well IDs also normalize canonically
    tidy_pad = tmp_path / "tidy_pad.csv"
    pd.DataFrame([
        {"WellID": "a01", "MFR": 1.1},
        {"WellID": "H09", "MFR": 2.2},
    ]).to_csv(tidy_pad, index=False)
    df_tp = load_axion_nmt_csv(tidy_pad)
    assert df_tp["well_id"].tolist() == ["A1", "H9"]


def test_load_axion_spike_list_csv_and_feature_pipeline(tmp_path: pathlib.Path):
    sp_csv = tmp_path / "run1_spike_list.csv"
    burst_t = np.concatenate([t0 + np.arange(8) * 0.020 for t0 in np.arange(1.0, 58.0, 3.0)])
    rows = []
    for ch_i in range(4):
        for t in burst_t + 0.002 * ch_i:
            rows.append({"Time (s)": float(t), "Electrode": f"A1_1{ch_i}", "Amplitude (mV)": -0.05})
    rows.append({"Time (s)": 10.0, "Electrode": "A1_99", "Amplitude (mV)": -0.50})  # noisy channel
    pd.DataFrame(rows).to_csv(sp_csv, index=False)

    # Also verify AxIS metadata preamble skipping before the column header
    sp_preamble = tmp_path / "run1_preamble_spike_list.csv"
    sp_preamble.write_text(
        "Axion BioSystems Spike List Export\nInvestigator,LabA\n\n" + sp_csv.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    sp_pre_dict, dur_pre = load_axion_spike_list_csv(sp_preamble, exclude_channels=["A1_99"], duration_sec=60.0)
    assert set(sp_pre_dict.keys()) == {"A1"} and len(sp_pre_dict["A1"]) == 4 and np.isclose(dur_pre, 60.0)

    spikes_by_well, dur = load_axion_spike_list_csv(sp_csv, exclude_channels=["A1_99"], duration_sec=60.0)
    assert set(spikes_by_well.keys()) == {"A1"}
    assert "A1_99" not in spikes_by_well["A1"]
    assert len(spikes_by_well["A1"]) == 4
    wdf = extract_window_features_from_unit(
        spikes_by_well["A1"], duration_sec=dur, window_sec=30.0,
        n_total_channels=16, burst_method="log_isi", include_network_features=True,
    )
    assert list(wdf.columns) == ["window_idx"] + EXTENDED_WINDOW_FEATURE_NAMES
    assert wdf["mean_pair_sttc_50ms"].mean() > 0.95
    assert wdf["net_burst_rate_per_min"].mean() > 15.0


def test_spikes_from_spikeinterface_and_nwb(tmp_path: pathlib.Path):
    class _MockSorting:
        def get_sampling_frequency(self) -> float:
            return 20000.0

        def get_unit_ids(self):
            return [10, 20]

        def get_unit_spike_train(self, unit_id, segment_index=0):
            return np.array([20000, 40000, 60000]) if unit_id == 10 else np.array([20200, 40200])

    sp_si, dur_si = spikes_from_spikeinterface(_MockSorting())
    assert set(sp_si.keys()) == {"10", "20"}
    assert np.allclose(sp_si["10"], [1.0, 2.0, 3.0])
    assert np.isclose(dur_si, 3.0)

    # Synthetic NWB HDF5 units table
    nwb_path = tmp_path / "session.nwb"
    with h5py.File(nwb_path, "w") as f:
        u = f.create_group("units")
        u.create_dataset("id", data=np.array([b"u0", b"u1", b"u2"]))
        u.create_dataset("well_id", data=np.array([b"A1", b"A1", b"B1"]))
        u.create_dataset("spike_times", data=np.array([1.0, 2.0, 1.01, 2.01, 5.0]))
        u.create_dataset("spike_times_index", data=np.array([2, 4, 5], dtype=np.int64))

    sp_flat, dur_nwb = spikes_from_nwb(nwb_path)
    assert np.isclose(dur_nwb, 5.0)
    assert np.allclose(sp_flat["u1"], [1.01, 2.01])

    sp_grp, _ = spikes_from_nwb(nwb_path, group_by_column="well_id")
    assert set(sp_grp.keys()) == {"A1", "B1"}
    assert set(sp_grp["A1"].keys()) == {"u0", "u1"}


def test_spikes_from_mcs_h5_and_maxwell_h5(tmp_path: pathlib.Path):
    # 1. Synthetic Multi Channel Systems (MCS) HDF5 TimeStampStream (microseconds -> seconds)
    mcs_path = tmp_path / "mcs_recording.h5"
    with h5py.File(mcs_path, "w") as f:
        rec = f.create_group("Data/Recording_0")
        rec.attrs["Duration"] = 60_000_000  # 60 s in us
        sgrp = rec.create_group("TimeStampStream/Stream_0")
        info_dt = np.dtype([("TimeStampEntityID", "<i4"), ("Label", "S16")])
        sgrp.create_dataset("InfoTimeStamp", data=np.array([(0, b"E12"), (1, b"E23")], dtype=info_dt))
        sgrp.create_dataset("TimeStampEntity_0", data=np.array([1_000_000, 2_500_000, 5_000_000], dtype=np.int64))
        sgrp.create_dataset("TimeStampEntity_1", data=np.array([1_010_000, 2_510_000], dtype=np.int64))

    sp_mcs, dur_mcs = spikes_from_mcs_h5(mcs_path)
    assert np.isclose(dur_mcs, 60.0)
    assert set(sp_mcs.keys()) == {"E12", "E23"}
    assert np.allclose(sp_mcs["E12"], [1.0, 2.5, 5.0])
    assert np.allclose(sp_mcs["E23"], [1.01, 2.51])

    # 2. Synthetic MaxWell MaxTwo multi-well HDF5 (wells/well000/rec0000/spikes)
    mx2_path = tmp_path / "maxtwo.raw.h5"
    sp_dt = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
    with h5py.File(mx2_path, "w") as f:
        r0 = f.create_group("wells/well000/rec0000")
        r0.create_dataset("settings/sampling", data=np.array([20000.0]))
        r0.create_dataset(
            "spikes",
            data=np.array([(100000, 10, -50.0), (120000, 10, -55.0), (100200, 11, -48.0)], dtype=sp_dt),
        )
        r1 = f.create_group("wells/well001/rec0000")
        r1.create_dataset("settings/sampling", data=np.array([20000.0]))
        r1.create_dataset("spikes", data=np.array([(200000, 5, -60.0), (240000, 5, -62.0)], dtype=sp_dt))

    sp_mx2, dur_mx2 = spikes_from_maxwell_h5(mx2_path)
    assert set(sp_mx2.keys()) == {"well000", "well001"}
    assert np.allclose(sp_mx2["well000"]["10"], [0.0, 1.0])
    assert np.allclose(sp_mx2["well000"]["11"], [0.01])
    assert np.allclose(sp_mx2["well001"]["5"], [0.0, 2.0])
    assert np.isclose(dur_mx2, 2.0)

    sp_w0, _ = spikes_from_maxwell_h5(mx2_path, well_id="well000")
    assert set(sp_w0.keys()) == {"10", "11"}

    # 3. Synthetic MaxWell MaxOne single-well HDF5 (proc0/spikeTimes)
    mx1_path = tmp_path / "maxone.raw.h5"
    with h5py.File(mx1_path, "w") as f:
        f.create_dataset("settings/sampling", data=np.array([20000.0]))
        f.create_dataset(
            "proc0/spikeTimes",
            data=np.array([(20000, 7, -40.0), (40000, 7, -42.0)], dtype=sp_dt),
        )
    sp_mx1, dur_mx1 = spikes_from_maxwell_h5(mx1_path, zero_origin=False)
    assert np.allclose(sp_mx1["7"], [1.0, 2.0])
    assert np.isclose(dur_mx1, 2.0)

    # 4. CLI extract-spikes works end-to-end on --mcs-h5 and --maxwell-h5
    mcs_out = tmp_path / "mcs_feats.csv"
    assert cli_main(["extract-spikes", "--mcs-h5", str(mcs_path), "--window", "30", "--csv-out", str(mcs_out)]) == 0
    assert len(pd.read_csv(mcs_out)) == 2

    mx_out = tmp_path / "mx_feats.csv"
    assert cli_main(["extract-spikes", "--maxwell-h5", str(mx2_path), "--window", "1", "--duration", "2", "--csv-out", str(mx_out)]) == 0
    mx_df = pd.read_csv(mx_out)
    assert set(mx_df["well_id"]) == {"well000", "well001"}


def test_cli_reml_power_audit_cv_and_extract_spikes(tmp_path: pathlib.Path):
    rng = np.random.default_rng(7)
    rows = []
    for d in range(6):
        ud = rng.normal(0, 1.0)
        for p in range(2):
            up = rng.normal(0, 0.5)
            for w in range(4):
                trt = "drug" if w < 2 else "veh"
                rows.append({
                    "donor": f"D{d}",
                    "plate": f"P{d}_{p}",
                    "trt": trt,
                    "y": (1.5 if trt == "drug" else 0.0) + ud + up + rng.normal(0, 0.4),
                    "f1": (2.0 if trt == "drug" else 0.0) + rng.normal(0, 0.5),
                    "f2": rng.normal(),
                })
    csv_path = tmp_path / "mea.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    reml_json = tmp_path / "reml.json"
    diag_csv = tmp_path / "reml_diag.csv"
    rc = cli_main([
        "reml", "--csv", str(csv_path), "--y", "y", "--fixed", "trt",
        "--vc", "donor", "plate", "--ref", "trt=veh",
        "--method", "kenward_roger", "--anova",
        "--diagnostics-csv", str(diag_csv),
        "--format", "json", "--json-out", str(reml_json),
    ])
    assert rc == 0
    reml_out = json.loads(reml_json.read_text(encoding="utf-8"))
    assert reml_out["converged"] is True
    assert reml_out["fixed_col_types"] == {"trt": "categorical"}
    assert len(reml_out["anova"]) == 1
    assert any(r["term"] == "trt_drug" for r in reml_out["fixed_effects"])
    assert len(pd.read_csv(diag_csv)) == len(rows)

    pwr_json = tmp_path / "pwr.json"
    rc2 = cli_main([
        "power", "--preset", "pavlinek", "--design", "within_plate",
        "--K", "4", "--P", "2", "--W", "3", "--W-veh", "8",
        "--doses", "5", "--dropout", "0.10", "--d", "1.0", "--sims", "200",
        "--json-out", str(pwr_json),
    ])
    assert rc2 == 0
    pwr_out = json.loads(pwr_json.read_text(encoding="utf-8"))
    assert pwr_out["total_plates"] == 8
    assert pwr_out["wells_per_plate"] == 23

    # Multi-site CLI --trt-var-scale must be wired into simulate_multisite_power_cell
    ms1_json = tmp_path / "ms1.json"
    ms9_json = tmp_path / "ms9.json"
    assert cli_main([
        "power", "--L", "4", "--K", "2", "--P", "1", "--W", "3", "--W-veh", "8",
        "--var-site", "0.10", "--var-site-x-trt", "0.0", "--var-top", "0.02",
        "--var-mid", "0.20", "--var-resid", "0.68", "--var-top-x-trt", "0.0",
        "--d", "0.8", "--trt-var-scale", "1.0", "--sims", "600", "--json-out", str(ms1_json),
    ]) == 0
    assert cli_main([
        "power", "--L", "4", "--K", "2", "--P", "1", "--W", "3", "--W-veh", "8",
        "--var-site", "0.10", "--var-site-x-trt", "0.0", "--var-top", "0.02",
        "--var-mid", "0.20", "--var-resid", "0.68", "--var-top-x-trt", "0.0",
        "--d", "0.8", "--trt-var-scale", "9.0", "--sims", "600", "--json-out", str(ms9_json),
    ]) == 0
    ms1_out = json.loads(ms1_json.read_text(encoding="utf-8"))
    ms9_out = json.loads(ms9_json.read_text(encoding="utf-8"))
    assert ms9_out["trt_resid_var_scale"] == 9.0
    assert ms9_out["reject_site_level"] < ms1_out["reject_site_level"] - 0.10

    cv_csv = tmp_path / "cv.csv"
    rc3 = cli_main([
        "audit-cv", "--csv", str(csv_path), "--features", "f1", "f2",
        "--label", "trt", "--group", "plate", "--splits", "3", "--perms", "3",
        "--compare-leaky", "--csv-out", str(cv_csv),
    ])
    assert rc3 == 0
    assert len(pd.read_csv(cv_csv)) == 6

    sp_csv = tmp_path / "sp.csv"
    sp_rows = [
        {"Time (s)": t, "Electrode": f"A1_{ch}"}
        for ch in range(4) for t in np.arange(0.5, 59.5, 0.5)
    ]
    sp_rows.append({"Time (s)": 10.0, "Electrode": "A1_99"})  # 1 spike / 30 s = 2 spk/min < 5 spk/min
    pd.DataFrame(sp_rows).to_csv(sp_csv, index=False)
    feat_csv = tmp_path / "feats.csv"
    rc4 = cli_main([
        "extract-spikes", "--axion-spikes", str(sp_csv),
        "--window", "30", "--duration", "60", "--n-channels", "16",
        "--min-active-spikes-per-min", "5.0",
        "--network", "--csv-out", str(feat_csv),
    ])
    assert rc4 == 0
    feat_df = pd.read_csv(feat_csv)
    assert len(feat_df) == 2
    assert "mean_spikes_per_net_burst" in feat_df.columns
    assert (feat_df["n_active_ch"] == 4.0).all()

    # Verify strict RFC 8259 JSON (no bare NaN/Infinity tokens) from CLI power (n_doses=1) & missing-cell reml
    pwr1_json = tmp_path / "pwr1.json"
    rc5 = cli_main([
        "power", "--preset", "pavlinek", "--design", "within_plate",
        "--K", "4", "--P", "2", "--W", "6", "--doses", "1", "--d", "1.0", "--sims", "100",
        "--json-out", str(pwr1_json),
    ])
    assert rc5 == 0
    raw_pwr1 = pwr1_json.read_text(encoding="utf-8")
    assert "NaN" not in raw_pwr1 and "Infinity" not in raw_pwr1
    parsed_pwr1 = json.loads(raw_pwr1)
    assert parsed_pwr1["dunnett_rho"] is None

    mc_rows = [
        {"donor": f"D{i % 6}", "a": a, "b": b, "y": float(rng.normal())}
        for i in range(30)
        for a, b in [("A0", "B0"), ("A0", "B1"), ("A1", "B0"), ("A1", "B1"), ("A2", "B0")]
    ]
    mc_csv = tmp_path / "mc3x2.csv"
    mc_json = tmp_path / "mc3x2.json"
    pd.DataFrame(mc_rows).to_csv(mc_csv, index=False)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rc6 = cli_main([
            "reml", "--csv", str(mc_csv), "--y", "y", "--fixed", "a*b",
            "--vc", "donor", "--drop-rank-deficient", "--anova",
            "--format", "json", "--json-out", str(mc_json),
        ])
    assert rc6 == 0
    raw_mc = mc_json.read_text(encoding="utf-8")
    assert "NaN" not in raw_mc and "Infinity" not in raw_mc
    parsed_mc = json.loads(raw_mc)
    b_row = [r for r in parsed_mc["anova"] if r["term"] == "b"][0]
    assert b_row["num_df"] == 0 and b_row["f_value"] is None and b_row["p_value"] is None


def test_axion_nmt_long_preamble_all_na_metric_and_semicolon_dot_decimal(tmp_path: pathlib.Path):
    """Regression tests for Axion NMT/spike-list CSV edge cases:
    - >100-line metadata preamble (up to 500 lines)
    - All-NA metric rows (e.g. Synchrony Index on silent plates) preserved inside Well Averages
    - European semicolon-delimited CSVs with dot decimals (never mis-corrupted as comma decimals)
    - European semicolon + comma-decimal Axion spike list CSV
    """
    preamble = "\n".join(f"MetaKey_{i},MetaVal_{i}" for i in range(140))
    long_nmt = tmp_path / "long_preamble_nmt.csv"
    long_nmt.write_text(
        preamble + "\n"
        "Well,A1,A2,B1,B2\n"
        "Treatment,DMSO,DMSO,BIC,BIC\n"
        "Number of Spikes,100,120,300,320\n"
        "Synchrony Index,NA,-,nan,\n"
        "Mean Firing Rate (Hz),1.0,1.2,3.0,3.2\n"
        "\n"
        "Well Std Dev\n"
        "Std Only Metric,9,9,9,9\n",
        encoding="utf-8",
    )
    df_long = load_axion_nmt_csv(long_nmt)
    assert df_long["well_id"].tolist() == ["A1", "A2", "B1", "B2"]
    assert "Synchrony Index" in df_long.columns
    assert df_long["Synchrony Index"].isna().all()
    assert np.allclose(df_long["Mean Firing Rate (Hz)"].to_numpy(float), [1.0, 1.2, 3.0, 3.2])
    assert "Std Only Metric" not in df_long.columns

    # Semicolon-delimited tidy CSV using DOT decimals (common in European software/R write.csv2 variants)
    semi_dot = tmp_path / "semi_dot_tidy.csv"
    semi_dot.write_text(
        "WellID;Mean Firing Rate (Hz);Treatment\n"
        "A01;1.25;DMSO\n"
        "A02;3.75;BIC\n",
        encoding="utf-8",
    )
    df_sd = load_axion_nmt_csv(semi_dot)
    assert df_sd["well_id"].tolist() == ["A1", "A2"]
    assert np.allclose(df_sd["Mean Firing Rate (Hz)"].to_numpy(float), [1.25, 3.75])

    # European semicolon + comma-decimal Axion spike list CSV
    eu_sp = tmp_path / "eu_spike_list.csv"
    eu_sp.write_text(
        "Axion BioSystems Spike List Export\n"
        "Investigator;Dr. Test\n"
        "\n"
        "Time (s);Electrode;Amplitude (mV)\n"
        "1,25;A01_11;-0,05\n"
        "2,50;A01_11;-0,06\n"
        "3,75;B02_21;-0,07\n",
        encoding="utf-8",
    )
    sp_eu, dur_eu = load_axion_spike_list_csv(eu_sp)
    assert set(sp_eu.keys()) == {"A1", "B2"}
    assert np.allclose(sp_eu["A1"]["A01_11"], [1.25, 2.50])
    assert np.allclose(sp_eu["B2"]["B02_21"], [3.75])
    assert np.isclose(dur_eu, 3.75)


def test_spikeinterface_canonical_return_times_multiwell_and_noise_filter():
    """Verify spikes_from_spikeinterface uses SpikeInterface's canonical return_times=True API
    (preserving non-zero t_start), supports group_by_property for multi-well plates, and filters
    noise-labeled units when exclude_noise=True.
    """
    class _StrictModernSorting:
        def get_sampling_frequency(self) -> float:
            return 20000.0

        def get_unit_ids(self):
            return [1, 2, 3]

        def get_unit_spike_train(self, unit_id, segment_index=0, return_times=False):
            frames = {
                1: np.array([20000, 50000]),
                2: np.array([22000, 60000]),
                3: np.array([10000, 30000]),
            }[unit_id]
            if return_times:
                # Non-zero t_start = 100.0 s (only captured if return_times=True is actually passed!)
                return 100.0 + frames / 20000.0
            return frames

        def get_property(self, key):
            props = {
                "well": np.array(["A1", "B1", "A1"]),
                "KSLabel": np.array(["good", "good", "noise"]),
            }
            if key not in props:
                raise KeyError(key)
            return props[key]

    sorting = _StrictModernSorting()
    sp_flat, dur_flat = spikes_from_spikeinterface(sorting)
    assert np.allclose(sp_flat["1"], [101.0, 102.5])
    assert np.allclose(sp_flat["2"], [101.1, 103.0])
    assert np.isclose(dur_flat, 103.0)

    sp_grp, _ = spikes_from_spikeinterface(sorting, group_by_property="well", exclude_noise=True)
    assert set(sp_grp.keys()) == {"A1", "B1"}
    assert set(sp_grp["A1"].keys()) == {"1"}  # unit 3 filtered as noise!
    assert set(sp_grp["B1"].keys()) == {"2"}

    # Legacy per-unit get_unit_property fallback also works cleanly
    class _LegacyPropSorting(_StrictModernSorting):
        get_property = None  # disable modern bulk method

        def get_unit_property(self, unit_id, key):
            return {"well": {1: "A1", 2: "B1", 3: "A1"}, "KSLabel": {1: "good", 2: "good", 3: "noise"}}[key][unit_id]

    sp_leg, _ = spikes_from_spikeinterface(_LegacyPropSorting(), group_by_property="well", exclude_noise=True)
    assert set(sp_leg["A1"].keys()) == {"1"} and set(sp_leg["B1"].keys()) == {"2"}


def test_nwb_h5py_reference_and_dynamic_table_region_grouping(tmp_path: pathlib.Path):
    """Verify spikes_from_nwb dereferences h5py.Reference (e.g. electrode_group) and both flat
    and ragged NWB DynamicTableRegion columns (e.g. units/electrodes + electrodes_index).
    """
    nwb_path = tmp_path / "modern_nwb.nwb"
    with h5py.File(nwb_path, "w") as f:
        ee = f.create_group("general/extracellular_ephys")
        eg_a = ee.create_group("eg_A1")
        eg_b = ee.create_group("eg_B1")

        # Electrodes DynamicTable
        etab = ee.create_group("electrodes")
        etab.create_dataset("id", data=np.array([0, 1, 2], dtype=np.int64))
        etab.create_dataset("location", data=np.array([b"A1", b"A1", b"B1"]))

        u = f.create_group("units")
        u.create_dataset("id", data=np.array([0, 1, 2], dtype=np.int64))
        u.create_dataset("spike_times", data=np.array([1.0, 2.0, 1.5, 2.5, 4.0]))
        u.create_dataset("spike_times_index", data=np.array([2, 4, 5], dtype=np.int64))

        # 1. h5py.Reference column (standard NWB units/electrode_group)
        ref_dt = h5py.ref_dtype
        u.create_dataset("electrode_group", data=np.array([eg_a.ref, eg_a.ref, eg_b.ref], dtype=ref_dt))

        # 2. Flat DynamicTableRegion referencing electrodes table
        ds_flat_reg = u.create_dataset("primary_electrode", data=np.array([0, 1, 2], dtype=np.int64))
        ds_flat_reg.attrs["table"] = etab.ref

        # 3. Ragged DynamicTableRegion (standard NWB units/electrodes + units/electrodes_index)
        ds_rag = u.create_dataset("electrodes", data=np.array([0, 1, 1, 2], dtype=np.int64))
        ds_rag.attrs["table"] = etab.ref
        u.create_dataset("electrodes_index", data=np.array([2, 3, 4], dtype=np.int64))

    sp_ref, dur = spikes_from_nwb(nwb_path, group_by_column="electrode_group")
    assert np.isclose(dur, 4.0)
    assert set(sp_ref.keys()) == {"eg_A1", "eg_B1"}
    assert set(sp_ref["eg_A1"].keys()) == {"0", "1"}
    assert set(sp_ref["eg_B1"].keys()) == {"2"}

    sp_flat_reg, _ = spikes_from_nwb(nwb_path, group_by_column="primary_electrode")
    assert set(sp_flat_reg.keys()) == {"A1", "B1"}
    assert set(sp_flat_reg["A1"].keys()) == {"0", "1"}

    sp_rag, _ = spikes_from_nwb(nwb_path, group_by_column="electrodes")
    assert set(sp_rag.keys()) == {"A1", "B1"}
    assert set(sp_rag["A1"].keys()) == {"0", "1"}
    assert set(sp_rag["B1"].keys()) == {"2"}


def test_mcs_multiwell_exponent_maxwell_frame_nos_datastore_and_cli_options(tmp_path: pathlib.Path):
    """Verify:
    - MCS HDF5 honors InfoTimeStamp Exponent (-3 = ms) and auto-groups Multiwell-MEA plates by well
    - MaxWell HDF5 preserves leading silence & recording duration via groups/routed/frame_nos
    - MaxWell multi-well data_store/data0000..data0001 layout parses cleanly
    - CLI --mcs-h5 multiwell output, --t-start, and power --L 1 --design unpaired_site work end-to-end
    """
    # 1. MCS Multiwell-MEA with millisecond Exponent = -3 and well-prefixed labels
    mcs_mw = tmp_path / "mcs_multiwell.h5"
    with h5py.File(mcs_mw, "w") as f:
        rec = f.create_group("Data/Recording_0")
        rec.attrs["Duration"] = 30_000_000  # 30 s in us
        sgrp = rec.create_group("TimeStampStream/Stream_0")
        info_dt = np.dtype([
            ("TimeStampEntityID", "<i4"),
            ("Label", "S16"),
            ("GroupID", "<i4"),
            ("Exponent", "<i4"),
        ])
        sgrp.create_dataset(
            "InfoTimeStamp",
            data=np.array([(0, b"A1_12", 0, -3), (1, b"A1_13", 0, -3), (2, b"B1_12", 1, -3)], dtype=info_dt),
        )
        # Timestamps in ms (Exponent = -3 -> multiply by 1e-3)
        sgrp.create_dataset("TimeStampEntity_0", data=np.array([1500, 3000], dtype=np.int64))
        sgrp.create_dataset("TimeStampEntity_1", data=np.array([1600, 3100], dtype=np.int64))
        sgrp.create_dataset("TimeStampEntity_2", data=np.array([2000, 4500], dtype=np.int64))

    sp_mw, dur_mw = spikes_from_mcs_h5(mcs_mw)
    assert np.isclose(dur_mw, 30.0)
    assert set(sp_mw.keys()) == {"A1", "B1"}
    assert np.allclose(sp_mw["A1"]["A1_12"], [1.5, 3.0])
    assert np.allclose(sp_mw["B1"]["B1_12"], [2.0, 4.5])

    sp_mw_flat, _ = spikes_from_mcs_h5(mcs_mw, group_by_well=False)
    assert set(sp_mw_flat.keys()) == {"A1_12", "A1_13", "B1_12"}

    # CLI --mcs-h5 on Multiwell-MEA emits well_id column cleanly
    mcs_mw_csv = tmp_path / "mcs_mw_feats.csv"
    assert cli_main([
        "extract-spikes", "--mcs-h5", str(mcs_mw), "--window", "15", "--csv-out", str(mcs_mw_csv)
    ]) == 0
    df_mcs_mw = pd.read_csv(mcs_mw_csv)
    assert set(df_mcs_mw["well_id"]) == {"A1", "B1"}
    assert len(df_mcs_mw) == 4

    # 2. MaxWell HDF5 with groups/routed/frame_nos preserving 10 s leading silence and 60 s duration
    mx_fn = tmp_path / "maxwell_frameno.raw.h5"
    sp_dt = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
    with h5py.File(mx_fn, "w") as f:
        r0 = f.create_group("wells/well000/rec0000")
        r0.create_dataset("settings/sampling", data=np.array([20000.0]))
        # True recording frames: [100_000 .. 1_300_000] (60.0 s); spikes start at 300_000 (t = 10.0 s)
        r0.create_dataset("groups/routed/frame_nos", data=np.array([100_000, 1_300_000], dtype=np.int64))
        r0.create_dataset(
            "spikes",
            data=np.array([(300_000, 10, -50.0), (340_000, 10, -52.0)], dtype=sp_dt),
        )
    sp_fn, dur_fn = spikes_from_maxwell_h5(mx_fn, well_id="well000")
    assert np.allclose(sp_fn["10"], [10.0, 12.0])
    assert np.isclose(dur_fn, 60.0)

    # 3. MaxWell multi-well data_store/data0000..data0001 layout
    mx_ds = tmp_path / "maxwell_datastore.raw.h5"
    with h5py.File(mx_ds, "w") as f:
        for idx, base_fr in [(0, 20_000), (1, 40_000)]:
            g = f.create_group(f"data_store/data{idx:04d}")
            g.create_dataset("settings/sampling", data=np.array([20000.0]))
            g.create_dataset("groups/routed/frame_nos", data=np.array([base_fr, base_fr + 200_000], dtype=np.int64))
            g.create_dataset("spikes", data=np.array([(base_fr + 20_000, 7, -45.0)], dtype=sp_dt))
    sp_ds, dur_ds = spikes_from_maxwell_h5(mx_ds)
    assert set(sp_ds.keys()) == {"data0000", "data0001"}
    assert np.allclose(sp_ds["data0000"]["7"], [1.0])
    assert np.allclose(sp_ds["data0001"]["7"], [1.0])
    assert np.isclose(dur_ds, 10.0)

    sp_ds1, _ = spikes_from_maxwell_h5(mx_ds, well_id="data0001")
    assert np.allclose(sp_ds1["7"], [1.0])

    # 4. CLI extract-spikes --t-start + power --L 1 --design unpaired_site symmetry
    mx_ts_csv = tmp_path / "mx_tstart.csv"
    assert cli_main([
        "extract-spikes", "--maxwell-h5", str(mx_fn), "--t-start", "10.0",
        "--window", "10.0", "--duration", "50.0", "--csv-out", str(mx_ts_csv),
    ]) == 0
    df_ts = pd.read_csv(mx_ts_csv)
    assert len(df_ts) == 5
    assert df_ts.loc[0, "n_active_ch"] == 1.0  # spikes at t=10,12 fall cleanly into window 0!

    pwr_u_json = tmp_path / "pwr_unpaired_sym.json"
    assert cli_main([
        "power", "--preset", "pavlinek", "--design", "unpaired_site",
        "--L", "1", "--K", "4", "--P", "2", "--W", "6", "--d", "1.0",
        "--sims", "100", "--json-out", str(pwr_u_json),
    ]) == 0
    pwr_u = json.loads(pwr_u_json.read_text(encoding="utf-8"))
    assert pwr_u["design"] == "unpaired_top"


def test_spikeinterface_sorting_analyzer_unwrap_and_zero_origin_nwb(tmp_path):
    """Verify SortingAnalyzer unwrapping + zero_origin=True for SpikeInterface and NWB."""

    class _MockRecording:
        def get_start_time(self, segment_index=0):
            return 1000.0

    class _MockSorting:
        def get_sampling_frequency(self):
            return 20000.0

        def get_unit_ids(self):
            return [0, 1]

        def get_unit_spike_train(self, unit_id, segment_index=0, return_times=False):
            t_sec = np.array([1005.0, 1020.0, 1055.0]) + 0.5 * unit_id
            return t_sec if return_times else (t_sec * 20000.0).astype(np.int64)

    class _MockSortingAnalyzer:
        def __init__(self):
            self.sorting = _MockSorting()
            self.recording = _MockRecording()

    an = _MockSortingAnalyzer()
    sp_raw, dur_raw = spikes_from_spikeinterface(an, zero_origin=False)
    assert np.allclose(sp_raw["0"], [1005.0, 1020.0, 1055.0])
    assert np.isclose(dur_raw, 1055.5)

    sp_zero, dur_zero = spikes_from_spikeinterface(an, zero_origin=True)
    assert np.allclose(sp_zero["0"], [5.0, 20.0, 55.0])
    assert np.isclose(dur_zero, 55.5)

    # Offset NWB file with zero_origin=True
    nwb_p = tmp_path / "offset_session.nwb"
    with h5py.File(nwb_p, "w") as f:
        u = f.create_group("units")
        u.create_dataset("spike_times", data=np.array([500.0, 510.0, 560.0, 505.0, 540.0]))
        u.create_dataset("spike_times_index", data=np.array([3, 5], dtype=np.int64))
        u.create_dataset("id", data=np.array([10, 20], dtype=np.int64))

    sp_nwb_z, dur_nwb_z = spikes_from_nwb(nwb_p, zero_origin=True)
    assert np.allclose(sp_nwb_z["10"], [0.0, 10.0, 60.0])
    assert np.allclose(sp_nwb_z["20"], [5.0, 40.0])
    assert np.isclose(dur_nwb_z, 60.0)


def test_mcs_segment_stream_maxwell_compressed_frameno_and_axion_all_blocks(tmp_path, monkeypatch):
    """Verify:
    1. spikes_from_mcs_h5 reads SegmentStream (InfoSegment + SegmentData_ts_*), ignores waveform
       SegmentData_* matrices, and auto-groups Multiwell-MEA wells.
    2. spikes_from_maxwell_h5 wraps compressed frame_nos OSError with hdf5plugin guidance.
    3. load_axion_nmt_csv(..., all_well_blocks=True) parses multi-bin Well Averages blocks while
       skipping Well Std Dev blocks.
    """
    # 1. MCS SegmentStream
    mcs_seg = tmp_path / "mcs_segment_mw.h5"
    with h5py.File(mcs_seg, "w") as f:
        rec = f.create_group("Data/Recording_0")
        rec.attrs["Duration"] = 45_000_000  # 45 s
        sgrp = rec.create_group("SegmentStream/Stream_0")
        info_dt = np.dtype([
            ("SegmentID", "<i4"),
            ("Label", "S16"),
            ("GroupID", "<i4"),
            ("Exponent", "<i4"),
        ])
        sgrp.create_dataset(
            "InfoSegment",
            data=np.array([(0, b"A1_11", 0, -6), (1, b"B2_22", 1, -6)], dtype=info_dt),
        )
        sgrp.create_dataset("SegmentData_ts_0", data=np.array([[1_000_000, 2_500_000]], dtype=np.int64))
        sgrp.create_dataset("SegmentData_ts_1", data=np.array([3_000_000, 4_000_000], dtype=np.int64))
        # Waveform cutout decoy must be ignored cleanly
        sgrp.create_dataset("SegmentData_0", data=np.zeros((40, 2), dtype=np.int32))

    sp_seg, dur_seg = spikes_from_mcs_h5(mcs_seg, stream_type="auto")
    assert np.isclose(dur_seg, 45.0)
    assert set(sp_seg.keys()) == {"A1", "B2"}
    assert np.allclose(sp_seg["A1"]["A1_11"], [1.0, 2.5])
    assert np.allclose(sp_seg["B2"]["B2_22"], [3.0, 4.0])

    # 2. MaxWell compressed frame_nos error guidance
    mx_p = tmp_path / "mx_comp_fn.raw.h5"
    sp_dt = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
    with h5py.File(mx_p, "w") as f:
        r0 = f.create_group("wells/well000/rec0000")
        r0.create_dataset("settings/sampling", data=np.array([20000.0]))
        r0.create_dataset("groups/routed/frame_nos", data=np.array([1000, 2000], dtype=np.int64))
        r0.create_dataset("spikes", data=np.array([(1100, 5, -40.0)], dtype=sp_dt))

    orig_getitem = h5py.Dataset.__getitem__

    def _fail_frame_nos(self, args):
        if self.name.endswith("frame_nos"):
            raise OSError("Can't read data (required filter 'lz4' is not registered)")
        return orig_getitem(self, args)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", _fail_frame_nos)
    with pytest.raises(OSError, match="hdf5plugin"):
        spikes_from_maxwell_h5(mx_p, well_id="well000")
    monkeypatch.setattr(h5py.Dataset, "__getitem__", orig_getitem)

    # 3. Axion NMT multi-bin Well Averages (all_well_blocks=True)
    nmt_multi = tmp_path / "nmt_multibin.csv"
    nmt_multi.write_text(
        "\n".join([
            "Well Averages - Bin 0",
            "Metric,A1,A2,B1",
            "Mean Firing Rate (Hz),1.5,2.5,3.5",
            "Well Std Dev - Bin 0",
            "Metric,A1,A2,B1",
            "Mean Firing Rate (Hz),0.1,0.2,0.3",
            "Well Averages - Bin 1",
            "Metric,A1,A2,B1",
            "Mean Firing Rate (Hz),4.5,5.5,6.5",
        ]),
        encoding="utf-8",
    )
    df_first = load_axion_nmt_csv(nmt_multi, all_well_blocks=False)
    assert len(df_first) == 3 and "block_idx" not in df_first.columns
    df_all = load_axion_nmt_csv(nmt_multi, all_well_blocks=True)
    assert len(df_all) == 6
    assert list(df_all["block_idx"]) == [0, 0, 0, 1, 1, 1]
    assert np.allclose(df_all[df_all["block_idx"] == 1]["Mean Firing Rate (Hz)"].to_numpy(), [4.5, 5.5, 6.5])


def test_cli_new_adapter_preset_and_vector_var_scale_flags(tmp_path, capsys):
    """Verify newly exposed CLI flags across power, extract-spikes, and audit-cv."""
    # 1. power --trt-var-scale vector
    p_json = tmp_path / "pwr_vec.json"
    assert cli_main([
        "power", "--preset", "pavlinek", "--design", "within_plate",
        "--K", "4", "--P", "1", "--W", "3", "--W-veh", "8",
        "--doses", "3", "--d", "0,0.5,1.0", "--trt-var-scale", "1.0,2.0,4.0",
        "--sims", "100", "--json-out", str(p_json),
    ]) == 0
    payload = json.loads(p_json.read_text(encoding="utf-8"))
    assert payload["trt_resid_var_scale"] == [1.0, 2.0, 4.0]

    # 2. extract-spikes --axion-exclude + --network-preset organoid
    ax_sp = tmp_path / "ax_ex.csv"
    ax_sp.write_text(
        "Time (s),Electrode,Amplitude (mV)\n"
        "1.0,A1_11,-0.05\n2.0,A1_11,-0.05\n1.0,A1_12,-0.05\n2.0,A1_12,-0.05\n29.0,A1_11,-0.05\n",
        encoding="utf-8",
    )
    ax_out = tmp_path / "ax_ex_out.csv"
    assert cli_main([
        "extract-spikes", "--axion-spikes", str(ax_sp), "--axion-exclude", "A1_12",
        "--window", "30", "--duration", "30", "--network", "--network-preset", "organoid",
        "--csv-out", str(ax_out),
    ]) == 0
    df_ax = pd.read_csv(ax_out)
    assert df_ax.loc[0, "n_active_ch"] == 1.0  # A1_12 cleanly excluded

    # 3. extract-spikes --nwb --zero-origin
    nwb_p = tmp_path / "cli_off.nwb"
    with h5py.File(nwb_p, "w") as f:
        u = f.create_group("units")
        u.create_dataset("spike_times", data=np.array([500.0, 510.0, 529.0]))
        u.create_dataset("spike_times_index", data=np.array([3], dtype=np.int64))
    nwb_out = tmp_path / "cli_nwb_out.csv"
    assert cli_main([
        "extract-spikes", "--nwb", str(nwb_p), "--zero-origin", "--window", "30", "--duration", "30",
        "--csv-out", str(nwb_out),
    ]) == 0
    assert pd.read_csv(nwb_out).loc[0, "n_active_ch"] == 1.0

    # 4. audit-cv with 2D --group and omitted --perm-unit prints informative stderr note
    rng = np.random.default_rng(12)
    cv_rows = []
    for p in range(6):
        for _ in range(3):
            cv_rows.append({"plate": f"P{p}", "chem": "DMSO", "y": "Ctrl", "f0": rng.normal(0.0, 0.5)})
        for c in range(2):
            cv_rows.append({"plate": f"P{p}", "chem": f"C{p}_{c}", "y": "Drug", "f0": rng.normal(3.0, 0.5)})
    cv_csv = tmp_path / "cv_2d.csv"
    pd.DataFrame(cv_rows).to_csv(cv_csv, index=False)
    capsys.readouterr()
    assert cli_main([
        "audit-cv", "--csv", str(cv_csv), "--features", "f0", "--label", "y",
        "--group", "plate", "chem", "--exempt", "DMSO", "--splits", "3", "--perms", "2",
    ]) == 0
    captured = capsys.readouterr()
    assert "--perm-unit not specified" in captured.err


def test_cortical_labs_cl1_adapter_metadata_and_cli(tmp_path: pathlib.Path):
    """Verify Cortical Labs CL1 HDF5, RecordingView duck-typing, metadata, and CLI paths."""
    sp_dt = np.dtype([("timestamp", "<u8"), ("channel", "<u1")])

    # 1. Relative-to-start v2 recording: leading silence (first spike at 2.0 s) must be preserved
    cl_rel = tmp_path / "cl1_rel.h5"
    with h5py.File(cl_rel, "w") as f:
        f.attrs["frames_per_second"] = 25000
        f.attrs["channel_count"] = 64
        f.attrs["duration_frames"] = 750_000  # 30.0 s
        f.attrs["chip_id"] = b"CL1-042"
        f.attrs["cell_batch_id"] = "batch_B"
        f.attrs["file_format"] = json.dumps({
            "version": 2,
            "stim_and_spike_timestamps_relative_to_start": True,
        })
        f.attrs["PYTABLES_FORMAT_VERSION"] = "2.1"
        f.create_dataset(
            "spikes",
            data=np.array(
                [
                    (50_000, 10),   # 2.0 s
                    (125_000, 10),  # 5.0 s
                    (75_000, 22),   # 3.0 s
                    (100_000, 0),   # excluded forbidden/ground channel
                ],
                dtype=sp_dt,
            ),
        )

    meta = load_cortical_labs_metadata(cl_rel)
    assert meta["chip_id"] == "CL1-042"
    assert meta["cell_batch_id"] == "batch_B"
    assert meta["frames_per_second"] == 25000
    assert meta["file_format"]["version"] == 2
    assert "PYTABLES_FORMAT_VERSION" not in meta

    sp_rel, dur_rel = spikes_from_cortical_labs_h5(cl_rel, exclude_channels=[0])
    assert np.isclose(dur_rel, 30.0)
    assert set(sp_rel.keys()) == {"10", "22"}
    assert np.allclose(sp_rel["10"], [2.0, 5.0])  # leading 2.0 s silence preserved
    assert np.allclose(sp_rel["22"], [3.0])

    # 2. Absolute uint64 clock timestamps + start_timestamp attr (exact int64 subtraction) + samples shape
    cl_abs = tmp_path / "cl1_abs.h5"
    t0 = 2_707_168_500
    with h5py.File(cl_abs, "w") as f:
        f.attrs["frames_per_second"] = 25000
        f.attrs["start_timestamp"] = t0
        f.attrs["file_format"] = b"{'version': 1, 'stim_and_spike_timestamps_relative_to_start': False}"
        f.create_dataset("samples", shape=(1_500_000, 64), dtype=np.int16)  # 60.0 s
        grp = f.create_group("data")
        grp.create_dataset(
            "spikes",
            data=np.array(
                [
                    (t0 + 25_000, 52),  # 1.0 s
                    (t0 + 50_000, 52),  # 2.0 s
                    (t0 + 25_500, 58),  # 1.02 s
                ],
                dtype=sp_dt,
            ),
        )

    sp_abs, dur_abs = spikes_from_cortical_labs_h5(cl_abs)
    assert np.isclose(dur_abs, 60.0)
    assert np.allclose(sp_abs["52"], [1.0, 2.0])
    assert np.allclose(sp_abs["58"], [1.02])

    # 3. Missing spikes dataset yields helpful KeyError
    cl_bad = tmp_path / "cl1_missing.h5"
    with h5py.File(cl_bad, "w") as f:
        f.create_dataset("samples", shape=(100, 64), dtype=np.int16)
    with pytest.raises(KeyError, match="spikes_from_cortical_labs_recording"):
        spikes_from_cortical_labs_h5(cl_bad)

    # 4. Duck-typed cl.RecordingView with Spike objects
    class _FakeSpike:
        def __init__(self, timestamp: int, channel: int):
            self.timestamp = timestamp
            self.channel = channel

    class _FakeRecordingView:
        attributes = {
            "frames_per_second": 25000,
            "file_format": {"version": "SDK", "stim_and_spike_timestamps_relative_to_start": True},
            "duration_seconds": 30.0,
        }
        spikes = [_FakeSpike(25_000, 12), _FakeSpike(75_000, 12), _FakeSpike(50_000, 15)]

    sp_rv, dur_rv = spikes_from_cortical_labs_recording(_FakeRecordingView())
    assert np.isclose(dur_rv, 30.0)
    assert np.allclose(sp_rv["12"], [1.0, 3.0])
    assert np.allclose(sp_rv["15"], [2.0])

    # 5. Real cl-sdk 1.0.1 regression fixture: PyTables protocol-0 pickled dicts +
    #    relative timestamps ALONGSIDE non-zero absolute start_timestamp + 75-float waveform column
    import collections.abc
    import pickle

    cl_real_fmt = tmp_path / "cl1_real_sdk_fmt.h5"
    sp_sdk_dt = np.dtype([("timestamp", "<i8"), ("channel", "u1"), ("samples", "<f4", (75,))])
    with h5py.File(cl_real_fmt, "w") as f:
        f.attrs["frames_per_second"] = np.int64(25000)
        f.attrs["channel_count"] = np.int64(64)
        f.attrs["start_timestamp"] = np.int64(23568)
        f.attrs["duration_frames"] = np.int64(62500)
        f.attrs["duration_seconds"] = np.float64(2.5)
        f.attrs["file_format"] = np.bytes_(
            pickle.dumps({"version": "SDK", "stim_and_spike_timestamps_relative_to_start": True}, protocol=0)
        )
        f.attrs["application"] = np.bytes_(
            pickle.dumps({"experiment": "parity", "dose_uM": 10.0}, protocol=0)
        )
        rows = np.zeros(3, dtype=sp_sdk_dt)
        rows["timestamp"] = [102, 25102, 62377]
        rows["channel"] = [37, 37, 9]
        f.create_dataset("spikes", data=rows)
        f.create_dataset("samples", shape=(62500, 64), dtype=np.int16)

    meta_sdk = load_cortical_labs_metadata(cl_real_fmt)
    assert meta_sdk["file_format"] == {"version": "SDK", "stim_and_spike_timestamps_relative_to_start": True}
    assert meta_sdk["application"] == {"experiment": "parity", "dose_uM": 10.0}

    sp_sdk, dur_sdk = spikes_from_cortical_labs_h5(cl_real_fmt)
    assert np.isclose(dur_sdk, 2.5)
    # Must NOT subtract start_timestamp=23568 when file_format says relative_to_start=True
    assert np.allclose(sp_sdk["37"], [102 / 25000.0, 25102 / 25000.0])
    assert np.allclose(sp_sdk["9"], [62377 / 25000.0])

    # Malicious pickle inside dict-prefixed payload must never execute
    from meavalidate.adapters import _decode_cl_attr_value

    class _Exploit:
        def __reduce__(self):
            return (eval, ("1/0",))

    assert isinstance(_decode_cl_attr_value(b"(dp0\n" + pickle.dumps(_Exploit(), protocol=0)), bytes)

    # Real cl.RecordingView uses AttributesView (Mapping, NOT dict) & PyTables Table (.col/.colnames)
    class _FakeAttrsMapping(collections.abc.Mapping):
        def __init__(self, data):
            self._data = data
        def __getitem__(self, k):
            return self._data[k]
        def __iter__(self):
            return iter(self._data)
        def __len__(self):
            return len(self._data)

    class _FakePyTablesTable:
        colnames = ["timestamp", "channel", "samples"]
        def col(self, name):
            return np.array([102, 25102, 62377], dtype=np.int64) if name == "timestamp" else np.array([37, 37, 9], dtype=np.uint8)

    class _FakeRealRecordingView:
        attributes = _FakeAttrsMapping({
            "frames_per_second": 25000,
            "start_timestamp": 23568,
            "duration_seconds": 2.5,
            "file_format": {"version": "SDK", "stim_and_spike_timestamps_relative_to_start": True},
        })
        spikes = _FakePyTablesTable()

    sp_rv2, dur_rv2 = spikes_from_cortical_labs_recording(_FakeRealRecordingView())
    assert np.isclose(dur_rv2, 2.5)
    assert np.array_equal(sp_rv2["37"], sp_sdk["37"])
    assert np.array_equal(sp_rv2["9"], sp_sdk["9"])

    # 6. CLI end-to-end extract-spikes --cortical-labs-h5
    out_csv = tmp_path / "cl1_features.csv"
    assert cli_main([
        "extract-spikes", "--cortical-labs-h5", str(cl_rel),
        "--cl-exclude", "0", "--window", "30", "--network",
        "--csv-out", str(out_csv),
    ]) == 0
    df_out = pd.read_csv(out_csv)
    assert len(df_out) == 1
    assert df_out.loc[0, "n_active_ch"] == 2.0

