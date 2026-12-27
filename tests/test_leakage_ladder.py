"""Unit and regression tests for Part 2: GroupedMEACV zero-overlap invariant, leakage proof,
9-feature spike-window extractor (including mean_burst_dur_sec), per-classifier permutation
nulls, exact discrete enumeration on small paired cultures, and cross-species transfer.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.stats as stats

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


def test_grouped_mea_cv_zero_group_overlap_and_validation():
    """GroupedMEACV must guarantee zero group overlap on group_kfold and leave_one_group_out."""
    n = 120
    X = np.random.default_rng(0).normal(size=(n, 4))
    groups = np.repeat(np.arange(12), 10)
    y = np.repeat(np.array([0, 1] * 6), 10)

    for mode in ("group_kfold", "leave_one_group_out"):
        cv = GroupedMEACV(mode=mode, n_splits=4, random_state=42)
        seen_test = set()
        for tr, te in cv.split(X, y, groups):
            assert set(groups[tr]).isdisjoint(set(groups[te]))
            seen_test.update(te.tolist())
        assert len(seen_test) == n

    with pytest.raises(ValueError, match="Unsupported mode"):
        GroupedMEACV(mode="invalid_mode")

    with pytest.raises(ValueError, match="groups must be provided"):
        list(GroupedMEACV(mode="group_kfold").split(X, y, groups=None))


def test_window_split_leaks_pure_well_noise_while_well_split_stays_chance():
    """Synthetic proof of the leakage ladder + per-classifier permutation null on RF."""
    rng = np.random.default_rng(2026)
    rows = []
    for w in range(40):
        label = "Drug" if w < 20 else "Control"
        well_offset = rng.normal(0, 3.0, size=6)
        for _ in range(10):
            feats = well_offset + rng.normal(0, 0.3, size=6)
            row = {"well": f"W{w}", "label": label}
            for j, val in enumerate(feats):
                row[f"f{j}"] = val
            rows.append(row)
    df = pd.DataFrame(rows)
    fcols = [f"f{j}" for j in range(6)]

    r_leaky = evaluate_cv_rung(
        df, fcols, "label", GroupedMEACV("random_leaky", n_splits=5),
        group_col=None, perm_unit_col="well", n_permutations=6, clf_names=["RandomForest"],
    )
    r_clean = evaluate_cv_rung(
        df, fcols, "label", GroupedMEACV("group_kfold", n_splits=5),
        group_col="well", perm_unit_col="well", n_permutations=6, clf_names=["RandomForest"],
    )
    assert r_leaky.loc[0, "oof_auroc"] > 0.95
    # RF's OWN permutation null under random_leaky must also memorize well identity (>0.90)!
    assert r_leaky.loc[0, "perm_auroc_mean"] > 0.90
    assert r_clean.loc[0, "oof_auroc"] < 0.65
    assert 0.30 < r_clean.loc[0, "perm_auroc_mean"] < 0.70


def test_exact_discrete_enumeration_on_small_paired_cultures():
    """When <=6 paired binary cultures exist (like Lonardoni BIC=4 or APV=2), evaluate_cv_rung
    must perform exact 2^U enumeration for ALL selected classifiers without warnings.
    """
    rng = np.random.default_rng(7)
    rows = []
    for c, shift in enumerate([-8.0, 0.0, 8.0]):
        for cond, eff in [("basal", 0.0), ("drug", 2.0)]:
            for _ in range(8):
                rows.append({
                    "culture": f"d{c}",
                    "condition": cond,
                    "f0": shift + eff + rng.normal(0, 0.10),
                    "f1": shift * 0.5 + eff * 0.5 + rng.normal(0, 0.10),
                })
    df = pd.DataFrame(rows)
    res = evaluate_cv_rung(
        df, ["f0", "f1"], "condition",
        GroupedMEACV("leave_one_group_out"),
        group_col="culture", perm_unit_col="culture", n_permutations=50,
    )
    assert len(res) == 3  # LogReg_L2, RandomForest, SVM_RBF
    assert (res["perm_mode"] == "exact_2^3").all()
    assert (res["n_perm_eval"] == 8).all()
    assert res["perm_auroc_mean"].notna().all()
    assert res["perm_fold_p_value"].notna().all()
    # Within-culture ranking (fold_auroc_mean) must be ~1.0 even while huge culture shift degrades OOF!
    lr_row = res.loc[res["classifier"] == "LogReg_L2"].iloc[0]
    assert lr_row["fold_auroc_mean"] > 0.98
    assert lr_row["oof_auroc"] < 0.85


def test_cross_species_transfer_all_classifiers_and_permutations():
    """Verify evaluate_cross_species_transfer runs permutations for all 3 classifiers cleanly."""
    rng = np.random.default_rng(123)
    def make_species(n_per_class: int, offset: float) -> pd.DataFrame:
        rows = []
        for cls_i, label in enumerate(["A", "B", "C"]):
            for _ in range(n_per_class):
                rows.append({
                    "label": label,
                    "f0": offset + cls_i * 2.5 + rng.normal(0, 0.5),
                    "f1": rng.normal(0, 1.0),
                })
        return pd.DataFrame(rows)

    tr = make_species(6, offset=0.0)
    te = make_species(5, offset=0.0)
    res = evaluate_cross_species_transfer(
        tr, te, ["f0", "f1"], "label",
        dataset_name="synth", task_name="3class", rung_name="Rung5",
        n_permutations=15, seed=42,
    )
    assert len(res) == 3
    assert (res["oof_auroc"] > 0.90).all()
    assert (res["n_perm_eval"] == 15).all()
    assert (res["perm_p_value"] <= 0.15).all()


def test_spike_window_extractor_burst_vs_tonic_and_duration():
    """Verify 9-feature spike-window extractor distinguishes tonic vs bursting and measures burst dur."""
    tonic = {f"c{i}": np.arange(0.1 + 0.02 * i, 60.0, 0.5) for i in range(4)}
    df_t = extract_window_features_from_unit(tonic, duration_sec=60.0, window_sec=30.0, n_total_channels=16)
    assert len(df_t) == 2
    assert list(df_t.columns) == ["window_idx"] + WINDOW_FEATURE_NAMES
    assert df_t["burst_rate_per_min"].mean() == 0.0
    assert df_t["mean_burst_dur_sec"].mean() == 0.0
    assert df_t["frac_spikes_in_burst"].mean() == 0.0
    # mfr_all_hz must use n_total_channels=16, while mfr_active_hz uses active=4 (4x higher)
    assert np.isclose(df_t["mfr_active_hz"].mean() / df_t["mfr_all_hz"].mean(), 4.0, rtol=1e-6)

    # Bursting: synchronized 8-spike bursts (20 ms ISI -> exact duration 7 * 0.020 = 0.140 s)
    burst_times = np.concatenate([t + np.arange(8) * 0.020 for t in np.arange(1.0, 58.0, 3.0)])
    bursty = {f"c{i}": burst_times + 0.001 * i for i in range(4)}
    df_b = extract_window_features_from_unit(bursty, duration_sec=60.0, window_sec=30.0)
    assert df_b["burst_rate_per_min"].mean() > 15.0
    assert np.isclose(df_b["mean_burst_dur_sec"].mean(), 0.140, atol=1e-4)
    assert df_b["frac_spikes_in_burst"].mean() > 0.95
    assert df_b["mean_pair_corr_100ms"].mean() > 0.90


def test_adjust_pvalues_bh_holm_exact_vs_scipy():
    """Verify BH-FDR q-values match scipy.stats.false_discovery_control and Holm is exact."""
    p = np.array([0.001, 0.04, 0.03, 0.20, np.nan, 0.009])
    q_bh, p_holm = adjust_pvalues_bh_holm(p)
    assert np.isnan(q_bh[4]) and np.isnan(p_holm[4])
    valid = np.isfinite(p)
    q_ref = stats.false_discovery_control(p[valid], method="bh")
    assert np.allclose(q_bh[valid], q_ref, atol=1e-12)
    # Exact manual Holm check for m=5: sorted [0.001*5, 0.009*4, 0.03*3, 0.04*2, 0.20*1] -> [0.005, 0.036, 0.09, 0.09, 0.20]
    expected_holm = np.array([0.005, 0.090, 0.090, 0.200, np.nan, 0.036])
    assert np.allclose(p_holm[valid], expected_holm[valid], atol=1e-12)


def test_extract_lfp_window_features_band_localization_and_60hz_notch():
    """Verify LFP Welch PSD extractor localizes bands cleanly and rejects 60 Hz AC line noise."""
    fs = 1000.0
    t = np.arange(0, 60.0, 1.0 / fs)
    rng = np.random.default_rng(11)
    # 4 channels with pure 10 Hz alpha tone + tiny white noise, vs same + massive 60 Hz hum
    base = np.sin(2.0 * np.pi * 10.0 * t)[None, :] + 0.05 * rng.normal(size=(4, len(t)))
    with_60hz = base + 50.0 * np.sin(2.0 * np.pi * 60.0 * t)[None, :]

    df_clean = extract_lfp_window_features(base, fs_hz=fs, window_sec=30.0)
    df_hum = extract_lfp_window_features(with_60hz, fs_hz=fs, window_sec=30.0)
    assert len(df_clean) == 2
    assert list(df_clean.columns) == ["window_idx"] + LFP_FEATURE_NAMES
    # Alpha power must dominate delta and beta by >1.5 orders of magnitude (>1.5 log10 units)
    assert df_clean["lfp_log_alpha_8_13hz"].mean() > df_clean["lfp_log_delta_1_4hz"].mean() + 1.5
    assert df_clean["lfp_log_alpha_8_13hz"].mean() > df_clean["lfp_log_beta_13_30hz"].mean() + 1.5
    # 60 Hz power-line notch must reject the massive 50x 60 Hz sinusoid from low-gamma (30–80 Hz)
    assert abs(df_clean["lfp_log_low_gamma_30_80hz"].mean() - df_hum["lfp_log_low_gamma_30_80hz"].mean()) < 0.05
