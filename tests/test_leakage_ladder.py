"""Unit and regression tests for Part 2: GroupedMEACV zero-overlap invariant, leakage proof,
9-feature spike-window extractor (including mean_burst_dur_sec), per-classifier permutation
nulls, exact discrete enumeration on small paired cultures, and cross-species transfer.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.stats as stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from meavalidate.leakage_ladder import (
    EXTENDED_WINDOW_FEATURE_NAMES,
    LFP_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    GroupedMEACV,
    adjust_pvalues_bh_holm,
    compute_sttc,
    detect_bursts_log_isi,
    detect_bursts_max_interval,
    detect_network_bursts,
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

    # Respect caller budget when n_permutations < 2^U (e.g. --perms 5 on 6 plates must NOT expand to 64!)
    rows6 = []
    for c in range(6):
        for cond, eff in [("basal", 0.0), ("drug", 2.0)]:
            for _ in range(4):
                rows6.append({"culture": f"d{c}", "condition": cond, "f0": eff + rng.normal(0, 0.2), "f1": eff + rng.normal(0, 0.2)})
    res6 = evaluate_cv_rung(
        pd.DataFrame(rows6), ["f0", "f1"], "condition",
        GroupedMEACV("group_kfold", n_splits=3),
        group_col="culture", perm_unit_col="culture", n_permutations=5,
    )
    assert (res6["perm_mode"] == "monte_carlo_paired").all()
    assert (res6["n_perm_eval"] == 5).all()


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


def test_grouped_mea_cv_sklearn_native_and_crossed_multiaxis_holdout():
    """GroupedMEACV must work natively inside sklearn cross_val_score & GridSearchCV and
    enforce strict zero overlap simultaneously across 2D crossed grouping axes (e.g. chem + plate).
    """
    rng = np.random.default_rng(19)
    rows = []
    # 12 chemicals tested across 12 partially overlapping plates (each chemical on 2 adjacent plates)
    for c in range(12):
        lbl = int(c % 2)
        for off in range(2):
            pl = (c + off) % 12
            for _ in range(4):
                rows.append({
                    "chem": f"C{c}",
                    "plate": f"P{pl}",
                    "y": lbl,
                    "f0": lbl * 2.0 + rng.normal(0, 0.8),
                    "f1": rng.normal(),
                })
    df = pd.DataFrame(rows)
    X = df[["f0", "f1"]].to_numpy()
    y = df["y"].to_numpy()
    g1 = df["chem"].to_numpy()
    g2 = df[["chem", "plate"]].to_numpy()

    cv = GroupedMEACV("group_kfold", n_splits=4, random_state=42)
    assert cv.get_n_splits(X, y, g1) == 4
    scores = cross_val_score(LogisticRegression(), X, y, cv=cv, groups=g1)
    assert len(scores) == 4
    assert np.mean(scores) > 0.70

    gs = GridSearchCV(RandomForestClassifier(n_estimators=20, random_state=42), {"max_depth": [2, 5]}, cv=cv)
    gs.fit(X, y, groups=g1)
    assert gs.best_params_["max_depth"] in (2, 5)

    # Crossed 2D holdout: BOTH chem and plate must have ZERO train/test overlap on every fold!
    n_folds = 0
    for tr, te in cv.split(X, y, g2):
        n_folds += 1
        assert set(g2[tr, 0]).isdisjoint(set(g2[te, 0]))
        assert set(g2[tr, 1]).isdisjoint(set(g2[te, 1]))
        assert len(tr) > 0 and len(te) > 0
    assert n_folds == 4


def test_custom_estimators_and_nested_group_cv():
    """Verify custom user estimators/pipelines and leakage-free nested Group-CV in evaluate_cv_rung."""
    rng = np.random.default_rng(55)
    rows = []
    for g in range(16):
        lbl = "Pos" if g % 2 == 0 else "Neg"
        for _ in range(5):
            rows.append({
                "grp": f"G{g}",
                "lbl": lbl,
                "f0": (2.5 if lbl == "Pos" else -2.5) + rng.normal(),
                "f1": rng.normal(),
            })
    df = pd.DataFrame(rows)
    custom = {
        "CustomPipe": Pipeline([("sc", StandardScaler()), ("rf", RandomForestClassifier(n_estimators=20, random_state=42))]),
        "RawLR": LogisticRegression(max_iter=1000),
    }
    res = evaluate_cv_rung(
        df, ["f0", "f1"], "lbl",
        GroupedMEACV("group_kfold", n_splits=4, random_state=42),
        group_col="grp", perm_unit_col="grp", n_permutations=5,
        estimators=custom,
        inner_param_grids={"CustomPipe": {"rf__max_depth": [2, 5]}},
    )
    assert set(res["classifier"]) == {"CustomPipe", "RawLR"}
    assert (res["oof_auroc"] > 0.90).all()


def test_sttc_max_interval_log_isi_and_network_bursts():
    """Verify exact Cutts & Eglen (2014) STTC, MaxInterval, Pasquale Log-ISI, and Network Burst detection."""
    # Exact STTC properties
    t_a = np.arange(0.5, 29.5, 0.5)
    assert np.isclose(compute_sttc(t_a, t_a, 0.0, 30.0, dt=0.050), 1.0, atol=1e-12)
    assert np.isclose(
        compute_sttc(t_a, t_a + 0.010, 0.0, 30.0, dt=0.050),
        compute_sttc(t_a + 0.010, t_a, 0.0, 30.0, dt=0.050),
        atol=1e-12,
    )
    assert np.isnan(compute_sttc(np.array([]), t_a, 0.0, 30.0))

    # Independent Poisson spike trains -> STTC near 0 regardless of firing rate
    rng = np.random.default_rng(99)
    p1 = np.sort(rng.uniform(0.0, 600.0, size=600))
    p2 = np.sort(rng.uniform(0.0, 600.0, size=3000))
    sttc_indep = compute_sttc(p1, p2, 0.0, 600.0, dt=0.050)
    assert abs(sttc_indep) < 0.08

    # Bimodal bursting train: 8-spike bursts (20 ms ISI) every 3.0 s across 6 synchronized channels
    burst_t = np.concatenate([t0 + np.arange(8) * 0.020 for t0 in np.arange(1.0, 58.0, 3.0)])
    nb_mi, nbs_mi, durs_mi = detect_bursts_max_interval(burst_t)
    nb_li, nbs_li, durs_li = detect_bursts_log_isi(burst_t)
    assert nb_mi == 19 and nbs_mi == 19 * 8
    assert nb_li == 19 and nbs_li == 19 * 8
    assert np.isclose(durs_mi.mean(), 0.140, atol=1e-4)

    sync_ch = {f"c{i}": burst_t + 0.002 * i for i in range(6)}
    n_nb, n_nb_sp, nb_durs, nb_ibis = detect_network_bursts(sync_ch, 0.0, 60.0)
    assert n_nb == 19
    assert n_nb_sp == 19 * 8 * 6
    assert np.isclose(nb_ibis.mean(), 3.0, atol=1e-2)

    # Asynchronous channels (non-overlapping bursts staggered by 0.5 s) -> 0 network bursts
    async_ch = {f"c{i}": burst_t + 0.45 * i for i in range(6)}
    n_nb_async, _, _, _ = detect_network_bursts(async_ch, 0.0, 60.0, min_channels=3)
    assert n_nb_async == 0

    # Extended 15-feature window extraction (incl. AIMS #NU01 mean_spikes_per_net_burst)
    df_ext = extract_window_features_from_unit(
        sync_ch, duration_sec=60.0, window_sec=30.0,
        burst_method="log_isi", include_network_features=True,
    )
    assert list(df_ext.columns) == ["window_idx"] + EXTENDED_WINDOW_FEATURE_NAMES
    assert df_ext["mean_pair_sttc_50ms"].mean() > 0.98
    assert df_ext["net_burst_rate_per_min"].mean() > 15.0
    assert np.isclose(df_ext["mean_spikes_per_net_burst"].mean(), 6.0 * 8.0, atol=1e-6)
    assert df_ext["frac_spikes_in_net_burst"].mean() > 0.95

    # AIMS #NU01 active-electrode threshold (5 spikes/min = 5/60 Hz): sub-threshold 1-spike/30s
    # channels (2 spikes/min) must be excluded from n_active_ch, mfr_active_hz, and burst_rate_per_min.
    mixed_ch = dict(sync_ch)
    for k_low in range(4):
        mixed_ch[f"low_{k_low}"] = np.array([5.0, 35.0])  # 1 spike per 30 s window = 2 spikes/min < 5/min
    df_any = extract_window_features_from_unit(mixed_ch, duration_sec=60.0, window_sec=30.0, n_total_channels=16)
    df_aims = extract_window_features_from_unit(
        mixed_ch, duration_sec=60.0, window_sec=30.0, n_total_channels=16, min_active_rate_hz=5.0 / 60.0
    )
    assert (df_any["n_active_ch"] == 10.0).all()
    assert (df_aims["n_active_ch"] == 6.0).all()
    assert np.allclose(df_any["mfr_all_hz"], df_aims["mfr_all_hz"])
    assert (df_aims["mfr_active_hz"] > df_any["mfr_active_hz"]).all()
    assert (df_aims["burst_rate_per_min"] > df_any["burst_rate_per_min"]).all()


def test_network_bursts_envelope_zero_false_positives_on_poisson_and_sttc_top_active_sorting():
    """Regression tests for P0.1 (scale-invariant envelope network bursts reject asynchronous
    16ch/64ch Poisson firing) and P0.4 (STTC selects top-32 most active channels on 48/64ch arrays).
    """
    rng = np.random.default_rng(42)
    # P0.1: Independent asynchronous Poisson firing on 16ch/64ch/256ch across rates must produce ~0 network bursts
    for n_ch, rate in [(16, 0.5), (16, 3.0), (16, 5.0), (64, 1.0), (64, 2.0), (256, 1.0)]:
        async_poiss = {
            f"ch{i:03d}": np.sort(rng.uniform(0.0, 30.0, size=rng.poisson(30.0 * rate)))
            for i in range(n_ch)
        }
        n_nb, n_nb_sp, _, _ = detect_network_bursts(
            async_poiss, 0.0, 30.0, n_total_channels=n_ch, method="envelope"
        )
        tot_sp = sum(len(v) for v in async_poiss.values())
        assert n_nb <= 1 and (n_nb_sp / max(tot_sp, 1)) < 0.05

    # High-duty-cycle sustained epileptiform bursts (60% & 75% duty cycle, with and without tonic background)
    # must NOT collapse to 0 detections when the median envelope enters the burst plateau!
    for dur_b, period, bg_rate in [(1.2, 2.0, 0.0), (1.5, 2.0, 0.0), (1.2, 2.0, 1.0)]:
        starts = np.arange(0.5, 28.0, period)
        burst_t = np.concatenate([s + np.arange(0.0, dur_b, 0.015) for s in starts])
        sync_ch = {}
        for i in range(16):
            bg_t = rng.uniform(0.0, 30.0, size=rng.poisson(30.0 * bg_rate)) if bg_rate > 0 else np.empty(0)
            sync_ch[f"c{i:02d}"] = np.sort(np.concatenate([burst_t + 0.002 * (i % 4), bg_t]))
        n_nb_ep, n_sp_ep, _, _ = detect_network_bursts(sync_ch, 0.0, 30.0, n_total_channels=16, method="envelope")
        assert n_nb_ep == len(starts), f"Failed high duty cycle {dur_b}/{period} bg={bg_rate}: got {n_nb_ep} vs {len(starts)}"
        assert n_sp_ep >= 0.85 * (len(burst_t) * 16)

    # Legacy fixed-ISI mode warns on high pooled firing rate
    with pytest.warns(UserWarning, match="pooled firing rate"):
        detect_network_bursts(async_poiss, 0.0, 30.0, method="isi")

    # P0.4: 48-ch well with 32 low-rate async channels (ch00..ch31) + 16 loud sync channels (ch32..ch47)
    # Activity sorting must prioritize ch32..ch47 inside the top-32 STTC subset!
    ch_dict = {}
    for i in range(32):
        ch_dict[f"ch{i:02d}"] = np.array([1.0 + 0.3 * i, 15.0 + 0.2 * i])
    burst_t = np.concatenate([t0 + np.arange(8) * 0.020 for t0 in np.arange(1.0, 28.0, 3.0)])
    for i in range(32, 48):
        ch_dict[f"ch{i:02d}"] = burst_t + 0.001 * (i - 32)
    wdf48 = extract_window_features_from_unit(
        ch_dict, duration_sec=30.0, window_sec=30.0, n_total_channels=48, include_network_features=True
    )
    # Top 32 channels include all 16 synchronized channels (16*15/2 = 120 pairs with STTC ~1.0 out of 496)
    assert wdf48["mean_pair_sttc_50ms"].iloc[0] > 0.20


def test_crossed_cv_exempt_shared_controls_and_zero_leakage_nested_scaling():
    """Regression tests for P1.1 (GroupedMEACV 2D crossed holdout preserves shared DMSO controls
    when exempt_secondary_values=['DMSO'] and errors clearly when omitted) and P1.2 (nested
    Group-CV wraps raw estimators in an inside-fold scaling pipeline).
    """
    rng = np.random.default_rng(7)
    rows = []
    for p in range(10):
        for _ in range(4):
            rows.append({"plate": f"P{p}", "chem": "DMSO", "y": 0, "f0": rng.normal(0, 1.0), "f1": rng.normal()})
        for c in range(2):
            rows.append({"plate": f"P{p}", "chem": f"C{p * 2 + c}", "y": 1, "f0": rng.normal(3.0, 1.0), "f1": rng.normal()})
    df = pd.DataFrame(rows)
    X = df[["f0", "f1"]].to_numpy()
    y = df["y"].to_numpy()
    g2 = df[["plate", "chem"]].to_numpy()

    # Without exempt_secondary_values, pruning DMSO collapses training labels -> clear RuntimeError
    cv_strict = GroupedMEACV("group_kfold", n_splits=5, random_state=42)
    with pytest.raises(RuntimeError, match="exempt_secondary_values"):
        list(cv_strict.split(X, y, g2))

    # With exempt_secondary_values=['DMSO'], DMSO stays in train while all test chemicals have 0 overlap!
    cv_ok = GroupedMEACV("group_kfold", n_splits=5, random_state=42, exempt_secondary_values=["DMSO"])
    for tr, te in cv_ok.split(X, y, g2):
        assert set(y[tr]) == {0, 1}
        assert set(g2[tr, 0]).isdisjoint(set(g2[te, 0]))
        tr_chems = set(g2[tr, 1]) - {"DMSO"}
        te_chems = set(g2[te, 1]) - {"DMSO"}
        assert tr_chems.isdisjoint(te_chems)

    # P1.2: Nested Group-CV on a non-Pipeline estimator with NaN values (verifies inside-fold imputation/scaling!)
    df_nan = df.copy()
    df_nan.loc[0, "f0"] = np.nan
    res_nested = evaluate_cv_rung(
        df_nan, ["f0", "f1"], "y", cv_ok,
        group_col=["plate", "chem"], perm_unit_col="plate", n_permutations=4,
        estimators={"RawRF": RandomForestClassifier(n_estimators=20, random_state=42)},
        inner_param_grids={"RawRF": {"max_depth": [2, 5]}},
    )
    assert res_nested.loc[0, "oof_auroc"] > 0.90
    assert np.isclose(res_nested.loc[0, "train_retained_frac_mean"], 1.0)


def test_crossed_cv_pruning_diagnostics_and_all_nan_fold_feature_no_warning():
    """Verify:
    1. 2D crossed holdouts expose exact train_retained_frac_mean/min in evaluate_cv_rung
       and last_split_retained_fracs_ on GroupedMEACV (never hiding silent training-set shrinkage).
    2. All-NaN feature inside a fold (e.g., net_burst_ibi_cv in silenced-network folds) runs
       with zero sklearn SimpleImputer warnings and preserves feature count (keep_empty_features=True).
    """
    import warnings

    rng = np.random.default_rng(31)
    # Partially crossed 8 chemicals across 8 plates (each chem on 2 plates -> non-trivial pruning)
    rows = []
    for c in range(8):
        lbl = int(c % 2)
        for off in range(2):
            pl = (c + off) % 8
            for _ in range(3):
                rows.append({
                    "plate": f"P{pl}",
                    "chem": f"C{c}",
                    "y": lbl,
                    "f0": lbl * 2.0 + rng.normal(0, 0.6),
                    "f1": np.nan if pl < 7 else rng.normal(),  # all-NaN in folds where P7 is held out!
                })
    df = pd.DataFrame(rows)
    cv = GroupedMEACV("group_kfold", n_splits=4, random_state=42)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = evaluate_cv_rung(
            df, ["f0", "f1"], "y", cv,
            group_col=["plate", "chem"], perm_unit_col="chem", n_permutations=0,
        )
    imputer_warns = [w for w in caught if "Skipping features" in str(w.message)]
    assert imputer_warns == [], f"Unexpected SimpleImputer empty-feature warnings: {imputer_warns}"
    assert len(cv.last_split_retained_fracs_) == 4
    assert all(0.0 < f < 1.0 for f in cv.last_split_retained_fracs_)
    assert 0.0 < float(res["train_retained_frac_mean"].iloc[0]) < 1.0
    assert float(res["train_retained_frac_min"].iloc[0]) <= float(res["train_retained_frac_mean"].iloc[0])


def test_adaptive_calibrated_svc_uses_group_aware_calibration():
    """Verify _AdaptiveCalibratedRBFSVC uses group-aware internal StratifiedGroupKFold when groups
    are provided (preventing within-well Platt calibration leakage on grouped MEA windows).
    """
    from meavalidate.leakage_ladder import _AdaptiveCalibratedRBFSVC

    rng = np.random.default_rng(123)
    rows = []
    for w in range(18):
        lbl = w % 2
        offset = rng.normal(lbl * 2.0, 0.8, size=3)
        for _ in range(6):
            rows.append((offset + rng.normal(0, 0.2, size=3), lbl, f"W{w}"))
    X = np.vstack([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    g = np.array([r[2] for r in rows])

    svc = _AdaptiveCalibratedRBFSVC(C=1.0, random_state=42)
    svc.fit(X, y, groups=g)
    assert svc._is_calibrated is True
    assert svc._calibration_grouped is True
    probs = svc.predict_proba(X)
    assert probs.shape == (len(X), 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_log_isi_detects_jittered_bimodal_bursts_where_peak1_exceeds_peak2():
    """Regression test: Pasquale Log-ISI must find true local inter-burst maxima even when
    Peak 1's right shoulder exceeds Peak 2 (bursting neurons have many intra-burst ISIs per IBI).
    """
    from meavalidate.leakage_ladder import _detect_bursts_isi

    # 70 ms jittered intra-burst ISIs (10 spikes/burst) vs 2.5 s inter-burst ISIs:
    # ~30% of intra-burst ISIs exceed 100 ms, so adaptive Log-ISI (valley ~200-250 ms) must
    # recover substantially more burst spikes than fixed 100 ms ISI without silently falling back.
    n_improved = 0
    for seed_i in range(10):
        rng = np.random.default_rng(2000 + seed_i)
        t_cur = 0.5
        ts = []
        for _ in range(60):
            for k in range(10):
                ts.append(t_cur)
                if k < 9:
                    t_cur += rng.lognormal(np.log(0.070), 0.45)
            t_cur += rng.lognormal(np.log(2.5), 0.20)
        ts_arr = np.asarray(ts, dtype=np.float64)
        nb_li, nbs_li, _ = detect_bursts_log_isi(ts_arr)
        nb_fix, nbs_fix, _ = _detect_bursts_isi(ts_arr, max_isi=0.100, min_spikes=5)
        assert nb_li >= 50
        assert nbs_li > 0.85 * len(ts_arr)
        if nbs_li > nbs_fix + 50:
            n_improved += 1
    assert n_improved == 10

    # Unimodal tonic Poisson spike train (2 Hz -> mean ISI 500 ms) must not yield spurious bursts
    rng_p = np.random.default_rng(77)
    poiss = np.cumsum(rng_p.exponential(0.5, size=400))
    nb_p, _, _ = detect_bursts_log_isi(poiss)
    assert nb_p <= 2


def test_grouped_mea_cv_continuous_targets_and_multiclass_unit_permutation():
    """Verify GroupedMEACV supports continuous regression targets in both random_leaky and
    group_kfold modes, and multi-class paired unit permutations keep (unit, class) blocks intact.
    """
    from meavalidate.leakage_ladder import _generate_unit_permutations

    rng = np.random.default_rng(17)
    X = rng.normal(size=(40, 3))
    y_cont = rng.normal(size=40)
    g = np.repeat(np.arange(8), 5)

    for mode in ("random_leaky", "group_kfold"):
        cv = GroupedMEACV(mode=mode, n_splits=4, random_state=42)
        with pytest.warns(UserWarning) if mode == "group_kfold" else _nullcontext():
            splits = list(cv.split(X, y_cont, g if mode == "group_kfold" else None))
        assert len(splits) == 4
        if mode == "group_kfold":
            for tr, te in splits:
                assert set(g[tr]).isdisjoint(set(g[te]))

    # Multi-class paired unit: 3 plates x 4 drugs x 5 repeated windows per (plate, drug)
    y_mc = np.tile(np.repeat([0, 1, 2, 3], 5), 3)
    inv_idx = np.repeat([0, 1, 2], 20)
    perms, mode_s = _generate_unit_permutations(y_mc, inv_idx, n_units=3, unit_pure=False, n_permutations=10, seed=42)
    assert mode_s == "monte_carlo_paired"
    assert len(perms) == 10
    for y_p in perms:
        # Every 5-window block belonging to one (plate, drug) must stay constant (bijective relabeling!)
        for blk_start in range(0, len(y_p), 5):
            assert len(np.unique(y_p[blk_start : blk_start + 5])) == 1


def test_grouped_mea_cv_and_evaluate_cv_rung_reject_missing_groups():
    """Missing (NaN/None) group IDs must raise a clear ValueError rather than crashing with
    TypeError or silently merging missing rows into a single 'nan' group.
    """
    X = np.arange(20.0).reshape(10, 2)
    y = np.array([0, 1] * 5)
    g_none = np.array(["G0", "G0", None, "G1", "G1", "G2", "G2", "G3", "G3", "G4"], dtype=object)
    g_nan_2d = np.column_stack([
        np.array(["P0", "P0", "P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"], dtype=object),
        np.array(["C0", np.nan, "C1", "C1", "C2", "C2", "C3", "C3", "C4", "C4"], dtype=object),
    ])

    cv = GroupedMEACV("group_kfold", n_splits=3)
    with pytest.raises(ValueError, match="missing"):
        list(cv.split(X, y, g_none))
    with pytest.raises(ValueError, match="missing"):
        list(cv.split(X, y, g_nan_2d))

    df = pd.DataFrame({
        "f0": X[:, 0],
        "f1": X[:, 1],
        "lbl": y,
        "plate": ["P0", "P0", None, "P1", "P1", "P2", "P2", "P3", "P3", "P4"],
        "well": [f"W{i}" for i in range(10)],
    })
    with pytest.raises(ValueError, match="missing"):
        evaluate_cv_rung(
            df, ["f0", "f1"], "lbl", cv,
            group_col="plate", perm_unit_col="well", n_permutations=0,
        )
    with pytest.raises(ValueError, match="missing"):
        evaluate_cv_rung(
            df, ["f0", "f1"], "lbl", GroupedMEACV("random_leaky", n_splits=2),
            group_col=None, perm_unit_col="plate", n_permutations=0,
        )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def test_extract_window_features_nonzero_t_start_parity_and_validation():
    """Verify t_start > 0 shifts extraction windows to [t_start, t_start + duration_sec) with
    exact 15-feature parity vs zero-origin spike trains (no empty leading windows).
    """
    burst_t = np.concatenate([t0 + np.arange(8) * 0.020 for t0 in np.arange(1.0, 58.0, 3.0)])
    ch0 = {f"c{i}": burst_t + 0.002 * i for i in range(6)}
    offset = 300.0
    ch_shifted = {k: v + offset for k, v in ch0.items()}

    df0 = extract_window_features_from_unit(
        ch0, duration_sec=60.0, window_sec=30.0, n_total_channels=16,
        burst_method="log_isi", include_network_features=True,
    )
    df_sh = extract_window_features_from_unit(
        ch_shifted, duration_sec=60.0, window_sec=30.0, n_total_channels=16,
        burst_method="log_isi", include_network_features=True, t_start=offset,
    )
    assert len(df_sh) == len(df0) == 2
    for col in EXTENDED_WINDOW_FEATURE_NAMES:
        assert np.allclose(df0[col].to_numpy(float), df_sh[col].to_numpy(float), rtol=1e-10, atol=1e-10, equal_nan=True), (
            f"Mismatch on column {col}"
        )

    with pytest.raises(ValueError, match="t_start"):
        extract_window_features_from_unit(ch0, duration_sec=60.0, t_start=float("nan"))
    with pytest.raises(ValueError, match="window_sec"):
        extract_window_features_from_unit(ch0, duration_sec=60.0, window_sec=0.0)


def test_log_isi_min_core_spikes_strict_pasquale_and_trapezoid_compat():
    """Verify detect_bursts_log_isi(min_core_spikes=5) enforces strict Pasquale (2010) 5-spike
    core burst initiation and _trapezoid matches scipy.integrate.trapezoid identically.
    """
    import scipy.integrate as integrate
    from meavalidate.leakage_ladder import _trapezoid

    # Pure 5-spike bursts (15 ms ISI) separated by 2.0 s -> detected by both min_core_spikes=2 and 5
    five_spike = np.concatenate([t0 + np.arange(5) * 0.015 for t0 in np.arange(1.0, 50.0, 2.0)])
    nb2, nbs2, _ = detect_bursts_log_isi(five_spike, min_core_spikes=2)
    nb5, nbs5, _ = detect_bursts_log_isi(five_spike, min_core_spikes=5)
    assert nb5 == nb2 == 25 and nbs5 == nbs2 == 125

    # Doublet-extended bursts: 2 fast spikes (10 ms) + 4 medium spikes (180 ms) every 3.0 s.
    # Under min_core_spikes=5, the 10 ms core only has 2 spikes (< 5) so no burst is initiated.
    doublet_ext = np.concatenate([
        t0 + np.array([0.0, 0.010, 0.190, 0.370, 0.550, 0.730]) for t0 in np.arange(1.0, 55.0, 3.0)
    ])
    nb_strict, _, _ = detect_bursts_log_isi(doublet_ext, min_core_spikes=5)
    assert nb_strict == 0

    x = np.linspace(0.0, 10.0, 101)
    y = np.sin(x) ** 2 + 1.0
    assert np.isclose(_trapezoid(y, x), integrate.trapezoid(y, x), rtol=1e-12, atol=1e-12)


def test_unsorted_spike_trains_parity_across_all_detectors_and_extractor():
    """Verify unsorted spike-time inputs produce bit-identical bursts, network bursts, STTC,
    and 15-feature window tables as pre-sorted inputs.
    """
    from meavalidate.leakage_ladder import _detect_bursts_isi

    rng = np.random.default_rng(20261229)
    burst_t = np.concatenate([t0 + np.arange(8) * 0.020 for t0 in np.arange(1.0, 58.0, 3.0)])
    sorted_ch = {f"c{i}": burst_t + 0.002 * i for i in range(6)}
    shuffled_ch = {k: v[rng.permutation(len(v))] for k, v in sorted_ch.items()}

    for fn in (_detect_bursts_isi, detect_bursts_max_interval, detect_bursts_log_isi):
        nb1, nbs1, d1 = fn(sorted_ch["c0"])
        nb2, nbs2, d2 = fn(shuffled_ch["c0"])
        assert nb1 == nb2 and nbs1 == nbs2 and np.allclose(d1, d2)

    assert np.isclose(
        compute_sttc(sorted_ch["c0"], sorted_ch["c1"], 0.0, 60.0),
        compute_sttc(shuffled_ch["c0"], shuffled_ch["c1"], 0.0, 60.0),
        atol=1e-12,
    )
    nb_s, nbs_s, d_s, ibi_s = detect_network_bursts(sorted_ch, 0.0, 60.0)
    nb_u, nbs_u, d_u, ibi_u = detect_network_bursts(shuffled_ch, 0.0, 60.0)
    assert nb_s == nb_u and nbs_s == nbs_u and np.allclose(d_s, d_u) and np.allclose(ibi_s, ibi_u)

    df_s = extract_window_features_from_unit(sorted_ch, 60.0, 30.0, burst_method="log_isi", include_network_features=True)
    df_u = extract_window_features_from_unit(shuffled_ch, 60.0, 30.0, burst_method="log_isi", include_network_features=True)
    for col in EXTENDED_WINDOW_FEATURE_NAMES:
        assert np.allclose(df_s[col].to_numpy(float), df_u[col].to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True)


def test_lfp_all_nan_window_returns_nan_without_warnings():
    """All-NaN LFP windows must emit zero RuntimeWarnings and return NaN (not fake -30.0)."""
    import warnings
    from meavalidate.leakage_ladder import LFP_FEATURE_NAMES, extract_lfp_window_features

    rng = np.random.default_rng(77)
    fs = 1000.0
    lfp = rng.normal(0.0, 1.0, size=(4, 2 * 30 * int(fs)))
    lfp[:, 30 * int(fs) :] = np.nan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = extract_lfp_window_features(lfp, fs_hz=fs, window_sec=30.0)
    assert len(caught) == 0
    assert len(out) == 2
    assert all(np.isfinite(out.loc[0, c]) for c in LFP_FEATURE_NAMES)
    assert all(np.isnan(out.loc[1, c]) for c in LFP_FEATURE_NAMES)


def test_organoid_network_burst_preset_captures_slow_bursts_and_rejects_poisson():
    """Verify preset='organoid' captures slow 2.5 s human cortical organoid network bursts
    without fragmentation while maintaining ~0 false positives on asynchronous Poisson firing.
    """
    rng = np.random.default_rng(1010)
    dur = 60.0
    burst_starts = [8.0, 26.0, 44.0]
    burst_dur = 2.5
    org_ch = {}
    n_burst_spikes_true = 0
    for ch in range(16):
        bg = rng.uniform(0.0, dur, size=rng.poisson(0.2 * dur))
        b_parts = []
        for bs in burst_starts:
            # Sparser slow organoid firing (~12 Hz/ch inside 2.5 s burst)
            b_sp = rng.uniform(bs, bs + burst_dur, size=rng.poisson(12.0 * burst_dur))
            n_burst_spikes_true += b_sp.size
            b_parts.append(b_sp)
        org_ch[f"ch{ch:02d}"] = np.sort(np.concatenate([bg] + b_parts))

    n_nb, n_sp, durs, _ = detect_network_bursts(
        org_ch, 0.0, dur, n_total_channels=16, preset="organoid"
    )
    assert n_nb == 3
    assert n_sp >= 0.75 * n_burst_spikes_true
    assert 1.8 <= float(np.mean(durs)) <= 3.2

    # Forwarded cleanly through extract_window_features_from_unit(..., network_burst_kwargs=...)
    wdf = extract_window_features_from_unit(
        org_ch, duration_sec=dur, window_sec=60.0, n_total_channels=16,
        include_network_features=True, network_burst_kwargs={"preset": "organoid"},
    )
    assert np.isclose(wdf.loc[0, "net_burst_rate_per_min"], 3.0)
    assert 1.8 <= wdf.loc[0, "net_burst_dur_sec"] <= 3.2

    # Asynchronous Poisson rejection across 16/64/256 channels under organoid preset
    for n_ch, rate in [(16, 2.0), (64, 1.5), (256, 1.0)]:
        poiss = {
            f"c{i:03d}": np.sort(rng.uniform(0.0, 60.0, size=rng.poisson(60.0 * rate)))
            for i in range(n_ch)
        }
        nb_p, sp_p, _, _ = detect_network_bursts(poiss, 0.0, 60.0, n_total_channels=n_ch, preset="organoid")
        tot_p = sum(len(v) for v in poiss.values())
        assert nb_p <= 1 and (sp_p / max(tot_p, 1)) < 0.05

    with pytest.raises(ValueError, match="preset"):
        detect_network_bursts(org_ch, 0.0, dur, preset="unknown_preset")


def test_min_active_rate_hz_excludes_subthreshold_bursts_on_long_windows():
    """On windows > 60 s with min_active_rate_hz > 0, sub-threshold channels must be excluded
    consistently from burst_rate_per_min, mean_burst_dur_sec, AND frac_spikes_in_burst.
    """
    ch_dict = {
        "active": np.concatenate([
            10.0 + np.arange(6) * 0.020,  # 1 burst of dur 0.10 s
            np.linspace(20.0, 115.0, 54),  # total 60 spikes in 120 s = 30 spikes/min
        ]),
        "subthresh": 50.0 + np.arange(6) * 0.080,  # 6 spikes in 120 s = 3 spikes/min (< 5/min!), dur 0.40 s
    }
    df_filt = extract_window_features_from_unit(
        ch_dict, duration_sec=120.0, window_sec=120.0, n_total_channels=16,
        burst_method="isi", min_active_rate_hz=5.0 / 60.0,
    )
    assert df_filt.loc[0, "n_active_ch"] == 1.0
    assert np.isclose(df_filt.loc[0, "burst_rate_per_min"], 0.5)
    assert np.isclose(df_filt.loc[0, "mean_burst_dur_sec"], 0.100, atol=1e-6)
    assert np.isclose(df_filt.loc[0, "frac_spikes_in_burst"], 6.0 / 66.0, atol=1e-6)


def test_cross_species_transfer_perm_unit_col_and_platt_slope_inversion_guard():
    """Verify:
    1. evaluate_cross_species_transfer(..., perm_unit_col=...) performs unit-preserving
       permutations on multi-window training DataFrames instead of scrambling within-well labels.
    2. _AdaptiveCalibratedRBFSVC monotonicity guard prevents small-group Platt slope inversion
       (a_ >= 0) from flipping SVM predictions upside down under large inter-group shifts.
    """
    from sklearn.metrics import roc_auc_score
    from meavalidate.leakage_ladder import _AdaptiveCalibratedRBFSVC, evaluate_cross_species_transfer

    rng = np.random.default_rng(404)
    tr_rows, te_rows = [], []
    for w in range(8):
        lbl = "Drug" if w % 2 == 0 else "Ctrl"
        for _ in range(5):
            tr_rows.append({
                "well_id": f"W{w}",
                "lbl": lbl,
                "f0": (2.0 if lbl == "Drug" else -2.0) + rng.normal(0.0, 0.5),
                "f1": rng.normal(),
            })
    for w in range(6):
        lbl = "Drug" if w % 2 == 0 else "Ctrl"
        te_rows.append({
            "well_id": f"T{w}",
            "lbl": lbl,
            "f0": (2.0 if lbl == "Drug" else -2.0) + rng.normal(0.0, 0.5),
            "f1": rng.normal(),
        })
    df_tr, df_te = pd.DataFrame(tr_rows), pd.DataFrame(te_rows)
    res_u = evaluate_cross_species_transfer(
        df_tr, df_te, ["f0", "f1"], "lbl", "Test", "Task", "Rung5",
        n_permutations=10, seed=7, clf_names=["LogReg_L2", "SVM_RBF"], perm_unit_col="well_id",
    )
    assert (res_u["n_groups"] == 8).all()
    assert (res_u["perm_mode"] == "monte_carlo_unit_train_label").all()
    assert (res_u["oof_auroc"] > 0.90).all()

    df_bad = df_tr.copy()
    df_bad.loc[0, "well_id"] = None
    with pytest.raises(ValueError, match="missing"):
        evaluate_cross_species_transfer(
            df_bad, df_te, ["f0", "f1"], "lbl", "Test", "Task", "Rung5",
            n_permutations=2, perm_unit_col="well_id",
        )

    # Small-group baseline-shift dataset (3 training cultures with opposing offsets):
    # unconstrained grouped Platt scaling fits a_ > 0 (flipping AUROC from 1.0 to 0.0),
    # whereas _AdaptiveCalibratedRBFSVC's monotonicity guard catches a_ >= 0 and preserves AUROC=1.0!
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.svm import SVC

    rng_p = np.random.default_rng(7)
    rows_X, rows_y, rows_g = [], [], []
    for cid, x0_off, x1_sig in [(0, -3.5, 0.5), (1, 0.0, 0.5), (2, 3.5, 0.5), (3, 0.0, 0.5)]:
        for cond in (0, 1):
            n = 15
            x0 = x0_off + (0.9 if cond == 1 else -0.9) + rng_p.normal(0.0, 0.2, n)
            x1 = (x1_sig if cond == 1 else -x1_sig) + rng_p.normal(0.0, 0.2, n)
            rows_X.append(np.column_stack([x0, x1]))
            rows_y.append(np.full(n, cond))
            rows_g.append(np.full(n, f"C{cid}"))
    X_s, y_s, g_s = np.vstack(rows_X), np.concatenate(rows_y), np.concatenate(rows_g)
    tr_m = g_s != "C3"
    sgkf = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(X_s[tr_m], y_s[tr_m], g_s[tr_m]))
    unguarded = CalibratedClassifierCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=42), cv=sgkf, ensemble=False
    ).fit(X_s[tr_m], y_s[tr_m])
    assert float(unguarded.calibrated_classifiers_[0].calibrators[0].a_) > 0.0
    assert roc_auc_score(y_s[~tr_m], unguarded.predict_proba(X_s[~tr_m])[:, 1]) < 0.1

    clf = _AdaptiveCalibratedRBFSVC(random_state=42)
    clf.fit(X_s[tr_m], y_s[tr_m], groups=g_s[tr_m])
    assert clf._is_calibrated is False
    assert roc_auc_score(y_s[~tr_m], clf.predict_proba(X_s[~tr_m])[:, 1]) > 0.95


