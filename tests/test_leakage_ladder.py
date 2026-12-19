"""Unit tests for Part 2: GroupedMEACV zero-overlap invariant, leakage proof on null noise,
and spike-window feature extractor.
"""
import numpy as np
import pandas as pd
import pytest

from meavalidate.leakage_ladder import (
    GroupedMEACV,
    WINDOW_FEATURE_NAMES,
    evaluate_cv_rung,
    extract_window_features_from_unit,
)


def test_grouped_mea_cv_zero_group_overlap():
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


def test_window_split_leaks_pure_well_noise_while_well_split_stays_chance():
    """Synthetic proof of the leakage ladder:
    When wells have random well-specific baseline offsets and ZERO true drug effect,
    Rung 1 (random window split) achieves >0.90 AUROC by memorizing well identity,
    whereas Rung 2 (well-held-out GroupKFold) stays near 0.50 chance!
    """
    rng = np.random.default_rng(2026)
    rows = []
    for w in range(40):
        label = "Drug" if w < 20 else "Control"  # pure random assignment, zero real shift
        well_offset = rng.normal(0, 3.0, size=6)
        for win in range(10):
            feats = well_offset + rng.normal(0, 0.3, size=6)
            row = {"well": f"W{w}", "label": label}
            for j, val in enumerate(feats):
                row[f"f{j}"] = val
            rows.append(row)
    df = pd.DataFrame(rows)
    fcols = [f"f{j}" for j in range(6)]

    r_leaky = evaluate_cv_rung(
        df, fcols, "label", GroupedMEACV("random_leaky", n_splits=5),
        group_col=None, perm_unit_col="well", n_permutations=0, clf_names=["RandomForest"],
    )
    r_clean = evaluate_cv_rung(
        df, fcols, "label", GroupedMEACV("group_kfold", n_splits=5),
        group_col="well", perm_unit_col="well", n_permutations=0, clf_names=["RandomForest"],
    )
    assert r_leaky.loc[0, "oof_auroc"] > 0.95
    assert r_clean.loc[0, "oof_auroc"] < 0.65


def test_spike_window_extractor_burst_vs_tonic():
    """Verify spike-window extractor distinguishes synthetic tonic vs bursting channels."""
    # Tonic: 1 spike every 0.5s across 60s on 4 channels (0 bursts)
    tonic = {f"c{i}": np.arange(0.1 + 0.02 * i, 60.0, 0.5) for i in range(4)}
    df_t = extract_window_features_from_unit(tonic, duration_sec=60.0, window_sec=30.0)
    assert len(df_t) == 2
    assert list(df_t.columns) == ["window_idx"] + WINDOW_FEATURE_NAMES
    assert df_t["burst_rate_per_min"].mean() == 0.0
    assert df_t["frac_spikes_in_burst"].mean() == 0.0

    # Bursting: synchronized 8-spike bursts (20 ms ISI) every 3 seconds across 4 channels
    burst_times = np.concatenate([t + np.arange(8) * 0.020 for t in np.arange(1.0, 58.0, 3.0)])
    bursty = {f"c{i}": burst_times + 0.001 * i for i in range(4)}
    df_b = extract_window_features_from_unit(bursty, duration_sec=60.0, window_sec=30.0)
    assert df_b["burst_rate_per_min"].mean() > 15.0
    assert df_b["frac_spikes_in_burst"].mean() > 0.95
    assert df_b["mean_pair_corr_100ms"].mean() > 0.90
