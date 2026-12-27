"""Part 2: Reusable leakage-free MEA cross-validation splitter (`GroupedMEACV`),
spike-train sliding-window feature extractor, and 5-rung split-leakage audit.
"""
from __future__ import annotations

import itertools
import warnings
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.signal as ssig
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


WINDOW_FEATURE_NAMES = [
    "n_active_ch",
    "mfr_all_hz",
    "mfr_active_hz",
    "isi_cv_median",
    "burst_rate_per_min",
    "mean_burst_dur_sec",
    "frac_spikes_in_burst",
    "fano_100ms",
    "mean_pair_corr_100ms",
]

LFP_FEATURE_NAMES = [
    "lfp_log_delta_1_4hz",
    "lfp_log_theta_4_8hz",
    "lfp_log_alpha_8_13hz",
    "lfp_log_beta_13_30hz",
    "lfp_log_low_gamma_30_80hz",
    "lfp_log_high_gamma_80_200hz",
    "lfp_log_broadband_1_200hz",
    "lfp_spectral_slope_1f",
]


def adjust_pvalues_bh_holm(p_values: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Benjamini-Hochberg FDR q-values and Holm-Bonferroni adjusted p-values.

    NaN inputs are preserved as NaN and excluded from family size ``m``.
    """
    p = np.asarray(p_values, dtype=np.float64)
    q_bh = np.full_like(p, np.nan)
    p_holm = np.full_like(p, np.nan)
    valid_idx = np.where(np.isfinite(p))[0]
    m = len(valid_idx)
    if m == 0:
        return q_bh, p_holm

    pv = np.clip(p[valid_idx], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    pv_s = pv[order]

    # Benjamini-Hochberg step-up
    ranks = np.arange(1, m + 1, dtype=np.float64)
    bh_raw = pv_s * (m / ranks)
    bh_mon = np.minimum.accumulate(bh_raw[::-1])[::-1]
    bh_mon = np.clip(bh_mon, 0.0, 1.0)

    # Holm-Bonferroni step-down
    holm_raw = pv_s * (m - np.arange(m, dtype=np.float64))
    holm_mon = np.maximum.accumulate(holm_raw)
    holm_mon = np.clip(holm_mon, 0.0, 1.0)

    q_bh[valid_idx[order]] = bh_mon
    p_holm[valid_idx[order]] = holm_mon
    return q_bh, p_holm


def extract_lfp_window_features(
    lfp_array: np.ndarray,
    fs_hz: float = 1000.0,
    window_sec: float = 30.0,
    line_freq_hz: float = 60.0,
    line_halfwidth_hz: float = 2.0,
) -> pd.DataFrame:
    """Extract leakage-free per-window Welch PSD spectral features from one well's LFP array.

    Parameters
    ----------
    lfp_array : ndarray of shape (n_channels, n_samples)
    fs_hz : sampling frequency in Hz (exact ``fs_ds`` from MAT file, e.g., 1000.0 Hz)
    window_sec : non-overlapping window duration (default 30.0 s)
    line_freq_hz : AC mains power-line frequency (60.0 Hz US) whose fundamental and harmonics
        (60, 120, 180 Hz +/- ``line_halfwidth_hz``) are masked before integrating gamma/broadband
        power and fitting the 1/f spectral slope (2–50 Hz) to prevent session hum artifacts.
    """
    arr = np.asarray(lfp_array, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D (n_channels, n_samples) LFP array, got shape {arr.shape}")
    win_samples = int(round(window_sec * fs_hz))
    n_win = arr.shape[1] // win_samples
    if n_win <= 0:
        return pd.DataFrame(columns=["window_idx"] + LFP_FEATURE_NAMES)

    nperseg = min(int(round(2.0 * fs_hz)), win_samples)
    bands = [
        ("lfp_log_delta_1_4hz", 1.0, 4.0),
        ("lfp_log_theta_4_8hz", 4.0, 8.0),
        ("lfp_log_alpha_8_13hz", 8.0, 13.0),
        ("lfp_log_beta_13_30hz", 13.0, 30.0),
        ("lfp_log_low_gamma_30_80hz", 30.0, 80.0),
        ("lfp_log_high_gamma_80_200hz", 80.0, 200.0),
        ("lfp_log_broadband_1_200hz", 1.0, 200.0),
    ]
    rows = []
    for w_idx in range(n_win):
        seg = arr[:, w_idx * win_samples : (w_idx + 1) * win_samples]
        freqs, psd_ch = ssig.welch(seg, fs=fs_hz, nperseg=nperseg, axis=-1)
        med_psd = np.nanmedian(psd_ch, axis=0)

        # Mask AC power-line fundamental and harmonics
        not_line = np.ones_like(freqs, dtype=bool)
        if line_freq_hz > 0:
            for mult in range(1, int(freqs[-1] // line_freq_hz) + 1):
                not_line &= np.abs(freqs - mult * line_freq_hz) > line_halfwidth_hz

        row: Dict[str, float] = {"window_idx": float(w_idx)}
        for name, f_lo, f_hi in bands:
            mask = (freqs >= f_lo) & (freqs <= f_hi) & not_line & np.isfinite(med_psd)
            if np.sum(mask) >= 2:
                pwr = float(np.trapezoid(med_psd[mask], freqs[mask]))
            elif np.sum(mask) == 1:
                df_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
                pwr = float(med_psd[mask][0] * df_hz)
            else:
                pwr = 0.0
            row[name] = float(np.log10(max(pwr, 1e-30)))

        # 1/f spectral slope over 2–50 Hz (excluding line notch)
        smask = (freqs >= 2.0) & (freqs <= 50.0) & not_line & np.isfinite(med_psd) & (med_psd > 0)
        if np.sum(smask) >= 5:
            lx = np.log10(freqs[smask])
            ly = np.log10(med_psd[smask])
            slope = float(np.polyfit(lx, ly, 1)[0])
        else:
            slope = float("nan")
        row["lfp_spectral_slope_1f"] = slope
        rows.append(row)
    return pd.DataFrame(rows)


class _AdaptiveCalibratedRBFSVC(BaseEstimator, ClassifierMixin):
    """Future-proof replacement for deprecated `SVC(probability=True)` (removed in sklearn 1.11).

    Uses `CalibratedClassifierCV(SVC(kernel='rbf', ...), ensemble=False)` with internal
    calibration folds adapted cleanly to the smallest class count in the training fold.
    """

    def __init__(self, C: float = 1.0, class_weight: Optional[str] = "balanced", random_state: int = 42):
        self.C = C
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_AdaptiveCalibratedRBFSVC":
        _, counts = np.unique(y, return_counts=True)
        min_c = int(counts.min()) if len(counts) else 0
        base = SVC(kernel="rbf", C=self.C, class_weight=self.class_weight, random_state=self.random_state)
        if min_c >= 2:
            cv_k = min(3, min_c)
            self._est = CalibratedClassifierCV(base, cv=cv_k, ensemble=False)
            self._est.fit(X, y)
            self.classes_ = self._est.classes_
            self._is_calibrated = True
        else:
            # Degenerate tiny-class fallback using softmax/sigmoid over decision_function
            base.fit(X, y)
            self._est = base
            self.classes_ = base.classes_
            self._is_calibrated = False
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._est.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._is_calibrated:
            return self._est.predict_proba(X)
        dec = self._est.decision_function(X)
        if dec.ndim == 1:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(dec, -40.0, 40.0)))
            return np.column_stack([1.0 - p1, p1])
        dec = dec - np.max(dec, axis=1, keepdims=True)
        ex = np.exp(dec)
        return ex / np.sum(ex, axis=1, keepdims=True)


def _detect_bursts_isi(
    times: np.ndarray,
    max_isi: float = 0.100,
    min_spikes: int = 5,
) -> Tuple[int, int, np.ndarray]:
    """Vectorized ISI-threshold burst detector (>=min_spikes with consecutive ISI <= max_isi).

    Returns (n_bursts, n_spikes_in_bursts, burst_durations_sec).
    """
    n = len(times)
    if n < min_spikes:
        return 0, 0, np.empty(0, dtype=np.float64)
    in_run = (np.diff(times) <= max_isi).astype(np.int8)
    padded = np.empty(len(in_run) + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = in_run
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    if len(starts) == 0:
        return 0, 0, np.empty(0, dtype=np.float64)
    ends = np.flatnonzero(diff == -1)
    run_spikes = (ends - starts) + 1
    mask = run_spikes >= min_spikes
    if not np.any(mask):
        return 0, 0, np.empty(0, dtype=np.float64)
    valid_counts = run_spikes[mask]
    durs = times[ends[mask]] - times[starts[mask]]
    return int(len(valid_counts)), int(valid_counts.sum()), durs


def extract_window_features_from_unit(
    spikes_by_channel: Dict[str, np.ndarray],
    duration_sec: float,
    window_sec: float = 30.0,
    n_total_channels: Optional[int] = None,
    max_corr_channels: int = 64,
) -> pd.DataFrame:
    """Extract 9 spike-train features across non-overlapping `window_sec` windows for one well/culture.

    Each window is computed strictly independently (top `max_corr_channels` for pairwise
    correlation are selected within each window, avoiding any cross-window lookahead).
    """
    n_windows = int(duration_sec // window_sec)
    if n_windows <= 0:
        return pd.DataFrame(columns=["window_idx"] + WINDOW_FEATURE_NAMES)

    channels = sorted(spikes_by_channel.keys())
    n_ch_denom = n_total_channels if n_total_channels is not None else max(len(channels), 1)
    n_bins = int(round(window_sec / 0.100))

    rows = []
    for w_idx in range(n_windows):
        t0 = w_idx * window_sec
        t1 = t0 + window_sec

        active_rates = []
        isi_cvs = []
        burst_rates = []
        burst_durs_all: List[np.ndarray] = []
        total_spikes = 0
        total_burst_spikes = 0
        pop_counts = np.zeros(n_bins, dtype=np.float64)
        win_ch_segs: List[Tuple[int, np.ndarray]] = []

        for ch in channels:
            ts = spikes_by_channel[ch]
            lo = int(np.searchsorted(ts, t0, side="left"))
            hi = int(np.searchsorted(ts, t1, side="left"))
            if hi <= lo:
                continue
            seg = ts[lo:hi]
            cnt = len(seg)
            total_spikes += cnt
            active_rates.append(cnt / window_sec)

            if cnt >= 2:
                win_ch_segs.append((cnt, seg))

            if cnt >= 3:
                isis = np.diff(seg)
                m_isi = float(np.mean(isis))
                if m_isi > 0:
                    isi_cvs.append(float(np.std(isis, ddof=1) / m_isi))

            nb, nbs, durs = _detect_bursts_isi(seg, max_isi=0.100, min_spikes=5)
            burst_rates.append(nb * (60.0 / window_sec))
            total_burst_spikes += nbs
            if len(durs) > 0:
                burst_durs_all.append(durs)

            b_idx = np.clip(((seg - t0) / 0.100).astype(np.int64), 0, n_bins - 1)
            pop_counts += np.bincount(b_idx, minlength=n_bins)

        n_active = len(active_rates)
        mfr_all = total_spikes / (window_sec * n_ch_denom)
        mfr_active = float(np.mean(active_rates)) if n_active > 0 else 0.0
        isi_cv_med = float(np.median(isi_cvs)) if isi_cvs else np.nan
        burst_rate_mean = float(np.mean(burst_rates)) if n_active > 0 else 0.0
        mean_burst_dur = (
            float(np.mean(np.concatenate(burst_durs_all))) if burst_durs_all else 0.0
        )
        frac_burst = (total_burst_spikes / total_spikes) if total_spikes > 0 else 0.0

        pop_mean = float(np.mean(pop_counts))
        fano = float(np.var(pop_counts, ddof=1) / pop_mean) if pop_mean > 0 else 0.0

        # Within-window top-active channel selection for pairwise correlation
        if len(win_ch_segs) > max_corr_channels:
            win_ch_segs.sort(key=lambda item: item[0], reverse=True)
            corr_segs = win_ch_segs[:max_corr_channels]
        else:
            corr_segs = win_ch_segs

        mat_rows = []
        for _, seg in corr_segs:
            b_idx = np.clip(((seg - t0) / 0.100).astype(np.int64), 0, n_bins - 1)
            vec = np.bincount(b_idx, minlength=n_bins).astype(np.float64)
            if np.std(vec) > 0:
                mat_rows.append(vec)
        if len(mat_rows) >= 2:
            M = np.vstack(mat_rows)
            C = np.corrcoef(M)
            tri = C[np.triu_indices(C.shape[0], k=1)]
            valid = tri[np.isfinite(tri)]
            pair_corr = float(np.mean(valid)) if len(valid) > 0 else 0.0
        else:
            pair_corr = 0.0

        rows.append({
            "window_idx": w_idx,
            "n_active_ch": float(n_active),
            "mfr_all_hz": float(mfr_all),
            "mfr_active_hz": float(mfr_active),
            "isi_cv_median": isi_cv_med,
            "burst_rate_per_min": float(burst_rate_mean),
            "mean_burst_dur_sec": float(mean_burst_dur),
            "frac_spikes_in_burst": float(frac_burst),
            "fano_100ms": float(fano),
            "mean_pair_corr_100ms": float(pair_corr),
        })
    return pd.DataFrame(rows)


class GroupedMEACV:
    """Reusable leakage-free cross-validation splitter for hierarchical MEA pharmacology data.

    Modes:
      - 'random_leaky': StratifiedKFold ignoring group IDs (Rung 1 leakage baseline).
      - 'group_kfold': StratifiedGroupKFold (falling back to GroupKFold on ValueError)
        asserting ZERO group overlap between train and test folds on every split.
      - 'leave_one_group_out': LeaveOneGroupOut asserting ZERO group overlap on every split.
    """

    def __init__(self, mode: str = "group_kfold", n_splits: int = 5, random_state: int = 42):
        if mode not in ("random_leaky", "group_kfold", "leave_one_group_out"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.n_splits = n_splits
        self.random_state = random_state

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if self.mode == "random_leaky":
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            yield from skf.split(X, y)
            return

        if groups is None:
            raise ValueError(f"groups must be provided for mode='{self.mode}'")
        groups_arr = np.asarray(groups)
        n_unique_groups = len(np.unique(groups_arr))

        if self.mode == "leave_one_group_out":
            splitter = LeaveOneGroupOut()
            raw_splits = list(splitter.split(X, y, groups_arr))
        else:
            k = min(self.n_splits, n_unique_groups)
            if k < 2:
                raise ValueError(f"Need at least 2 unique groups for GroupKFold, got {n_unique_groups}")
            try:
                splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=self.random_state)
                raw_splits = list(splitter.split(X, y, groups_arr))
            except ValueError:
                warnings.warn(
                    f"StratifiedGroupKFold failed for k={k}; falling back to unstratified GroupKFold.",
                    UserWarning,
                    stacklevel=2,
                )
                splitter = GroupKFold(n_splits=k)
                raw_splits = list(splitter.split(X, y, groups_arr))

        y_arr = np.asarray(y)
        for fold_i, (tr, te) in enumerate(raw_splits):
            # Hard leakage invariant: train and test groups must be strictly disjoint
            tr_g = set(groups_arr[tr].tolist())
            te_g = set(groups_arr[te].tolist())
            overlap = tr_g.intersection(te_g)
            if overlap:
                raise RuntimeError(f"Group leakage detected! Overlapping groups: {overlap}")
            if self.mode == "group_kfold" and len(np.unique(y_arr[te])) < 2:
                warnings.warn(
                    f"GroupedMEACV fold {fold_i} has <2 unique classes in test set; fold AUROC will be NaN.",
                    UserWarning,
                    stacklevel=2,
                )
            yield tr, te


def build_preregistered_classifiers(random_state: int = 42, rf_n_jobs: int = 1) -> Dict[str, Pipeline]:
    """Return the 3 pre-registered classifiers wrapped in inside-fold preprocessing pipelines."""
    models = {
        "LogReg_L2": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=6, class_weight="balanced", random_state=random_state, n_jobs=rf_n_jobs
        ),
        "SVM_RBF": _AdaptiveCalibratedRBFSVC(
            C=1.0, class_weight="balanced", random_state=random_state
        ),
    }
    return {
        name: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        for name, clf in models.items()
    }


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
) -> Tuple[float, float]:
    present = np.unique(y_true)
    if len(present) == 0:
        return float("nan"), float("nan")
    # Exact macro-averaged recall over classes present in y_true (identical to
    # sklearn.metrics.balanced_accuracy_score without spurious warning when a
    # small/permuted test fold predicts a class absent from y_true).
    bal_acc = float(np.mean([np.mean(y_pred[y_true == c] == c) for c in present]))
    if len(present) < 2:
        return float("nan"), bal_acc
    try:
        if n_classes == 2:
            auroc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            if len(present) == n_classes:
                auroc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            else:
                per_c = []
                for c in present:
                    y_bin = (y_true == c).astype(int)
                    if 0 < y_bin.sum() < len(y_bin):
                        per_c.append(roc_auc_score(y_bin, y_prob[:, c]))
                auroc = float(np.mean(per_c)) if per_c else float("nan")
    except Exception:
        auroc = float("nan")
    return auroc, bal_acc


def _generate_unit_permutations(
    y: np.ndarray,
    inv_idx: np.ndarray,
    n_units: int,
    unit_pure: bool,
    n_permutations: int,
    seed: int,
) -> Tuple[List[np.ndarray], str]:
    """Generate unit-preserving label permutations.

    When paired units are binary (`not unit_pure`) and `n_units <= 6` (<= 64 discrete
    sign-flip states, e.g., Lonardoni BIC with 4 cultures = 16 states or APV with 2
    cultures = 4 states), performs exact complete enumeration of all 2^U states rather
    than resampling the same few states 100 times.
    """
    if n_permutations <= 0:
        return [], "none"

    if not unit_pure:
        unit_indices = [np.where(inv_idx == i)[0] for i in range(n_units)]
        unit_unique_vals = [np.unique(y[idx_i]) for idx_i in unit_indices]
        all_binary = all(len(u) <= 2 for u in unit_unique_vals)
        if all_binary and n_units <= 6:
            perms: List[np.ndarray] = []
            for flips in itertools.product([False, True], repeat=n_units):
                y_p = y.copy()
                for i, do_flip in enumerate(flips):
                    if do_flip and len(unit_unique_vals[i]) == 2:
                        u0, u1 = unit_unique_vals[i][0], unit_unique_vals[i][1]
                        idx_i = unit_indices[i]
                        y_p[idx_i] = np.where(y[idx_i] == u0, u1, u0)
                perms.append(y_p)
            return perms, f"exact_2^{n_units}"

        rng = np.random.default_rng(seed)
        perms = []
        for _ in range(n_permutations):
            y_p = y.copy()
            for i, idx_i in enumerate(unit_indices):
                u_vals = unit_unique_vals[i]
                if len(u_vals) == 2 and rng.random() < 0.5:
                    y_p[idx_i] = np.where(y[idx_i] == u_vals[0], u_vals[1], u_vals[0])
                elif len(u_vals) > 2:
                    y_p[idx_i] = rng.permutation(y[idx_i])
            perms.append(y_p)
        return perms, "monte_carlo_paired"

    rng = np.random.default_rng(seed)
    unit_labels = np.array([y[inv_idx == i][0] for i in range(n_units)])
    perms = [rng.permutation(unit_labels)[inv_idx] for _ in range(n_permutations)]
    return perms, "monte_carlo_unit"


def evaluate_cv_rung(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    splitter: GroupedMEACV,
    group_col: Optional[str] = None,
    perm_unit_col: Optional[str] = None,
    n_permutations: int = 100,
    seed: int = 20261218,
    dataset_name: str = "",
    task_name: str = "",
    rung_name: str = "",
    clf_names: Optional[Sequence[str]] = None,
    perm_counts_by_clf: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Evaluate pre-registered classifiers on one leakage-ladder rung + per-classifier permutation nulls."""
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str).to_numpy())
    n_classes = len(le.classes_)
    X = df[list(feature_cols)].to_numpy(dtype=np.float64)
    groups = df[group_col].astype(str).to_numpy() if group_col is not None else None
    perm_units = (
        df[perm_unit_col].astype(str).to_numpy()
        if perm_unit_col is not None
        else (groups if groups is not None else np.arange(len(df)).astype(str))
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        splits = list(splitter.split(X, y, groups))

    all_clfs = build_preregistered_classifiers(random_state=42)
    selected = list(clf_names) if clf_names is not None else list(all_clfs.keys())

    # Precompute fold-wise imputed & scaled X once (X does not depend on y)
    scaled_folds = []
    for tr, te in splits:
        prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        X_tr_s = prep.fit_transform(X[tr])
        X_te_s = prep.transform(X[te])
        scaled_folds.append((tr, te, X_tr_s, X_te_s))

    unit_ids, inv_idx = np.unique(perm_units, return_inverse=True)
    unit_pure = all(len(np.unique(y[inv_idx == i])) == 1 for i in range(len(unit_ids)))
    max_req_perm = max(
        [n_permutations] + ([max(perm_counts_by_clf.values())] if perm_counts_by_clf else [0])
    )
    y_perms_full, perm_mode_base = _generate_unit_permutations(
        y, inv_idx, len(unit_ids), unit_pure, n_permutations=max_req_perm, seed=seed
    )

    rows = []
    for clf_name in selected:
        base_clf = all_clfs[clf_name].named_steps["clf"]
        fold_aurocs = []
        fold_baccs = []
        oof_prob = np.full((len(y), n_classes), np.nan, dtype=np.float64)
        oof_pred = np.full(len(y), -1, dtype=np.int64)

        for tr, te, X_tr_s, X_te_s in scaled_folds:
            if len(np.unique(y[tr])) < 2:
                continue
            clf = clone(base_clf)
            clf.fit(X_tr_s, y[tr])
            probs_raw = clf.predict_proba(X_te_s)
            probs = np.zeros((len(te), n_classes), dtype=np.float64)
            for j, c_idx in enumerate(clf.classes_):
                probs[:, int(c_idx)] = probs_raw[:, j]
            preds = clf.predict(X_te_s)
            auroc, bacc = _compute_metrics(y[te], preds, probs, n_classes)
            fold_aurocs.append(auroc)
            fold_baccs.append(bacc)
            oof_prob[te] = probs
            oof_pred[te] = preds

        valid_mask = oof_pred >= 0
        oof_auroc, oof_bacc = (
            _compute_metrics(y[valid_mask], oof_pred[valid_mask], oof_prob[valid_mask], n_classes)
            if np.any(valid_mask)
            else (float("nan"), float("nan"))
        )
        fold_auroc_mean = float(np.nanmean(fold_aurocs)) if fold_aurocs and np.any(np.isfinite(fold_aurocs)) else float("nan")
        finite_f = [v for v in fold_aurocs if np.isfinite(v)]
        fold_auroc_sd = float(np.std(finite_f, ddof=1)) if len(finite_f) > 1 else float("nan")

        # Per-classifier unit-preserving label permutation null control
        n_perm_clf = (
            perm_counts_by_clf.get(clf_name, n_permutations)
            if perm_counts_by_clf is not None
            else n_permutations
        )
        if n_perm_clf <= 0:
            y_perms = []
            perm_mode = "none"
        elif perm_mode_base.startswith("exact_"):
            y_perms = y_perms_full
            perm_mode = perm_mode_base
        else:
            y_perms = y_perms_full[:n_perm_clf]
            perm_mode = perm_mode_base
        perm_oof_aurocs = []
        perm_fold_aurocs = []
        perm_baccs = []
        for y_perm in y_perms:
            p_prob = np.full((len(y), n_classes), np.nan, dtype=np.float64)
            p_pred = np.full(len(y), -1, dtype=np.int64)
            pf_aurocs = []
            for tr, te, X_tr_s, X_te_s in scaled_folds:
                if len(np.unique(y_perm[tr])) < 2:
                    continue
                clf_p = clone(base_clf)
                clf_p.fit(X_tr_s, y_perm[tr])
                pr_raw = clf_p.predict_proba(X_te_s)
                pr = np.zeros((len(te), n_classes), dtype=np.float64)
                for j, c_idx in enumerate(clf_p.classes_):
                    pr[:, int(c_idx)] = pr_raw[:, j]
                preds_p = clf_p.predict(X_te_s)
                p_prob[te] = pr
                p_pred[te] = preds_p
                fa, _ = _compute_metrics(y_perm[te], preds_p, pr, n_classes)
                if np.isfinite(fa):
                    pf_aurocs.append(fa)
            vm = p_pred >= 0
            if np.any(vm):
                pa, pb = _compute_metrics(y_perm[vm], p_pred[vm], p_prob[vm], n_classes)
                if np.isfinite(pa):
                    perm_oof_aurocs.append(pa)
                if np.isfinite(pb):
                    perm_baccs.append(pb)
            if pf_aurocs:
                perm_fold_aurocs.append(float(np.mean(pf_aurocs)))

        is_exact = perm_mode.startswith("exact_")
        if perm_oof_aurocs and np.isfinite(oof_auroc):
            ge_oof = int(np.sum(np.asarray(perm_oof_aurocs) >= oof_auroc - 1e-12))
            p_val_oof = float(ge_oof / len(perm_oof_aurocs)) if is_exact else float((1 + ge_oof) / (1 + len(perm_oof_aurocs)))
        else:
            p_val_oof = float("nan")

        if perm_fold_aurocs and np.isfinite(fold_auroc_mean):
            ge_fold = int(np.sum(np.asarray(perm_fold_aurocs) >= fold_auroc_mean - 1e-12))
            p_val_fold = float(ge_fold / len(perm_fold_aurocs)) if is_exact else float((1 + ge_fold) / (1 + len(perm_fold_aurocs)))
        else:
            p_val_fold = float("nan")

        rows.append({
            "dataset": dataset_name,
            "task": task_name,
            "rung": rung_name,
            "classifier": clf_name,
            "n_samples": len(y),
            "n_classes": n_classes,
            "n_groups": len(np.unique(groups)) if groups is not None else len(y),
            "n_folds_eval": len(fold_aurocs),
            "oof_auroc": oof_auroc,
            "fold_auroc_mean": fold_auroc_mean,
            "fold_auroc_sd": fold_auroc_sd,
            "oof_bal_acc": oof_bacc,
            "fold_bal_acc_mean": float(np.nanmean(fold_baccs)) if fold_baccs else float("nan"),
            "fold_bal_acc_sd": float(np.nanstd(fold_baccs, ddof=1)) if len(fold_baccs) > 1 else float("nan"),
            "perm_mode": perm_mode,
            "n_perm_eval": len(perm_oof_aurocs),
            "perm_auroc_mean": float(np.mean(perm_oof_aurocs)) if perm_oof_aurocs else float("nan"),
            "perm_auroc_p95": float(np.percentile(perm_oof_aurocs, 95)) if perm_oof_aurocs else float("nan"),
            "perm_fold_auroc_mean": float(np.mean(perm_fold_aurocs)) if perm_fold_aurocs else float("nan"),
            "perm_bal_acc_mean": float(np.mean(perm_baccs)) if perm_baccs else float("nan"),
            "perm_p_value": p_val_oof,
            "perm_fold_p_value": p_val_fold,
        })
    return pd.DataFrame(rows)


def evaluate_cross_species_transfer(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    dataset_name: str,
    task_name: str,
    rung_name: str,
    n_permutations: int = 100,
    seed: int = 20261218,
    clf_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Evaluate Rung 5 cross-species transfer (train on one species, test on the other)
    with per-classifier label-permutation null distributions.
    """
    le = LabelEncoder()
    all_labels = pd.concat([train_df[label_col], test_df[label_col]]).astype(str)
    le.fit(all_labels)
    y_tr = le.transform(train_df[label_col].astype(str).to_numpy())
    y_te = le.transform(test_df[label_col].astype(str).to_numpy())
    n_classes = len(le.classes_)

    X_tr = train_df[list(feature_cols)].to_numpy(dtype=np.float64)
    X_te = test_df[list(feature_cols)].to_numpy(dtype=np.float64)

    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    X_tr_s = prep.fit_transform(X_tr)
    X_te_s = prep.transform(X_te)

    rng = np.random.default_rng(seed)
    y_tr_perms = [rng.permutation(y_tr) for _ in range(n_permutations)] if n_permutations > 0 else []

    all_clfs = build_preregistered_classifiers(random_state=42)
    selected = list(clf_names) if clf_names is not None else list(all_clfs.keys())
    rows = []
    for clf_name in selected:
        base_clf = all_clfs[clf_name].named_steps["clf"]
        clf = clone(base_clf)
        clf.fit(X_tr_s, y_tr)
        pr_raw = clf.predict_proba(X_te_s)
        probs = np.zeros((len(y_te), n_classes), dtype=np.float64)
        for j, c_idx in enumerate(clf.classes_):
            probs[:, int(c_idx)] = pr_raw[:, j]
        preds = clf.predict(X_te_s)
        auroc, bacc = _compute_metrics(y_te, preds, probs, n_classes)

        perm_aurocs = []
        perm_baccs = []
        for y_tr_p in y_tr_perms:
            clf_p = clone(base_clf)
            clf_p.fit(X_tr_s, y_tr_p)
            pr_r = clf_p.predict_proba(X_te_s)
            pr_p = np.zeros((len(y_te), n_classes), dtype=np.float64)
            for j, c_idx in enumerate(clf_p.classes_):
                pr_p[:, int(c_idx)] = pr_r[:, j]
            pa, pb = _compute_metrics(y_te, clf_p.predict(X_te_s), pr_p, n_classes)
            if np.isfinite(pa):
                perm_aurocs.append(pa)
            if np.isfinite(pb):
                perm_baccs.append(pb)

        rows.append({
            "dataset": dataset_name,
            "task": task_name,
            "rung": rung_name,
            "classifier": clf_name,
            "n_samples": len(y_te),
            "n_classes": n_classes,
            "n_groups": len(y_tr),
            "n_folds_eval": 1,
            "oof_auroc": auroc,
            "fold_auroc_mean": auroc,
            "fold_auroc_sd": float("nan"),
            "oof_bal_acc": bacc,
            "fold_bal_acc_mean": bacc,
            "fold_bal_acc_sd": float("nan"),
            "perm_mode": "monte_carlo_train_label" if n_permutations > 0 else "none",
            "n_perm_eval": len(perm_aurocs),
            "perm_auroc_mean": float(np.mean(perm_aurocs)) if perm_aurocs else float("nan"),
            "perm_auroc_p95": float(np.percentile(perm_aurocs, 95)) if perm_aurocs else float("nan"),
            "perm_fold_auroc_mean": float(np.mean(perm_aurocs)) if perm_aurocs else float("nan"),
            "perm_bal_acc_mean": float(np.mean(perm_baccs)) if perm_baccs else float("nan"),
            "perm_p_value": (
                float((1 + np.sum(np.asarray(perm_aurocs) >= auroc - 1e-12)) / (1 + len(perm_aurocs)))
                if perm_aurocs and np.isfinite(auroc)
                else float("nan")
            ),
            "perm_fold_p_value": (
                float((1 + np.sum(np.asarray(perm_aurocs) >= auroc - 1e-12)) / (1 + len(perm_aurocs)))
                if perm_aurocs and np.isfinite(auroc)
                else float("nan")
            ),
        })
    return pd.DataFrame(rows)
