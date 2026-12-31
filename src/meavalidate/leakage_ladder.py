"""Part 2: Reusable scikit-learn-compatible leakage-free MEA cross-validation splitter
(`GroupedMEACV` inheriting `BaseCrossValidator` with single- and multi-axis crossed group
holdout & nested Group-CV support), field-standard MEA spike/LFP feature extractors
(Cutts & Eglen 2014 STTC, MaxInterval & Pasquale 2010 Log-ISI burst detectors, Axion/HESI
network burst detection, 60 Hz notch-masked Welch LFP PSD), and 5-rung split-leakage audit.
"""
from __future__ import annotations

import itertools
import warnings
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.signal as ssig
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    BaseCrossValidator,
    GridSearchCV,
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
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

NETWORK_FEATURE_NAMES = [
    "mean_pair_sttc_50ms",
    "net_burst_rate_per_min",
    "net_burst_dur_sec",
    "mean_spikes_per_net_burst",
    "frac_spikes_in_net_burst",
    "net_burst_ibi_cv",
]

EXTENDED_WINDOW_FEATURE_NAMES = WINDOW_FEATURE_NAMES + NETWORK_FEATURE_NAMES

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


# NumPy 1.26 and 2.x compatible trapezoidal integration (np.trapezoid added in NumPy 2.0)
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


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
        has_finite = np.any(np.isfinite(psd_ch), axis=0)
        med_psd = np.full(freqs.shape, np.nan, dtype=np.float64)
        if np.any(has_finite):
            med_psd[has_finite] = np.nanmedian(psd_ch[:, has_finite], axis=0)

        not_line = np.ones_like(freqs, dtype=bool)
        if line_freq_hz > 0:
            for mult in range(1, int(freqs[-1] // line_freq_hz) + 1):
                not_line &= np.abs(freqs - mult * line_freq_hz) > line_halfwidth_hz

        row: Dict[str, float] = {"window_idx": float(w_idx)}
        for name, f_lo, f_hi in bands:
            mask = (freqs >= f_lo) & (freqs <= f_hi) & not_line & np.isfinite(med_psd)
            if not np.any(mask):
                row[name] = float("nan")
                continue
            if np.sum(mask) >= 2:
                pwr = float(_trapezoid(med_psd[mask], freqs[mask]))
            else:
                df_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
                pwr = float(med_psd[mask][0] * df_hz)
            row[name] = float(np.log10(max(pwr, 1e-30)))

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
    calibration folds adapted cleanly to the smallest class count — and strictly group-aware
    (`StratifiedGroupKFold`) when ``groups`` is provided so grouped MEA windows never leak
    within-well decision scores into Platt calibration.
    """

    def __init__(self, C: float = 1.0, class_weight: Optional[str] = "balanced", random_state: int = 42):
        self.C = C
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> "_AdaptiveCalibratedRBFSVC":
        classes, counts = np.unique(y, return_counts=True)
        min_c = int(counts.min()) if len(counts) else 0
        base = SVC(kernel="rbf", C=self.C, class_weight=self.class_weight, random_state=self.random_state)
        self._calibration_grouped = False

        if min_c >= 2:
            cv_obj: Any = min(3, min_c)
            if groups is not None:
                g_arr = np.asarray(groups)
                if g_arr.ndim == 2:
                    g_arr = g_arr[:, 0]
                n_uniq_g = int(len(np.unique(g_arr)))
                # Check how many distinct groups carry each class to avoid single-class calibration folds
                min_g_per_cls = min(int(len(np.unique(g_arr[y == c]))) for c in classes)
                if n_uniq_g >= 2 and min_g_per_cls >= 2:
                    k_g = min(3, min_g_per_cls, n_uniq_g)
                    try:
                        sgkf = StratifiedGroupKFold(n_splits=k_g, shuffle=True, random_state=self.random_state)
                        cand_splits = list(sgkf.split(X, y, g_arr))
                        if all(len(np.unique(y[tr_i])) == len(classes) for tr_i, _ in cand_splits):
                            cv_obj = cand_splits
                            self._calibration_grouped = True
                    except ValueError:
                        pass

            self._est = CalibratedClassifierCV(base, cv=cv_obj, ensemble=False)
            self._est.fit(X, y)
            # Guard against small-group Platt slope inversion: sklearn's _SigmoidCalibration uses
            # P(y=1|f) = 1 / (1 + exp(a*f + b)), so monotonic calibration requires a < 0. Under
            # large inter-group shifts with very few groups (e.g. 3 cultures), unconstrained
            # grouped Platt scaling can fit a >= 0 and flip the SVM's decision boundary.
            slope_inverted = any(
                float(getattr(cal, "a_", -1.0)) >= 0.0
                for cc in getattr(self._est, "calibrated_classifiers_", [])
                for cal in getattr(cc, "calibrators", [])
            )
            if slope_inverted:
                base_mono = SVC(
                    kernel="rbf", C=self.C, class_weight=self.class_weight, random_state=self.random_state
                )
                base_mono.fit(X, y)
                self._est = base_mono
                self.classes_ = base_mono.classes_
                self._is_calibrated = False
            else:
                self.classes_ = self._est.classes_
                self._is_calibrated = True
        else:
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


def compute_sttc(
    t_a: np.ndarray,
    t_b: np.ndarray,
    t_start: float,
    t_end: float,
    dt: float = 0.050,
) -> float:
    """Exact Spike Time Tiling Coefficient (Cutts & Eglen 2014, J. Neurosci. 34:14288–14303).

    Rate-independent synchrony metric in ``[-1, 1]``:
      ``STTC = 0.5 * ((P_A - T_B) / (1 - P_A * T_B) + (P_B - T_A) / (1 - P_B * T_A))``
    where ``T_A`` is the fraction of ``[t_start, t_end]`` tiled within ``+/- dt`` of spikes in ``A``,
    and ``P_A`` is the fraction of spikes in ``A`` falling within ``+/- dt`` of at least one spike in ``B``.
    Returns ``np.nan`` if either spike train is empty or ``t_end <= t_start``.
    """
    dur = float(t_end - t_start)
    if dur <= 0.0 or dt <= 0.0:
        return float("nan")
    a = np.asarray(t_a, dtype=np.float64)
    b = np.asarray(t_b, dtype=np.float64)
    a = a[(a >= t_start) & (a <= t_end)]
    b = b[(b >= t_start) & (b <= t_end)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    if a.size > 1 and np.any(np.diff(a) < 0):
        a = np.sort(a)
    if b.size > 1 and np.any(np.diff(b) < 0):
        b = np.sort(b)

    def _tiled_fraction(ts: np.ndarray) -> float:
        lo = np.maximum(ts - dt, t_start)
        hi = np.minimum(ts + dt, t_end)
        # Union length of sorted intervals [lo[i], hi[i]]: each adjacent gap < 0 merges
        if ts.size == 1:
            return float((hi[0] - lo[0]) / dur)
        # Total = (hi[0]-lo[0]) + sum_{i>=1} max(0, hi[i] - max(lo[i], hi[i-1]))
        # Since lo, hi are non-decreasing (fixed radius dt), running max of hi is hi[i-1].
        total = float(hi[0] - lo[0]) + float(np.sum(np.maximum(0.0, hi[1:] - np.maximum(lo[1:], hi[:-1]))))
        return float(np.clip(total / dur, 0.0, 1.0))

    def _prop_coincident(src: np.ndarray, ref: np.ndarray) -> float:
        idx = np.searchsorted(ref, src, side="left")
        hit = np.zeros(src.size, dtype=bool)
        right_ok = idx < ref.size
        hit[right_ok] |= (ref[idx[right_ok]] - src[right_ok]) <= dt + 1e-12
        left_ok = idx > 0
        hit[left_ok] |= (src[left_ok] - ref[idx[left_ok] - 1]) <= dt + 1e-12
        return float(np.mean(hit))

    ta = _tiled_fraction(a)
    tb = _tiled_fraction(b)
    pa = _prop_coincident(a, b)
    pb = _prop_coincident(b, a)

    d1 = 1.0 - pa * tb
    d2 = 1.0 - pb * ta
    term1 = 1.0 if abs(d1) < 1e-15 else (pa - tb) / d1
    term2 = 1.0 if abs(d2) < 1e-15 else (pb - ta) / d2
    return float(np.clip(0.5 * (term1 + term2), -1.0, 1.0))


def _ensure_sorted_spikes(times: np.ndarray) -> np.ndarray:
    """Return a 1D float64 spike-time array guaranteed to be sorted ascending (O(N) fast path)."""
    arr = np.asarray(times, dtype=np.float64).ravel()
    if arr.size >= 2 and np.any(arr[1:] < arr[:-1]):
        arr = np.sort(arr)
    return arr


def _detect_bursts_isi(
    times: np.ndarray,
    max_isi: float = 0.100,
    min_spikes: int = 5,
) -> Tuple[int, int, np.ndarray]:
    """Vectorized ISI-threshold burst detector (>=min_spikes with consecutive ISI <= max_isi).

    Returns (n_bursts, n_spikes_in_bursts, burst_durations_sec).
    """
    times = _ensure_sorted_spikes(times)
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


def detect_bursts_max_interval(
    times: np.ndarray,
    max_start_isi: float = 0.100,
    max_end_isi: float = 0.200,
    min_ibi: float = 0.200,
    min_duration: float = 0.050,
    min_spikes: int = 5,
) -> Tuple[int, int, np.ndarray]:
    """NeuroExplorer / Axion AxIS MaxInterval burst detector.

    1. Initiates a candidate burst when ISI <= ``max_start_isi``.
    2. Extends the burst while consecutive ISI <= ``max_end_isi``.
    3. Merges adjacent candidate bursts separated by < ``min_ibi``.
    4. Retains bursts with duration >= ``min_duration`` and spike count >= ``min_spikes``.
    """
    times = _ensure_sorted_spikes(times)
    n = len(times)
    if n < min_spikes:
        return 0, 0, np.empty(0, dtype=np.float64)
    isis = np.diff(times)
    raw_bursts: List[List[int]] = []
    i = 0
    while i < n - 1:
        if isis[i] <= max_start_isi:
            start = i
            j = i + 1
            while j < n - 1 and isis[j] <= max_end_isi:
                j += 1
            raw_bursts.append([start, j])
            i = j + 1
        else:
            i += 1
    if not raw_bursts:
        return 0, 0, np.empty(0, dtype=np.float64)

    merged: List[List[int]] = [raw_bursts[0]]
    for st, en in raw_bursts[1:]:
        if times[st] - times[merged[-1][1]] < min_ibi:
            merged[-1][1] = en
        else:
            merged.append([st, en])

    counts = []
    durs = []
    for st, en in merged:
        cnt = en - st + 1
        dur = float(times[en] - times[st])
        if cnt >= min_spikes and dur >= min_duration:
            counts.append(cnt)
            durs.append(dur)
    if not counts:
        return 0, 0, np.empty(0, dtype=np.float64)
    return len(counts), int(sum(counts)), np.asarray(durs, dtype=np.float64)


def detect_bursts_log_isi(
    times: np.ndarray,
    min_spikes: int = 5,
    min_isi_thresh: float = 0.020,
    max_isi_thresh: float = 0.250,
    default_isi: float = 0.100,
    void_thresh: float = 0.50,
    max_core_isi: float = 0.100,
    min_core_spikes: int = 2,
) -> Tuple[int, int, np.ndarray]:
    """Pasquale et al. (2010) adaptive Log-ISI histogram valley burst detector.

    Finds the intra-burst peak (<= 100 ms) and subsequent inter-burst peak in the smoothed
    log10(ISI) histogram, validates the intervening valley using Pasquale's normalized void
    criterion ``1 - valley / sqrt(peak1 * peak2) >= void_thresh``, and applies two-stage
    burst-core (``>= min_core_spikes`` spikes with ISI ``<= max_core_isi``) + extension when
    the valley exceeds ``max_core_isi`` (clamped to ``[min_isi_thresh, max_isi_thresh]``).
    Falls back to ``default_isi`` if unimodal. Pass ``void_thresh=0.70, min_core_spikes=5``
    for strict original Pasquale (2010) full-recording thresholds.
    """
    times = _ensure_sorted_spikes(times)
    n = len(times)
    if n < max(min_spikes, 10):
        return _detect_bursts_isi(times, max_isi=default_isi, min_spikes=min_spikes)
    isis = np.diff(times)
    isis = isis[isis > 0]
    if isis.size < 10:
        return _detect_bursts_isi(times, max_isi=default_isi, min_spikes=min_spikes)

    log_isi = np.log10(isis)
    bins = np.arange(-3.0, 1.5 + 0.1, 0.1)
    hist, edges = np.histogram(log_isi, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # 3-bin triangular smoothing
    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    smooth = np.convolve(hist.astype(np.float64), kernel, mode="same")

    # Find all local maxima (including boundary maxima) so Peak 1's falling shoulder
    # can never masquerade as Peak 2 when intra-burst counts >> inter-burst counts.
    interior_peaks, _ = ssig.find_peaks(smooth)
    all_peaks: List[int] = list(interior_peaks.tolist())
    if smooth.size >= 2 and smooth[0] > smooth[1]:
        all_peaks.insert(0, 0)
    if smooth.size >= 2 and smooth[-1] > smooth[-2]:
        all_peaks.append(int(smooth.size - 1))

    # Primary intra-burst peak: tallest local maximum at <= 100 ms (log10(0.1) = -1.0)
    intra_peaks = [pk for pk in all_peaks if centers[pk] <= -1.0 and smooth[pk] > 0.0]
    if not intra_peaks:
        return _detect_bursts_isi(times, max_isi=default_isi, min_spikes=min_spikes)
    p1_idx = max(intra_peaks, key=lambda pk: float(smooth[pk]))

    # Evaluate all local maxima strictly right of p1_idx and pick the deepest valid valley
    # (Pasquale et al. 2010: maximize normalized void parameter across candidate peak pairs).
    inter_peaks = [pk for pk in all_peaks if pk > p1_idx + 1 and smooth[pk] > 0.0]
    best_void = -1.0
    best_v_idx: Optional[int] = None
    for p2_idx in inter_peaks:
        v_rel = int(np.argmin(smooth[p1_idx + 1 : p2_idx]))
        v_idx = p1_idx + 1 + v_rel
        geom_mean = float(np.sqrt(smooth[p1_idx] * smooth[p2_idx]))
        void_val = 1.0 - (float(smooth[v_idx]) / geom_mean) if geom_mean > 0.0 else 0.0
        if void_val >= void_thresh and void_val > best_void:
            best_void = void_val
            best_v_idx = v_idx

    if best_v_idx is not None:
        thresh = float(np.clip(10.0 ** centers[best_v_idx], min_isi_thresh, max_isi_thresh))
        if thresh <= max_core_isi:
            return _detect_bursts_isi(times, max_isi=thresh, min_spikes=min_spikes)
        # Two-stage burst core (<= max_core_isi) + extension/merge up to valley threshold
        isis_all = np.diff(times)
        in_core = (isis_all <= max_core_isi).astype(np.int8)
        pad = np.empty(len(in_core) + 2, dtype=np.int8)
        pad[0], pad[1:-1], pad[-1] = 0, in_core, 0
        d_core = np.diff(pad)
        c_starts = np.flatnonzero(d_core == 1)
        c_ends = np.flatnonzero(d_core == -1)
        if len(c_starts) == 0:
            return 0, 0, np.empty(0, dtype=np.float64)
        ext_bursts: List[List[int]] = []
        for st, en in zip(c_starts, c_ends):
            s_i, e_i = int(st), int(en)
            if (e_i - s_i + 1) < min_core_spikes:
                continue
            while s_i > 0 and isis_all[s_i - 1] <= thresh:
                s_i -= 1
            while e_i < n - 1 and isis_all[e_i] <= thresh:
                e_i += 1
            if ext_bursts and s_i <= ext_bursts[-1][1]:
                ext_bursts[-1][1] = max(ext_bursts[-1][1], e_i)
            else:
                ext_bursts.append([s_i, e_i])
        counts, durs = [], []
        for s_i, e_i in ext_bursts:
            cnt = e_i - s_i + 1
            if cnt >= min_spikes:
                counts.append(cnt)
                durs.append(float(times[e_i] - times[s_i]))
        if not counts:
            return 0, 0, np.empty(0, dtype=np.float64)
        return len(counts), int(sum(counts)), np.asarray(durs, dtype=np.float64)
    return _detect_bursts_isi(times, max_isi=default_isi, min_spikes=min_spikes)


NETWORK_BURST_PRESETS: Dict[str, Dict[str, float]] = {
    "cortical": {
        "bin_sec": 0.010,
        "sigma_sec": 0.025,
        "peak_sd": 4.5,
        "edge_sd": 1.5,
        "min_ibi": 0.100,
    },
    "organoid": {
        "bin_sec": 0.020,
        "sigma_sec": 0.100,
        "peak_sd": 4.0,
        "edge_sd": 1.25,
        "min_ibi": 0.250,
    },
}


def detect_network_bursts(
    spikes_by_channel: Dict[str, np.ndarray],
    t_start: float,
    t_end: float,
    max_isi: float = 0.100,
    min_spikes: int = 20,
    min_channel_frac: float = 0.25,
    min_channels: int = 3,
    n_total_channels: Optional[int] = None,
    method: str = "envelope",
    bin_sec: Optional[float] = None,
    sigma_sec: Optional[float] = None,
    peak_sd: Optional[float] = None,
    edge_sd: Optional[float] = None,
    min_ibi: Optional[float] = None,
    preset: Optional[str] = None,
) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Axion Neural Metric Tool / HESI NeuTox synchronized Network Burst detector.

    Parameters
    ----------
    method : {'envelope', 'isi'}, default 'envelope'
        - ``'envelope'`` (recommended): Adaptive Gaussian-smoothed population firing-rate
          envelope thresholded against both the robust empirical baseline MAD and the exact
          analytical asynchronous Poisson null SD ``sqrt(lambda / (2 * sqrt(pi) * sigma_sec))``.
          Scale-invariant across 16-, 64-, and 4,096-channel arrays (zero false positives on
          high-rate asynchronous Poisson firing).
        - ``'isi'``: Legacy fixed pooled-ISI thresholding (``<= max_isi``). Emits a warning if
          the pooled firing rate exceeds ``1 / (2 * max_isi)``, where fixed ISI collapses
          asynchronous firing into giant false network bursts.
    n_total_channels : int, optional
        Total electrode count of the well (e.g., 16 or 64) used as the denominator for
        ``min_channel_frac`` (matching Axion NMT's % participating electrodes definition).
        Falls back to active channels in ``[t_start, t_end)`` when None.
    preset : {'cortical', 'organoid'}, optional
        Envelope smoothing & merge preset (default ``'cortical'``: ``bin_sec=0.010,
        sigma_sec=0.025, peak_sd=4.5, edge_sd=1.5, min_ibi=0.100``). Pass ``'organoid'``
        (``bin_sec=0.020, sigma_sec=0.100, peak_sd=4.0, edge_sd=1.25, min_ibi=0.250``) for
        slow 1–4 s human cortical organoid / 3D spheroid network bursts whose sparser
        intra-burst firing would fragment under 25 ms smoothing. Any explicitly supplied
        ``bin_sec`` / ``sigma_sec`` / ``peak_sd`` / ``edge_sd`` / ``min_ibi`` overrides the preset.

    Returns ``(n_net_bursts, n_spikes_in_net_bursts, durations_sec, ibis_sec)``.
    """
    if method not in ("envelope", "isi"):
        raise ValueError(f"Unsupported network burst method={method!r}; choose 'envelope' or 'isi'.")
    preset_key = "cortical" if preset is None else str(preset).strip().lower()
    if preset_key not in NETWORK_BURST_PRESETS:
        raise ValueError(
            f"Unsupported network burst preset={preset!r}; choose one of {sorted(NETWORK_BURST_PRESETS.keys())}."
        )
    p_cfg = NETWORK_BURST_PRESETS[preset_key]
    bin_sec_v = p_cfg["bin_sec"] if bin_sec is None else float(bin_sec)
    sigma_sec_v = p_cfg["sigma_sec"] if sigma_sec is None else float(sigma_sec)
    peak_sd_v = p_cfg["peak_sd"] if peak_sd is None else float(peak_sd)
    edge_sd_v = p_cfg["edge_sd"] if edge_sd is None else float(edge_sd)
    min_ibi_v = p_cfg["min_ibi"] if min_ibi is None else float(min_ibi)

    dur = float(t_end - t_start)
    if dur <= 0.0:
        return 0, 0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    t_parts: List[np.ndarray] = []
    c_parts: List[np.ndarray] = []
    active_ch_count = 0
    for ch_i, (_, raw_ts) in enumerate(sorted(spikes_by_channel.items())):
        ts = _ensure_sorted_spikes(raw_ts)
        lo = int(np.searchsorted(ts, t_start, side="left"))
        hi = int(np.searchsorted(ts, t_end, side="left"))
        if hi > lo:
            seg = ts[lo:hi]
            t_parts.append(seg)
            c_parts.append(np.full(seg.size, ch_i, dtype=np.int32))
            active_ch_count += 1

    ch_denom = int(n_total_channels) if n_total_channels is not None else active_ch_count
    req_ch = max(int(min_channels), int(np.ceil(min_channel_frac * ch_denom)))
    if active_ch_count < req_ch or not t_parts:
        return 0, 0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    all_t = np.concatenate(t_parts)
    all_c = np.concatenate(c_parts)
    order = np.argsort(all_t, kind="mergesort")
    all_t = all_t[order]
    all_c = all_c[order]

    if all_t.size < min_spikes:
        return 0, 0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    candidate_spans: List[Tuple[int, int]] = []
    if method == "isi":
        pooled_rate = float(all_t.size) / dur
        if pooled_rate > 0.5 / max(max_isi, 1e-6):
            warnings.warn(
                f"detect_network_bursts(method='isi'): pooled firing rate ({pooled_rate:.1f} Hz) "
                f"exceeds 1/(2*max_isi) ({0.5 / max_isi:.1f} Hz); fixed-ISI pooling can merge "
                "asynchronous spikes into false network bursts. Use method='envelope'.",
                UserWarning,
                stacklevel=2,
            )
        in_run = (np.diff(all_t) <= max_isi).astype(np.int8)
        padded = np.empty(len(in_run) + 2, dtype=np.int8)
        padded[0], padded[1:-1], padded[-1] = 0, in_run, 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        candidate_spans = [(int(st), int(en)) for st, en in zip(starts, ends)]
    else:
        n_bins = max(int(np.ceil(dur / bin_sec_v)), 4)
        b_idx = np.clip(((all_t - t_start) / bin_sec_v).astype(np.int64), 0, n_bins - 1)
        rate_binned = np.bincount(b_idx, minlength=n_bins).astype(np.float64) / bin_sec_v

        # Normalized Gaussian smoothing kernel (area = 1)
        sig_bins = max(sigma_sec_v / bin_sec_v, 0.5)
        rad = max(int(np.ceil(4.0 * sig_bins)), 1)
        kx = np.arange(-rad, rad + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (kx / sig_bins) ** 2)
        kern /= np.sum(kern)
        env = np.convolve(rate_binned, kern, mode="same")

        # Exact analytical SD of Gaussian-smoothed homogeneous Poisson process with rate lambda:
        # Var(R(t)) = lambda * sum(kern^2) / bin_sec  (exact discrete equivalent of lambda / (2*sqrt(pi)*sigma))
        mean_rate = float(all_t.size) / dur
        sigma_pois = float(np.sqrt(mean_rate * float(np.sum(kern * kern)) / bin_sec_v))
        med_rate = float(np.median(env))
        q10_rate = float(np.percentile(env, 10.0))

        # High-duty-cycle epileptiform guard (>50% time bursting): under homogeneous asynchronous
        # Poisson firing, med_rate - q10_rate ~ 1.28 * sigma_pois (never > 2.5 * sigma_pois),
        # whereas sustained >50% duty-cycle bursts push med_rate into the burst plateau while q10
        # remains on the quiet inter-burst floor.
        if (med_rate - q10_rate) > 2.5 * max(sigma_pois, 1e-6):
            bg_mask = env <= (q10_rate + 1.5 * sigma_pois)
            bg_vals = env[bg_mask]
            base_rate = float(np.median(bg_vals)) if bg_vals.size >= 4 else q10_rate
            mad_sd = float(1.4826 * np.median(np.abs(bg_vals - base_rate))) if bg_vals.size >= 4 else 0.0
        else:
            base_rate = med_rate
            mad_sd = float(1.4826 * np.median(np.abs(env - med_rate)))

        noise_sd = max(mad_sd, sigma_pois, 1e-6)
        peak_thresh = base_rate + peak_sd_v * noise_sd
        edge_thresh = base_rate + edge_sd_v * noise_sd

        above = (env >= edge_thresh).astype(np.int8)
        pad = np.empty(n_bins + 2, dtype=np.int8)
        pad[0], pad[1:-1], pad[-1] = 0, above, 0
        d_ab = np.diff(pad)
        b_starts = np.flatnonzero(d_ab == 1)
        b_ends = np.flatnonzero(d_ab == -1)

        # Keep regions reaching peak_thresh and merge adjacent regions separated by < min_ibi
        raw_intervals: List[List[float]] = []
        for bs, be in zip(b_starts, b_ends):
            if float(np.max(env[bs:be])) >= peak_thresh:
                ts_lo = t_start + bs * bin_sec_v
                ts_hi = min(t_end, t_start + be * bin_sec_v)
                if raw_intervals and (ts_lo - raw_intervals[-1][1]) < min_ibi_v:
                    raw_intervals[-1][1] = ts_hi
                else:
                    raw_intervals.append([ts_lo, ts_hi])

        for ts_lo, ts_hi in raw_intervals:
            st = int(np.searchsorted(all_t, ts_lo, side="left"))
            en = int(np.searchsorted(all_t, ts_hi, side="right")) - 1
            if en >= st:
                candidate_spans.append((st, en))

    nb_durs: List[float] = []
    nb_starts: List[float] = []
    nb_spikes_total = 0
    for st, en in candidate_spans:
        cnt = int(en - st + 1)
        if cnt < min_spikes:
            continue
        n_uniq_ch = int(np.unique(all_c[st : en + 1]).size)
        if n_uniq_ch >= req_ch:
            nb_durs.append(float(all_t[en] - all_t[st]))
            nb_starts.append(float(all_t[st]))
            nb_spikes_total += cnt

    if not nb_durs:
        return 0, 0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    durs_arr = np.asarray(nb_durs, dtype=np.float64)
    ibis_arr = np.diff(np.asarray(nb_starts, dtype=np.float64)) if len(nb_starts) >= 2 else np.empty(0, dtype=np.float64)
    return len(nb_durs), nb_spikes_total, durs_arr, ibis_arr


def extract_window_features_from_unit(
    spikes_by_channel: Dict[str, np.ndarray],
    duration_sec: float,
    window_sec: float = 30.0,
    n_total_channels: Optional[int] = None,
    max_corr_channels: int = 64,
    burst_method: str = "isi",
    include_network_features: bool = False,
    sttc_dt_sec: float = 0.050,
    min_active_rate_hz: float = 0.0,
    t_start: float = 0.0,
    network_burst_kwargs: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Extract spike-train features across non-overlapping `window_sec` windows for one well/culture.

    Each window is computed strictly independently (top `max_corr_channels` for pairwise
    correlation / STTC are selected within each window, avoiding any cross-window lookahead).

    Parameters
    ----------
    burst_method : {'isi', 'max_interval', 'log_isi'}, default 'isi'
        Single-electrode burst detector: fixed 100 ms ISI (default, preserves pre-registered
        Part 2 compatibility), Axion/NeuroExplorer MaxInterval, or Pasquale (2010) adaptive Log-ISI.
    include_network_features : bool, default False
        If True, appends 6 field-standard seizure-liability / HESI NeuTox (AIMS #NU01) biomarkers
        (``EXTENDED_WINDOW_FEATURE_NAMES``): exact Cutts & Eglen (2014) pairwise ``mean_pair_sttc_50ms``
        plus network burst rate (NBF), duration (NBD), mean spikes per network burst (#spikes/NB),
        spike fraction, and IBI CV.
    min_active_rate_hz : float, default 0.0
        Minimum per-channel firing rate (Hz) required for a channel to count as active in
        ``n_active_ch``, ``mfr_active_hz``, and single-electrode burst metrics. Default ``0.0``
        counts any channel with ``>= 1`` spike in the window; pass ``5.0 / 60.0`` (5 spikes/min)
        to match the Clements et al. (Nov 2026) HESI NeuTox / AIMS #NU01 active-electrode definition.
    t_start : float, default 0.0
        Start timestamp (seconds) of the first window; windows span ``[t_start, t_start + duration_sec)``
        so sliced drug epochs or offset NWB/MaxWell recordings never generate empty leading windows.
    network_burst_kwargs : dict, optional
        Optional keyword arguments forwarded to :func:`detect_network_bursts` when
        ``include_network_features=True`` (e.g. ``{"preset": "organoid"}`` for slow 3D organoid
        network bursts, or custom ``sigma_sec`` / ``min_ibi`` / ``min_channel_frac``).
    """
    if burst_method not in ("isi", "max_interval", "log_isi"):
        raise ValueError(f"Unsupported burst_method={burst_method!r}; choose 'isi', 'max_interval', or 'log_isi'.")
    if min_active_rate_hz < 0.0 or not np.isfinite(min_active_rate_hz):
        raise ValueError(f"min_active_rate_hz must be finite and >= 0, got {min_active_rate_hz}")
    if not np.isfinite(t_start):
        raise ValueError(f"t_start must be finite, got {t_start}")
    if window_sec <= 0.0 or not np.isfinite(window_sec):
        raise ValueError(f"window_sec must be finite and > 0, got {window_sec}")

    cols_out = ["window_idx"] + (EXTENDED_WINDOW_FEATURE_NAMES if include_network_features else WINDOW_FEATURE_NAMES)
    n_windows = int(max(duration_sec, 0.0) // window_sec)
    if n_windows <= 0:
        return pd.DataFrame(columns=cols_out)

    channels = sorted(spikes_by_channel.keys())
    sorted_spikes = {ch: _ensure_sorted_spikes(spikes_by_channel[ch]) for ch in channels}
    n_ch_denom = n_total_channels if n_total_channels is not None else max(len(channels), 1)
    n_bins = int(round(window_sec / 0.100))

    rows = []
    for w_idx in range(n_windows):
        t0 = float(t_start) + w_idx * window_sec
        t1 = t0 + window_sec

        active_rates = []
        isi_cvs = []
        burst_rates = []
        burst_durs_all: List[np.ndarray] = []
        total_spikes = 0
        total_burst_spikes = 0
        pop_counts = np.zeros(n_bins, dtype=np.float64)
        win_ch_segs: List[Tuple[int, np.ndarray]] = []
        win_spikes_dict: Dict[str, np.ndarray] = {}

        for ch in channels:
            ts = sorted_spikes[ch]
            lo = int(np.searchsorted(ts, t0, side="left"))
            hi = int(np.searchsorted(ts, t1, side="left"))
            if hi <= lo:
                continue
            seg = ts[lo:hi]
            win_spikes_dict[ch] = seg
            cnt = len(seg)
            total_spikes += cnt
            ch_rate = cnt / window_sec
            if ch_rate >= min_active_rate_hz:
                active_rates.append(ch_rate)

            if cnt >= 2:
                win_ch_segs.append((cnt, seg))

            if cnt >= 3:
                isis = np.diff(seg)
                m_isi = float(np.mean(isis))
                if m_isi > 0:
                    isi_cvs.append(float(np.std(isis, ddof=1) / m_isi))

            if ch_rate >= min_active_rate_hz:
                if burst_method == "isi":
                    nb, nbs, durs = _detect_bursts_isi(seg, max_isi=0.100, min_spikes=5)
                elif burst_method == "max_interval":
                    nb, nbs, durs = detect_bursts_max_interval(seg)
                else:
                    nb, nbs, durs = detect_bursts_log_isi(seg)

                burst_rates.append(nb * (60.0 / window_sec))
                total_burst_spikes += nbs
                if len(durs) > 0:
                    burst_durs_all.append(durs)

            b_idx = np.clip(np.floor((seg - t0) / 0.100 + 1e-12).astype(np.int64), 0, n_bins - 1)
            pop_counts += np.bincount(b_idx, minlength=n_bins)

        n_active = len(active_rates)
        mfr_all = total_spikes / (window_sec * n_ch_denom)
        mfr_active = float(np.mean(active_rates)) if n_active > 0 else 0.0
        isi_cv_med = float(np.median(isi_cvs)) if isi_cvs else np.nan
        burst_rate_mean = float(np.mean(burst_rates)) if burst_rates else 0.0
        mean_burst_dur = (
            float(np.mean(np.concatenate(burst_durs_all))) if burst_durs_all else 0.0
        )
        frac_burst = (total_burst_spikes / total_spikes) if total_spikes > 0 else 0.0

        pop_mean = float(np.mean(pop_counts))
        fano = float(np.var(pop_counts, ddof=1) / pop_mean) if pop_mean > 0 else 0.0

        # Always sort by within-window spike count descending so both pairwise correlation
        # and top-32 STTC select the genuinely most active channels (not alphabetical order).
        win_ch_segs.sort(key=lambda item: item[0], reverse=True)
        corr_segs = win_ch_segs[:max_corr_channels]

        mat_rows = []
        for _, seg in corr_segs:
            b_idx = np.clip(np.floor((seg - t0) / 0.100 + 1e-12).astype(np.int64), 0, n_bins - 1)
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

        row: Dict[str, float] = {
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
        }

        if include_network_features:
            # Pairwise STTC over top-active channels (bounded to <=32 channels for O(C^2) speed)
            sttc_segs = [seg for _, seg in corr_segs[: min(len(corr_segs), 32)]]
            if len(sttc_segs) >= 2:
                sttc_vals = []
                for i_c in range(len(sttc_segs)):
                    for j_c in range(i_c + 1, len(sttc_segs)):
                        sv = compute_sttc(sttc_segs[i_c], sttc_segs[j_c], t0, t1, dt=sttc_dt_sec)
                        if np.isfinite(sv):
                            sttc_vals.append(sv)
                mean_sttc = float(np.mean(sttc_vals)) if sttc_vals else 0.0
            else:
                mean_sttc = 0.0

            nb_kw = dict(network_burst_kwargs or {})
            nb_kw.setdefault("n_total_channels", n_total_channels)
            n_nb, n_nb_sp, nb_durs, nb_ibis = detect_network_bursts(
                win_spikes_dict,
                t_start=t0,
                t_end=t1,
                **nb_kw,
            )
            nb_rate = float(n_nb * (60.0 / window_sec))
            nb_dur = float(np.mean(nb_durs)) if nb_durs.size > 0 else 0.0
            nb_spikes_per_burst = float(n_nb_sp / n_nb) if n_nb > 0 else 0.0
            nb_frac = float(n_nb_sp / total_spikes) if total_spikes > 0 else 0.0
            if nb_ibis.size >= 2 and float(np.mean(nb_ibis)) > 0:
                nb_ibi_cv = float(np.std(nb_ibis, ddof=1) / np.mean(nb_ibis))
            else:
                nb_ibi_cv = float("nan")

            row["mean_pair_sttc_50ms"] = mean_sttc
            row["net_burst_rate_per_min"] = nb_rate
            row["net_burst_dur_sec"] = nb_dur
            row["mean_spikes_per_net_burst"] = nb_spikes_per_burst
            row["frac_spikes_in_net_burst"] = nb_frac
            row["net_burst_ibi_cv"] = nb_ibi_cv

        rows.append(row)
    return pd.DataFrame(rows)


class GroupedMEACV(BaseCrossValidator):
    """Scikit-learn-compatible leakage-free cross-validation splitter for hierarchical MEA data.

    Inherits ``sklearn.model_selection.BaseCrossValidator`` so it works directly inside
    ``cross_val_score``, ``cross_validate``, ``GridSearchCV``, and nested CV pipelines.

    Modes:
      - ``'random_leaky'``: StratifiedKFold ignoring group IDs (Rung 1 leakage baseline).
      - ``'group_kfold'``: StratifiedGroupKFold (falling back to GroupKFold on ValueError)
        asserting ZERO group overlap between train and test folds on every split.
      - ``'leave_one_group_out'``: LeaveOneGroupOut asserting ZERO group overlap on every split.

    Multi-factor crossed grouping:
      ``groups`` may be either a 1D array of group labels OR a 2D array ``(n_samples, n_axes)``
      (e.g., ``[plate_id, chemical_id]``). When 2D, folds partition along axis 0 and any training
      row sharing a group ID with the test fold on ANY secondary axis ``1..n_axes-1`` is pruned,
      guaranteeing strict zero overlap simultaneously across all specified experimental axes.
      For plate-nested controls that legitimately appear on every plate (e.g., ``'DMSO'``,
      ``'Vehicle'``), pass ``exempt_secondary_values=['DMSO']`` so vehicle controls are NOT
      pruned from training while all crossed test chemicals remain strictly held out.
    """

    def __init__(
        self,
        mode: str = "group_kfold",
        n_splits: int = 5,
        random_state: int = 42,
        exempt_secondary_values: Optional[Sequence[Any]] = None,
    ):
        if mode not in ("random_leaky", "group_kfold", "leave_one_group_out"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.n_splits = n_splits
        self.random_state = random_state
        self.exempt_secondary_values = exempt_secondary_values
        self.last_split_retained_fracs_: List[float] = []

    def _normalize_groups(self, groups: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if groups is None:
            raise ValueError(f"groups must be provided for mode='{self.mode}'")
        arr = np.asarray(groups)
        if arr.ndim not in (1, 2) or (arr.ndim == 2 and arr.shape[1] < 1):
            raise ValueError(f"groups must be 1D or 2D, got shape {arr.shape}")
        if np.any(pd.isna(arr)):
            raise ValueError(
                "groups contains missing (NaN/None) values; drop or impute missing group IDs before splitting."
            )
        if arr.ndim == 1:
            return arr, None
        primary = arr[:, 0]
        secondary = arr[:, 1:] if arr.shape[1] > 1 else None
        return primary, secondary

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        if self.mode == "random_leaky":
            return int(self.n_splits)
        if groups is None:
            if self.mode == "group_kfold":
                return int(self.n_splits)
            raise ValueError("groups must be provided to determine n_splits for leave_one_group_out")
        primary, _ = self._normalize_groups(groups)
        n_unique = int(len(np.unique(primary)))
        if self.mode == "leave_one_group_out":
            return n_unique
        return min(int(self.n_splits), n_unique)

    def _iter_test_indices(self, X: Any = None, y: Any = None, groups: Any = None):
        # Not used directly because split() handles multi-axis crossed training-set pruning.
        for _, te in self.split(X, y, groups):
            yield te

    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        self.last_split_retained_fracs_ = []
        if self.mode == "random_leaky":
            if y is not None:
                try:
                    skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
                    for tr, te in skf.split(X, y):
                        self.last_split_retained_fracs_.append(1.0)
                        yield tr, te
                    return
                except ValueError:
                    pass
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            for tr, te in kf.split(X, y):
                self.last_split_retained_fracs_.append(1.0)
                yield tr, te
            return

        primary, secondary = self._normalize_groups(groups)
        n_unique_groups = len(np.unique(primary))

        if self.mode == "leave_one_group_out":
            splitter = LeaveOneGroupOut()
            raw_splits = list(splitter.split(X, y, primary))
        else:
            k = min(self.n_splits, n_unique_groups)
            if k < 2:
                raise ValueError(f"Need at least 2 unique groups for GroupKFold, got {n_unique_groups}")
            try:
                splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=self.random_state)
                raw_splits = list(splitter.split(X, y, primary))
            except ValueError:
                warnings.warn(
                    f"StratifiedGroupKFold failed for k={k}; falling back to unstratified GroupKFold.",
                    UserWarning,
                    stacklevel=2,
                )
                splitter = GroupKFold(n_splits=k)
                raw_splits = list(splitter.split(X, y, primary))

        y_arr = np.asarray(y) if y is not None else None
        exempt_set = set(self.exempt_secondary_values) if self.exempt_secondary_values is not None else set()
        n_classes_all = len(np.unique(y_arr)) if y_arr is not None else 0

        for fold_i, (tr, te) in enumerate(raw_splits):
            tr_idx = np.asarray(tr, dtype=np.int64)
            te_idx = np.asarray(te, dtype=np.int64)
            n_tr_primary = int(len(tr_idx))

            # Multi-factor crossed holdout: prune train rows sharing any non-exempt secondary group ID with test
            if secondary is not None:
                keep = np.ones(len(tr_idx), dtype=bool)
                for ax in range(secondary.shape[1]):
                    te_vals = set(secondary[te_idx, ax].tolist()) - exempt_set
                    if te_vals:
                        keep &= np.array([v not in te_vals for v in secondary[tr_idx, ax]], dtype=bool)
                tr_idx = tr_idx[keep]
                if len(tr_idx) == 0:
                    raise RuntimeError(
                        f"Crossed multi-axis holdout pruned all training rows on fold {fold_i}; "
                        "experimental design has complete confounding across specified axes."
                    )
                if y_arr is not None and n_classes_all >= 2 and len(np.unique(y_arr[tr_idx])) < 2:
                    raise RuntimeError(
                        f"Crossed multi-axis holdout pruned fold {fold_i} training labels down to <2 classes. "
                        "If a plate-nested control (e.g. 'DMSO', 'Vehicle') appears on every plate on a "
                        "secondary axis, pass exempt_secondary_values=['DMSO'] or use plate-scoped control IDs."
                    )
            retained_frac = float(len(tr_idx) / max(n_tr_primary, 1))
            self.last_split_retained_fracs_.append(retained_frac)

            # Hard leakage invariant on EVERY grouping axis (excluding explicitly exempt controls on secondary axes)
            tr_g0 = set(primary[tr_idx].tolist())
            te_g0 = set(primary[te_idx].tolist())
            overlap0 = tr_g0.intersection(te_g0)
            if overlap0:
                raise RuntimeError(f"Group leakage detected on primary axis! Overlapping groups: {overlap0}")
            if secondary is not None:
                for ax in range(secondary.shape[1]):
                    ov = (
                        set(secondary[tr_idx, ax].tolist()).intersection(set(secondary[te_idx, ax].tolist()))
                        - exempt_set
                    )
                    if ov:
                        raise RuntimeError(
                            f"Crossed group leakage detected on axis {ax + 1}! Overlapping groups: {ov}"
                        )

            if y_arr is not None and self.mode == "group_kfold" and len(np.unique(y_arr[te_idx])) < 2:
                warnings.warn(
                    f"GroupedMEACV fold {fold_i} has <2 unique classes in test set; fold AUROC will be NaN.",
                    UserWarning,
                    stacklevel=2,
                )
            yield tr_idx, te_idx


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
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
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
    """Generate unit-preserving label permutations (exact 2^U enumeration for <=6 paired binary units)."""
    if n_permutations <= 0:
        return [], "none"

    if not unit_pure:
        unit_indices = [np.where(inv_idx == i)[0] for i in range(n_units)]
        unit_unique_vals = [np.unique(y[idx_i]) for idx_i in unit_indices]
        all_binary = all(len(u) <= 2 for u in unit_unique_vals)
        if all_binary and n_units <= 6 and (2 ** n_units) <= n_permutations:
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
                    # Bijectively permute class labels within the unit so repeated rows/windows
                    # sharing the same (unit, class) stay grouped together (generalizes binary flip).
                    perm_vals = rng.permutation(u_vals)
                    lut = dict(zip(u_vals.tolist(), perm_vals.tolist()))
                    y_p[idx_i] = np.array([lut[v] for v in y[idx_i].tolist()], dtype=y.dtype)
            perms.append(y_p)
        return perms, "monte_carlo_paired"

    rng = np.random.default_rng(seed)
    unit_labels = np.array([y[inv_idx == i][0] for i in range(n_units)])
    perms = [rng.permutation(unit_labels)[inv_idx] for _ in range(n_permutations)]
    return perms, "monte_carlo_unit"


def _predict_probs_aligned(clf: Any, X_te: np.ndarray, n_classes: int) -> np.ndarray:
    """Extract class probabilities aligned to 0..n_classes-1 (supports predict_proba or decision_function)."""
    if hasattr(clf, "predict_proba"):
        probs_raw = clf.predict_proba(X_te)
    elif hasattr(clf, "decision_function"):
        dec = np.asarray(clf.decision_function(X_te), dtype=np.float64)
        if dec.ndim == 1:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(dec, -40.0, 40.0)))
            probs_raw = np.column_stack([1.0 - p1, p1])
        else:
            dec = dec - np.max(dec, axis=1, keepdims=True)
            ex = np.exp(dec)
            probs_raw = ex / np.sum(ex, axis=1, keepdims=True)
    else:
        raise TypeError(f"Estimator {type(clf).__name__} must implement predict_proba or decision_function.")

    probs = np.zeros((len(X_te), n_classes), dtype=np.float64)
    for j, c_idx in enumerate(clf.classes_):
        probs[:, int(c_idx)] = probs_raw[:, j]
    return probs


def evaluate_cv_rung(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    splitter: GroupedMEACV,
    group_col: Optional[Union[str, Sequence[str]]] = None,
    perm_unit_col: Optional[str] = None,
    n_permutations: int = 100,
    seed: int = 20261218,
    dataset_name: str = "",
    task_name: str = "",
    rung_name: str = "",
    clf_names: Optional[Sequence[str]] = None,
    perm_counts_by_clf: Optional[Dict[str, int]] = None,
    estimators: Optional[Dict[str, BaseEstimator]] = None,
    inner_param_grids: Optional[Dict[str, Dict[str, Sequence[Any]]]] = None,
    inner_n_splits: int = 3,
) -> pd.DataFrame:
    """Evaluate classifiers on one leakage-ladder rung + per-classifier permutation nulls.

    Supports:
      - Custom user classifiers/pipelines via ``estimators={name: estimator}`` (defaults to the
        3 pre-registered classifiers when None).
      - Multi-axis crossed group holdouts via ``group_col=["plate_id", "chem_canon"]``.
      - Leakage-free nested Group-CV hyperparameter tuning via ``inner_param_grids``.
    """
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str).to_numpy())
    n_classes = len(le.classes_)
    X = df[list(feature_cols)].to_numpy(dtype=np.float64)

    if group_col is None:
        groups = None
        primary_groups = None
    elif isinstance(group_col, str):
        if df[group_col].isna().any():
            raise ValueError(
                f"Grouping column {group_col!r} contains missing (NaN/None) values; "
                "drop or impute missing group IDs before calling evaluate_cv_rung."
            )
        groups = df[group_col].astype(str).to_numpy()
        primary_groups = groups
    else:
        gcols = list(group_col)
        for c in gcols:
            if df[c].isna().any():
                raise ValueError(
                    f"Grouping column {c!r} contains missing (NaN/None) values; "
                    "drop or impute missing group IDs before calling evaluate_cv_rung."
                )
        groups = np.column_stack([df[c].astype(str).to_numpy() for c in gcols])
        primary_groups = groups[:, 0]

    if perm_unit_col is not None:
        if df[perm_unit_col].isna().any():
            raise ValueError(
                f"Permutation unit column {perm_unit_col!r} contains missing (NaN/None) values."
            )
        perm_units = df[perm_unit_col].astype(str).to_numpy()
    else:
        perm_units = primary_groups if primary_groups is not None else np.arange(len(df)).astype(str)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        splits = list(splitter.split(X, y, groups))
    retained_fracs = list(getattr(splitter, "last_split_retained_fracs_", []))
    if not retained_fracs:
        retained_fracs = [float(len(tr) / max(len(X) - len(te), 1)) for tr, te in splits]
    train_retained_frac_mean = float(np.mean(retained_fracs)) if retained_fracs else float("nan")
    train_retained_frac_min = float(np.min(retained_fracs)) if retained_fracs else float("nan")

    if estimators is not None:
        clf_map: Dict[str, Tuple[BaseEstimator, bool]] = {
            name: (est, isinstance(est, Pipeline)) for name, est in estimators.items()
        }
        selected = list(clf_names) if clf_names is not None else list(clf_map.keys())
    else:
        all_clfs = build_preregistered_classifiers(random_state=42)
        clf_map = {name: (pipe.named_steps["clf"], False) for name, pipe in all_clfs.items()}
        selected = list(clf_names) if clf_names is not None else list(clf_map.keys())

    # Precompute fold-wise imputed & scaled X once (X does not depend on y);
    # keep_empty_features=True prevents silent dimensionality drops on all-NaN MEA burst features
    scaled_folds = []
    for tr, te in splits:
        prep = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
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

    def _fit_one(
        base_est: BaseEstimator,
        is_pipe: bool,
        tr: np.ndarray,
        X_tr_s: np.ndarray,
        y_tr: np.ndarray,
        pgrid: Optional[Dict[str, Sequence[Any]]],
    ) -> Tuple[BaseEstimator, bool]:
        """Fit estimator on outer training fold. Returns (fitted_estimator, expects_raw_X_eval).

        When ``pgrid`` is provided for a non-Pipeline estimator, wraps it in an inside-fold
        ``Pipeline(SimpleImputer -> StandardScaler -> clf)`` and runs ``GridSearchCV`` on raw
        ``X[tr]`` so inner validation folds NEVER leak preprocessing statistics into inner training.
        """
        est = clone(base_est)
        if pgrid:
            scoring = "roc_auc_ovr" if n_classes > 2 else "roc_auc"
            if is_pipe:
                gs_est = est
                gs_grid = pgrid
            else:
                gs_est = Pipeline([
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scaler", StandardScaler()),
                    ("clf", est),
                ])
                gs_grid = {
                    (k if "__" in k else f"clf__{k}"): v for k, v in pgrid.items()
                }
            X_fit_raw = X[tr]
            if primary_groups is not None and len(np.unique(primary_groups[tr])) >= 2:
                k_in = min(inner_n_splits, int(len(np.unique(primary_groups[tr]))))
                inner_cv = GroupedMEACV(
                    "group_kfold",
                    n_splits=k_in,
                    random_state=42,
                    exempt_secondary_values=splitter.exempt_secondary_values,
                )
                gs = GridSearchCV(gs_est, gs_grid, cv=inner_cv, scoring=scoring, refit=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    gs.fit(X_fit_raw, y_tr, groups=groups[tr])
                return gs.best_estimator_, True
            else:
                min_cls = int(np.min(np.unique(y_tr, return_counts=True)[1]))
                k_in = max(2, min(inner_n_splits, min_cls))
                inner_cv = StratifiedKFold(n_splits=k_in, shuffle=True, random_state=42)
                gs = GridSearchCV(gs_est, gs_grid, cv=inner_cv, scoring=scoring, refit=True)
                gs.fit(X_fit_raw, y_tr)
                return gs.best_estimator_, True
        X_fit = X[tr] if is_pipe else X_tr_s
        if isinstance(est, _AdaptiveCalibratedRBFSVC) and primary_groups is not None:
            est.fit(X_fit, y_tr, groups=primary_groups[tr])
        else:
            est.fit(X_fit, y_tr)
        return est, is_pipe

    rows = []
    for clf_name in selected:
        base_clf, is_pipe = clf_map[clf_name]
        pgrid = inner_param_grids.get(clf_name) if inner_param_grids else None
        fold_aurocs = []
        fold_baccs = []
        oof_prob = np.full((len(y), n_classes), np.nan, dtype=np.float64)
        oof_pred = np.full(len(y), -1, dtype=np.int64)

        for tr, te, X_tr_s, X_te_s in scaled_folds:
            if len(np.unique(y[tr])) < 2:
                continue
            clf, eval_raw = _fit_one(base_clf, is_pipe, tr, X_tr_s, y[tr], pgrid)
            X_eval = X[te] if eval_raw else X_te_s
            probs = _predict_probs_aligned(clf, X_eval, n_classes)
            preds = clf.predict(X_eval)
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
                clf_p, eval_raw = _fit_one(base_clf, is_pipe, tr, X_tr_s, y_perm[tr], pgrid)
                X_eval = X[te] if eval_raw else X_te_s
                pr = _predict_probs_aligned(clf_p, X_eval, n_classes)
                preds_p = clf_p.predict(X_eval)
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
            "n_groups": len(np.unique(primary_groups)) if primary_groups is not None else len(y),
            "n_folds_eval": len(fold_aurocs),
            "train_retained_frac_mean": train_retained_frac_mean,
            "train_retained_frac_min": train_retained_frac_min,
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
    estimators: Optional[Dict[str, BaseEstimator]] = None,
    perm_unit_col: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluate Rung 5 cross-species transfer (train on one species, test on the other)
    with per-classifier label-permutation null distributions. Supports custom ``estimators``
    and optional unit-level permutations via ``perm_unit_col`` (preserving within-well/
    within-culture label integrity when ``train_df`` contains multiple windows per biological unit).
    """
    le = LabelEncoder()
    all_labels = pd.concat([train_df[label_col], test_df[label_col]]).astype(str)
    le.fit(all_labels)
    y_tr = le.transform(train_df[label_col].astype(str).to_numpy())
    y_te = le.transform(test_df[label_col].astype(str).to_numpy())
    n_classes = len(le.classes_)

    X_tr = train_df[list(feature_cols)].to_numpy(dtype=np.float64)
    X_te = test_df[list(feature_cols)].to_numpy(dtype=np.float64)

    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    X_tr_s = prep.fit_transform(X_tr)
    X_te_s = prep.transform(X_te)

    perm_units_tr: Optional[np.ndarray] = None
    if perm_unit_col is not None:
        if train_df[perm_unit_col].isna().any():
            raise ValueError(
                f"Permutation unit column {perm_unit_col!r} contains missing (NaN/None) values in train_df."
            )
        perm_units_tr = train_df[perm_unit_col].astype(str).to_numpy()
        unit_ids, inv_idx = np.unique(perm_units_tr, return_inverse=True)
        unit_pure = all(len(np.unique(y_tr[inv_idx == i])) == 1 for i in range(len(unit_ids)))
        n_groups_tr = int(len(unit_ids))
        if n_permutations > 0:
            y_tr_perms, perm_mode_base = _generate_unit_permutations(
                y_tr, inv_idx, n_groups_tr, unit_pure, n_permutations=n_permutations, seed=seed
            )
            perm_mode = f"{perm_mode_base}_train_label"
        else:
            y_tr_perms = []
            perm_mode = "none"
    else:
        n_groups_tr = len(y_tr)
        rng = np.random.default_rng(seed)
        y_tr_perms = [rng.permutation(y_tr) for _ in range(n_permutations)] if n_permutations > 0 else []
        perm_mode = "monte_carlo_train_label" if n_permutations > 0 else "none"

    if estimators is not None:
        clf_map = {name: (est, isinstance(est, Pipeline)) for name, est in estimators.items()}
        selected = list(clf_names) if clf_names is not None else list(clf_map.keys())
    else:
        all_clfs = build_preregistered_classifiers(random_state=42)
        clf_map = {name: (pipe.named_steps["clf"], False) for name, pipe in all_clfs.items()}
        selected = list(clf_names) if clf_names is not None else list(clf_map.keys())

    rows = []
    for clf_name in selected:
        base_clf, is_pipe = clf_map[clf_name]
        X_fit = X_tr if is_pipe else X_tr_s
        X_eval = X_te if is_pipe else X_te_s

        clf = clone(base_clf)
        if isinstance(clf, _AdaptiveCalibratedRBFSVC) and perm_units_tr is not None:
            clf.fit(X_fit, y_tr, groups=perm_units_tr)
        else:
            clf.fit(X_fit, y_tr)
        probs = _predict_probs_aligned(clf, X_eval, n_classes)
        preds = clf.predict(X_eval)
        auroc, bacc = _compute_metrics(y_te, preds, probs, n_classes)

        perm_aurocs = []
        perm_baccs = []
        for y_tr_p in y_tr_perms:
            clf_p = clone(base_clf)
            if isinstance(clf_p, _AdaptiveCalibratedRBFSVC) and perm_units_tr is not None:
                clf_p.fit(X_fit, y_tr_p, groups=perm_units_tr)
            else:
                clf_p.fit(X_fit, y_tr_p)
            pr_p = _predict_probs_aligned(clf_p, X_eval, n_classes)
            pa, pb = _compute_metrics(y_te, clf_p.predict(X_eval), pr_p, n_classes)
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
            "n_groups": n_groups_tr,
            "n_folds_eval": 1,
            "oof_auroc": auroc,
            "fold_auroc_mean": auroc,
            "fold_auroc_sd": float("nan"),
            "oof_bal_acc": bacc,
            "fold_bal_acc_mean": bacc,
            "fold_bal_acc_sd": float("nan"),
            "perm_mode": perm_mode,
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
