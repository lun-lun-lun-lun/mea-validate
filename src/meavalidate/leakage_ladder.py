"""Part 2: Reusable leakage-free MEA cross-validation splitter (`GroupedMEACV`),
spike-train sliding-window feature extractor, and 5-rung split-leakage audit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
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
    "frac_spikes_in_burst",
    "fano_100ms",
    "mean_pair_corr_100ms",
]


def _detect_bursts_isi(times: np.ndarray, max_isi: float = 0.100, min_spikes: int = 5) -> Tuple[int, int]:
    """Vectorized ISI-threshold burst detector (>=min_spikes with consecutive ISI <= max_isi).

    Returns (n_bursts, n_spikes_in_bursts).
    """
    n = len(times)
    if n < min_spikes:
        return 0, 0
    in_run = (np.diff(times) <= max_isi).astype(np.int8)
    padded = np.empty(len(in_run) + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = in_run
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    if len(starts) == 0:
        return 0, 0
    ends = np.flatnonzero(diff == -1)
    run_spikes = (ends - starts) + 1
    valid = run_spikes[run_spikes >= min_spikes]
    return int(len(valid)), int(valid.sum())


def extract_window_features_from_unit(
    spikes_by_channel: Dict[str, np.ndarray],
    duration_sec: float,
    window_sec: float = 30.0,
    n_total_channels: Optional[int] = None,
    max_corr_channels: int = 64,
    rng_seed: int = 42,
) -> pd.DataFrame:
    """Extract 8 spike-train features across non-overlapping `window_sec` windows for one well/culture."""
    n_windows = int(duration_sec // window_sec)
    if n_windows <= 0:
        return pd.DataFrame(columns=["window_idx"] + WINDOW_FEATURE_NAMES)

    channels = sorted(spikes_by_channel.keys())
    n_ch_denom = n_total_channels if n_total_channels is not None else max(len(channels), 1)
    n_bins = int(round(window_sec / 0.100))

    # Pre-select up to max_corr_channels most active channels for fast pairwise correlation
    if len(channels) > max_corr_channels:
        counts = sorted(((len(spikes_by_channel[c]), c) for c in channels), reverse=True)
        corr_channels = [c for _, c in counts[:max_corr_channels]]
    else:
        corr_channels = channels

    rows = []
    for w_idx in range(n_windows):
        t0 = w_idx * window_sec
        t1 = t0 + window_sec

        active_rates = []
        isi_cvs = []
        burst_rates = []
        total_spikes = 0
        total_burst_spikes = 0
        pop_counts = np.zeros(n_bins, dtype=np.float64)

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

            if cnt >= 3:
                isis = np.diff(seg)
                m_isi = float(np.mean(isis))
                if m_isi > 0:
                    isi_cvs.append(float(np.std(isis, ddof=1) / m_isi))

            nb, nbs = _detect_bursts_isi(seg, max_isi=0.100, min_spikes=5)
            burst_rates.append(nb * (60.0 / window_sec))
            total_burst_spikes += nbs

            # Population 100 ms bin counts
            b_idx = np.clip(((seg - t0) / 0.100).astype(np.int64), 0, n_bins - 1)
            pop_counts += np.bincount(b_idx, minlength=n_bins)

        n_active = len(active_rates)
        mfr_all = total_spikes / (window_sec * n_ch_denom)
        mfr_active = float(np.mean(active_rates)) if n_active > 0 else 0.0
        isi_cv_med = float(np.median(isi_cvs)) if isi_cvs else np.nan
        burst_rate_mean = float(np.mean(burst_rates)) if n_active > 0 else 0.0
        frac_burst = (total_burst_spikes / total_spikes) if total_spikes > 0 else 0.0

        pop_mean = float(np.mean(pop_counts))
        fano = float(np.var(pop_counts, ddof=1) / pop_mean) if pop_mean > 0 else 0.0

        # Pairwise correlation across up to max_corr_channels active channels in this window
        mat_rows = []
        for ch in corr_channels:
            ts = spikes_by_channel[ch]
            lo = int(np.searchsorted(ts, t0, side="left"))
            hi = int(np.searchsorted(ts, t1, side="left"))
            if hi - lo < 2:
                continue
            b_idx = np.clip(((ts[lo:hi] - t0) / 0.100).astype(np.int64), 0, n_bins - 1)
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
            "frac_spikes_in_burst": float(frac_burst),
            "fano_100ms": float(fano),
            "mean_pair_corr_100ms": float(pair_corr),
        })
    return pd.DataFrame(rows)


class GroupedMEACV:
    """Reusable leakage-free cross-validation splitter for hierarchical MEA pharmacology data.

    Modes:
      - 'random_leaky': StratifiedKFold ignoring group IDs (Rung 1 leakage baseline).
      - 'group_kfold': StratifiedGroupKFold (falling back to GroupKFold) asserting ZERO
        group overlap between train and test folds on every split.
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
            except Exception:
                splitter = GroupKFold(n_splits=k)
                raw_splits = list(splitter.split(X, y, groups_arr))

        for tr, te in raw_splits:
            # Hard leakage invariant: train and test groups must be strictly disjoint
            tr_g = set(groups_arr[tr].tolist())
            te_g = set(groups_arr[te].tolist())
            overlap = tr_g.intersection(te_g)
            if overlap:
                raise RuntimeError(f"Group leakage detected! Overlapping groups: {overlap}")
            yield tr, te


def build_preregistered_classifiers(random_state: int = 42) -> Dict[str, Pipeline]:
    """Return the exact 3 pre-registered classifiers wrapped in inside-fold preprocessing pipelines."""
    models = {
        "LogReg_L2": LogisticRegression(
            max_iter=1000, tol=1e-3, class_weight="balanced", random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=6, class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
        "SVM_RBF": SVC(
            kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=random_state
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


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, n_classes: int) -> Tuple[float, float]:
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    present = np.unique(y_true)
    if len(present) < 2:
        return float("nan"), bal_acc
    try:
        if n_classes == 2:
            auroc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            # Handle case where a small test fold might miss a class
            if len(present) == n_classes:
                auroc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            else:
                # Compute OvR AUROC over classes present in y_true
                per_c = []
                for c in present:
                    y_bin = (y_true == c).astype(int)
                    if 0 < y_bin.sum() < len(y_bin):
                        per_c.append(roc_auc_score(y_bin, y_prob[:, c]))
                auroc = float(np.mean(per_c)) if per_c else float("nan")
    except Exception:
        auroc = float("nan")
    return auroc, bal_acc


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
) -> pd.DataFrame:
    """Evaluate pre-registered classifiers on one leakage-ladder rung + permutation null control."""
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str).to_numpy())
    n_classes = len(le.classes_)
    X = df[list(feature_cols)].to_numpy(dtype=np.float64)
    groups = df[group_col].astype(str).to_numpy() if group_col is not None else None
    perm_units = df[perm_unit_col].astype(str).to_numpy() if perm_unit_col is not None else (
        groups if groups is not None else np.arange(len(df)).astype(str)
    )

    splits = list(splitter.split(X, y, groups))
    all_clfs = build_preregistered_classifiers(random_state=42)
    selected = list(clf_names) if clf_names is not None else list(all_clfs.keys())

    # Pre-build group-level label map for unit-preserving permutations
    unit_ids, inv_idx = np.unique(perm_units, return_inverse=True)
    # Check whether each perm_unit has a single label (standard case) or multiple (e.g. paired basal+drug culture)
    unit_pure = all(len(np.unique(y[inv_idx == i])) == 1 for i in range(len(unit_ids)))

    rows = []
    for clf_name in selected:
        pipe = all_clfs[clf_name]
        fold_aurocs = []
        fold_baccs = []
        oof_prob = np.full((len(y), n_classes), np.nan, dtype=np.float64)
        oof_pred = np.full(len(y), -1, dtype=np.int64)

        for tr, te in splits:
            if len(np.unique(y[tr])) < 2:
                continue
            pipe.fit(X[tr], y[tr])
            probs_raw = pipe.predict_proba(X[te])
            # Align predicted probability columns to full 0..n_classes-1
            probs = np.zeros((len(te), n_classes), dtype=np.float64)
            for j, c_idx in enumerate(pipe.classes_):
                probs[:, int(c_idx)] = probs_raw[:, j]
            preds = pipe.predict(X[te])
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

        # Unit-preserving label permutation null control (pre-scale X once per fold!)
        perm_aurocs = []
        perm_baccs = []
        if n_permutations > 0 and clf_name == "LogReg_L2":
            rng = np.random.default_rng(seed)
            if unit_pure:
                unit_labels = np.array([y[inv_idx == i][0] for i in range(len(unit_ids))])
            # Precompute fold-wise imputed & scaled X once (X does not change across label permutations)
            scaled_folds = []
            for tr, te in splits:
                prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
                X_tr_s = prep.fit_transform(X[tr])
                X_te_s = prep.transform(X[te])
                scaled_folds.append((tr, te, X_tr_s, X_te_s))
            perm_clf = LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", random_state=42)
            for _ in range(n_permutations):
                if unit_pure:
                    y_perm = rng.permutation(unit_labels)[inv_idx]
                else:
                    y_perm = y.copy()
                    for i in range(len(unit_ids)):
                        idx_i = np.where(inv_idx == i)[0]
                        u_vals = np.unique(y[idx_i])
                        if len(u_vals) == 2 and rng.random() < 0.5:
                            y_perm[idx_i] = np.where(y[idx_i] == u_vals[0], u_vals[1], u_vals[0])
                        elif len(u_vals) > 2:
                            y_perm[idx_i] = rng.permutation(y[idx_i])

                p_prob = np.full((len(y), n_classes), np.nan, dtype=np.float64)
                p_pred = np.full(len(y), -1, dtype=np.int64)
                for tr, te, X_tr_s, X_te_s in scaled_folds:
                    if len(np.unique(y_perm[tr])) < 2:
                        continue
                    perm_clf.fit(X_tr_s, y_perm[tr])
                    pr_raw = perm_clf.predict_proba(X_te_s)
                    pr = np.zeros((len(te), n_classes), dtype=np.float64)
                    for j, c_idx in enumerate(perm_clf.classes_):
                        pr[:, int(c_idx)] = pr_raw[:, j]
                    p_prob[te] = pr
                    p_pred[te] = perm_clf.predict(X_te_s)
                vm = p_pred >= 0
                if np.any(vm):
                    pa, pb = _compute_metrics(y_perm[vm], p_pred[vm], p_prob[vm], n_classes)
                    if np.isfinite(pa):
                        perm_aurocs.append(pa)
                    if np.isfinite(pb):
                        perm_baccs.append(pb)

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
            "fold_auroc_mean": float(np.nanmean(fold_aurocs)) if fold_aurocs else float("nan"),
            "fold_auroc_sd": float(np.nanstd(fold_aurocs, ddof=1)) if len(fold_aurocs) > 1 else float("nan"),
            "oof_bal_acc": oof_bacc,
            "fold_bal_acc_mean": float(np.nanmean(fold_baccs)) if fold_baccs else float("nan"),
            "fold_bal_acc_sd": float(np.nanstd(fold_baccs, ddof=1)) if len(fold_baccs) > 1 else float("nan"),
            "perm_auroc_mean": float(np.mean(perm_aurocs)) if perm_aurocs else float("nan"),
            "perm_auroc_p95": float(np.percentile(perm_aurocs, 95)) if perm_aurocs else float("nan"),
            "perm_bal_acc_mean": float(np.mean(perm_baccs)) if perm_baccs else float("nan"),
            "perm_p_value": (
                float((1 + np.sum(np.asarray(perm_aurocs) >= oof_auroc)) / (1 + len(perm_aurocs)))
                if perm_aurocs and np.isfinite(oof_auroc)
                else float("nan")
            ),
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
) -> pd.DataFrame:
    """Evaluate Rung 5 cross-species transfer (train on one species, test on the other)."""
    le = LabelEncoder()
    all_labels = pd.concat([train_df[label_col], test_df[label_col]]).astype(str)
    le.fit(all_labels)
    y_tr = le.transform(train_df[label_col].astype(str).to_numpy())
    y_te = le.transform(test_df[label_col].astype(str).to_numpy())
    n_classes = len(le.classes_)

    X_tr = train_df[list(feature_cols)].to_numpy(dtype=np.float64)
    X_te = test_df[list(feature_cols)].to_numpy(dtype=np.float64)

    all_clfs = build_preregistered_classifiers(random_state=42)
    rows = []
    for clf_name, pipe in all_clfs.items():
        pipe.fit(X_tr, y_tr)
        pr_raw = pipe.predict_proba(X_te)
        probs = np.zeros((len(y_te), n_classes), dtype=np.float64)
        for j, c_idx in enumerate(pipe.classes_):
            probs[:, int(c_idx)] = pr_raw[:, j]
        preds = pipe.predict(X_te)
        auroc, bacc = _compute_metrics(y_te, preds, probs, n_classes)

        perm_aurocs = []
        perm_baccs = []
        if n_permutations > 0 and clf_name == "LogReg_L2":
            rng = np.random.default_rng(seed)
            for _ in range(n_permutations):
                y_tr_p = rng.permutation(y_tr)
                pipe.fit(X_tr, y_tr_p)
                pr_r = pipe.predict_proba(X_te)
                pr_p = np.zeros((len(y_te), n_classes), dtype=np.float64)
                for j, c_idx in enumerate(pipe.classes_):
                    pr_p[:, int(c_idx)] = pr_r[:, j]
                pa, pb = _compute_metrics(y_te, pipe.predict(X_te), pr_p, n_classes)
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
            "perm_auroc_mean": float(np.mean(perm_aurocs)) if perm_aurocs else float("nan"),
            "perm_auroc_p95": float(np.percentile(perm_aurocs, 95)) if perm_aurocs else float("nan"),
            "perm_bal_acc_mean": float(np.mean(perm_baccs)) if perm_baccs else float("nan"),
            "perm_p_value": (
                float((1 + np.sum(np.asarray(perm_aurocs) >= auroc)) / (1 + len(perm_aurocs)))
                if perm_aurocs and np.isfinite(auroc)
                else float("nan")
            ),
        })
    return pd.DataFrame(rows)
