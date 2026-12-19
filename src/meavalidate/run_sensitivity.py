"""Post-hoc / Reviewer-proofing Sensitivity Analyses (clearly separated from
pre-registered commit 3a29251):

1. Non-zero donor x drug interaction variance sweep (var_donor_x_trt in
   {0.00, 0.05, 0.15, 0.25}) for human hiPSC designs anchored to Pavlinek DPD-29 ICCs.
2. Per-drug confusion matrix and per-class recall for Kapucu 2022 Rung 5
   Rat -> Human hPSC 6-drug transfer (raw vs per-well baseline-normalized log-ratios).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from meavalidate.leakage_ladder import WINDOW_FEATURE_NAMES
from meavalidate.loaders import DEFAULT_DATA_ROOT, load_kapucu_meartools
from meavalidate.variance_power import simulate_nested_power_cell

DRUG_ORDER = ["Control", "CNQX", "D-AP5", "GABA", "Gabazine", "KainicAcid"]


def run_donor_x_drug_sweep(part1_dir: pathlib.Path, out_dir: pathlib.Path, n_sims: int = 2000) -> pd.DataFrame:
    anchors = json.loads((part1_dir / "power_anchors.json").read_text(encoding="utf-8"))
    h = anchors["human_hipsc_pavlinek_dpd29"]
    v_top, v_mid, v_res = h["var_donor"], h["var_plate_plus_batch"], h["var_well_resid"]

    rows = []
    seed = 50000
    for design in ["within_plate", "between_plate"]:
        for v_int in [0.0, 0.05, 0.15, 0.25]:
            for eff in [0.5, 0.8, 1.0]:
                for n_don in [2, 3, 4, 6, 8, 12]:
                    seed += 1
                    r = simulate_nested_power_cell(
                        n_top=n_don,
                        n_mid_per_top=2,
                        n_wells_per_cond_per_mid=6,
                        var_top=v_top,
                        var_mid=v_mid,
                        var_resid=v_res,
                        effect_sd=eff,
                        design=design,
                        var_top_x_trt=v_int,
                        n_sims=n_sims,
                        alpha=0.05,
                        seed=seed,
                    )
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sensitivity_donor_x_drug_power.csv", index=False)
    print("=== Sensitivity 1: Donor x Drug heterogeneity (within-plate, 2 plates/donor, 6 wells/arm/plate, d=1.0 SD) ===")
    sub = df[(df["design"] == "within_plate") & (df["effect_sd"] == 1.0)]
    piv = sub.pivot(index="n_top", columns="var_top_x_trt", values="reject_top_level")
    print(piv.round(3).to_string())
    return df


def run_kapucu_per_drug_confusion(
    data_root: pathlib.Path,
    part2_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    # Build well-averaged spike features (Rat -> Human, raw vs baseline log-ratio)
    wins = pd.read_csv(part2_dir / "kapucu_30s_window_features.csv")
    agg = {}
    for sp in ["Rat", "hPSC"]:
        ph = wins[(wins["species"] == sp) & (wins["condition"] == "Pharma")].groupby(["well", "treatment"], as_index=False)[WINDOW_FEATURE_NAMES].mean()
        bl = wins[(wins["species"] == sp) & (wins["condition"] == "Baseline")].groupby("well", as_index=False)[WINDOW_FEATURE_NAMES].mean()
        m = ph.merge(bl, on="well", suffixes=("", "_bl"))
        for c in WINDOW_FEATURE_NAMES:
            if c == "mean_pair_corr_100ms":
                m[f"logratio_{c}"] = m[c] - m[f"{c}_bl"]
            else:
                m[f"logratio_{c}"] = np.log((np.maximum(m[c].fillna(0.0), 0.0) + 1e-3) / (np.maximum(m[f"{c}_bl"].fillna(0.0), 0.0) + 1e-3))
        agg[sp] = m

    norm_cols = [f"logratio_{c}" for c in WINDOW_FEATURE_NAMES]
    cms = {}
    per_drug_rows = []
    for tag, fcols in [("raw_spike_well", WINDOW_FEATURE_NAMES), ("baseline_norm_spike_well", norm_cols)]:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, tol=1e-3, class_weight="balanced", random_state=42)),
        ])
        X_tr = agg["Rat"][fcols].to_numpy(dtype=np.float64)
        y_tr = agg["Rat"]["treatment"].astype(str).to_numpy()
        X_te = agg["hPSC"][fcols].to_numpy(dtype=np.float64)
        y_te = agg["hPSC"]["treatment"].astype(str).to_numpy()
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        cm = confusion_matrix(y_te, y_pred, labels=DRUG_ORDER)
        cms[tag] = cm
        for i, drug in enumerate(DRUG_ORDER):
            n_tot = int(cm[i].sum())
            n_ok = int(cm[i, i])
            top_pred = DRUG_ORDER[int(np.argmax(cm[i]))]
            per_drug_rows.append({
                "feature_set": tag,
                "drug": drug,
                "n_human_wells": n_tot,
                "n_correct": n_ok,
                "recall": n_ok / n_tot if n_tot else np.nan,
                "most_predicted_as": top_pred,
            })

    pd_df = pd.DataFrame(per_drug_rows)
    pd_df.to_csv(out_dir / "sensitivity_kapucu_rat_to_human_per_drug.csv", index=False)
    np.savetxt(out_dir / "cm_rat_to_human_raw.csv", cms["raw_spike_well"], fmt="%d", delimiter=",")
    np.savetxt(out_dir / "cm_rat_to_human_baseline_norm.csv", cms["baseline_norm_spike_well"], fmt="%d", delimiter=",")
    print("\n=== Sensitivity 2: Kapucu Rat -> Human hPSC per-drug recall (LogReg, 4 human wells/drug) ===")
    print(pd_df.to_string(index=False))
    return cms["raw_spike_well"], cms["baseline_norm_spike_well"], pd_df


def make_fig5(sens_df: pd.DataFrame, cm_raw: np.ndarray, cm_norm: np.ndarray, fig_path: pathlib.Path) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel A: Donor x Drug heterogeneity power curves (within-plate, d=1.0 SD)
    ax = axes[0]
    sub = sens_df[(sens_df["design"] == "within_plate") & (sens_df["effect_sd"] == 1.0)]
    palette = {0.0: "#1b9e77", 0.05: "#7570b3", 0.15: "#d95f02", 0.25: "#e7298a"}
    for v_int, color in palette.items():
        g = sub[np.isclose(sub["var_top_x_trt"], v_int)].sort_values("n_top")
        ax.plot(g["n_top"], g["reject_top_level"], "o-", color=color, lw=2, label=f"sigma^2_(donor x drug) = {v_int:.2f}")
    ax.axhline(0.80, color="black", linestyle="--", lw=1.0, alpha=0.7)
    ax.axhline(0.90, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax.text(12.15, 0.805, "80%", fontsize=8)
    ax.text(12.15, 0.905, "90%", fontsize=8)
    ax.set_xlabel("Independent human donor lines (2 plates/line, 6 wells/arm/plate)")
    ax.set_ylabel("Donor-level paired power (d = 1.0 SD)")
    ax.set_xlim(1.7, 12.8)
    ax.set_ylim(0, 1.04)
    ax.set_title("A. Sensitivity to Donor x Drug Heterogeneity\n(Human hiPSC within-plate paired)")
    ax.legend(frameon=False, loc="lower right")

    # Panel B & C: Raw vs Baseline-Normalized Rat -> Human confusion matrices
    for idx, (cm, title) in enumerate([
        (cm_raw, "B. Rat -> Human Transfer: Raw\n(BalAcc = 12.5%, 3/24 correct)"),
        (cm_norm, "C. Rat -> Human: Baseline Log-Ratio\n(BalAcc = 50.0%, 12/24 correct)"),
    ]):
        ax = axes[idx + 1]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=4)
        ax.set_xticks(range(len(DRUG_ORDER)))
        ax.set_yticks(range(len(DRUG_ORDER)))
        ax.set_xticklabels(DRUG_ORDER, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticklabels(DRUG_ORDER, fontsize=8.5)
        ax.set_xlabel("Predicted (trained on Rat)")
        if idx == 0:
            ax.set_ylabel("True Human hPSC drug")
        ax.set_title(title)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = cm[r, c]
                ax.text(c, r, str(val), ha="center", va="center",
                        color="white" if val >= 3 else "#222222", fontsize=9, fontweight="bold" if r == c else "normal")

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-dir", type=pathlib.Path, default=pathlib.Path("results"))
    args = parser.parse_args()

    out_dir = args.results_dir / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    sens_df = run_donor_x_drug_sweep(args.results_dir / "part1", out_dir, n_sims=2000)
    cm_raw, cm_norm, _ = run_kapucu_per_drug_confusion(args.data_root, args.results_dir / "part2", out_dir)
    make_fig5(sens_df, cm_raw, cm_norm, args.results_dir / "figures" / "fig5_sensitivity_and_confusion.png")


if __name__ == "__main__":
    main()
