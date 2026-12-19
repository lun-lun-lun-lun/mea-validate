# mea-validate

[![Tests](https://github.com/lun-lun-lun-lun/mea-validate/actions/workflows/ci.yml/badge.svg)](https://github.com/lun-lun-lun-lun/mea-validate/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25409065.svg)](https://doi.org/10.5281/zenodo.25409065)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Interactive Calculator](https://img.shields.io/badge/Interactive_Calculator-GitHub_Pages-1b9e77.svg)](https://lun-lun-lun-lun.github.io/mea-validate/)

**Empirical REML variance components, nested statistical power simulations (mapped to the March 2026 FDA NAMs Draft Guidance & ISTAND `DDT-IST-000074`), and a leakage-free `GroupedMEACV` validation suite for neural microelectrode-array (MEA) pharmacology.**

> **Live interactive tool (zero install):** Open the [Interactive MEA Power & FDA Reference-Panel Calculator](https://lun-lun-lun-lun.github.io/mea-validate/) (hosted via GitHub Pages from [`docs/index.html`](docs/index.html)) to plug in your own pilot variance components or explore empirical Pavlinek 2026 and US EPA ToxCast NFA anchors.

---

## Why this repository exists

In March 2026, FDA CDER issued draft guidance (*General Considerations for the Use of New Approach Methodologies in Drug Development*, Docket `FDA-2025-D-6131`) requiring sponsors to quantify cellular, batch, plate, and donor variability and justify statistical decision rules; in November 2026, Axion BioSystems' human stem-cell neural MEA seizure-liability assay entered FDA ISTAND qualification (`DDT-IST-000074`). Yet published neural MEA studies frequently (1) treat wells on the same plate or batch as independent replicates and (2) evaluate ML drug classifiers using random time-window splits that leak well/culture identity.

All primary analyses here were **pre-registered before inspecting any outcomes** ([`PREREGISTRATION.md`](PREREGISTRATION.md), originally locked at commit `3a29251`), strictly stratified by biological preparation (never pooling human organoids with rat cortical cultures), and verified with unit tests ([`tests/`](tests/)).

---

## Headline empirical findings (see [`RESULTS.md`](RESULTS.md) for all tables & limits)

1. **~48–69% of baseline neural MEA variance sits above the well—overwhelmingly in differentiation/culture batch:**
   - **Pavlinek et al. 2026** (6 human donor organoid lines × 3 batches × 9 partially crossed plates, $N=920$): differentiation batch (`donor × batch`) explains **41.2%** of `log1p(MFR)` variance across all ages and **61.3%** at mature age (`age_DPD = 29`; median **48.3%** non-well variance).
   - **US EPA ToxCast MEA NFA** (955 DIV-12 vehicle-control wells across 166 plates & 45 culture dates): culture date (`43–56%`) + plate-within-date (`5–21%`) account for **47.1–69.0%** of baseline variance across firing rate, bursting, and synchrony (median **52.7%**).
2. **Naive well-level testing inflates false positives up to 9× nominal $\alpha = 0.05$; within-plate pairing sharply reduces required plate counts:**
   - Under a null effect ($\delta=0$, $S=2{,}000$ sims anchored to Pavlinek DPD-29 ICCs), a naive well-level Welch $t$-test in a between-plate design (`4 donors × 2 plates × 12 wells`) rejects **45.3%** of null experiments vs **5.1%** for donor-level paired inference.
   - At typical EPA active-drug effect sizes ($d = 1.0\text{ SD}$), **within-plate pairing** hits $\ge 80\%$ power with **3 donors × 1 plate × 12 wells/arm** (rising to **6 donors** under strong donor×drug heterogeneity $\sigma^2_{\text{donor}\times\text{drug}} = 0.25$), whereas **between-plate** designs require **6 donors × 3 plates**.
   - Under FDA §III.D, a 3-negative-compound reference arm (as in HESI NeuTox's 10+3 panel) has an exact Clopper-Pearson 95% CI of **`[0.292, 1.000]`** even at 3/3; narrowing 95% CI width below `0.25` at 90% accuracy requires **$N \ge 30$ compounds/arm**.
3. **Random time-window splits leak well identity even on completely scrambled labels (`0.74–0.995` permuted-null AUROC), while baseline/vehicle normalization rescues cross-date and Rat→Human transfer:**
   - **Lonardoni et al. 2018 BIC** (4,096-ch CMOS MEA, 4 cultures): AUROC collapses from `0.935` (LogReg) / `0.984` (RF) under random 30 s window splits (**permuted null `0.856`**, $p=0.35$) to **`0.573` / `0.629`** under Leave-One-Culture-Out CV.
   - **EPA NFA HighDose vs Vehicle** (166 plates, 45 dates): same-plate vehicle z-scoring (`z.val`) lifts cross-date RandomForest AUROC by **`+0.174` (`0.737 → 0.911`)** and shrinks the Well→Date gap from `−0.057` to `−0.008`.
   - **Kapucu et al. 2022 Rat → Human hPSC transfer** (6 identical drugs & doses): raw post-drug features fail (`0.373–0.444` AUROC, 3/24 correct), whereas **per-well baseline log-ratios** rescue transfer to **`0.725` LogReg ($p=0.040$, 12/24 correct) / `0.798` RF**, cleanly separating `Control` (4/4), `Gabazine` (4/4), and `CNQX`/silencers (4/4).

![Empirical variance decompositions across Pavlinek 2026 and EPA NFA](results/figures/fig1_variance_decompositions.png)

![Five-rung MEA split-leakage ladder and cross-species transfer](results/figures/fig4_mea_split_leakage_ladder.png)

![Donor-by-drug sensitivity and Rat-to-Human per-drug confusion matrices](results/figures/fig5_sensitivity_and_confusion.png)

---

## Installation & Quickstart

```bash
git clone https://github.com/lun-lun-lun-lun/mea-validate.git
cd mea-validate
pip install -e ".[dev]"
pytest
```

### 1. Fit crossed/nested REML variance components on your own MEA table

```python
import pandas as pd
from meavalidate import fit_reml_variance_components, bootstrap_variance_components

# Example: crossed donor_line x plate_number + differentiation batch
fit = fit_reml_variance_components(
    df,
    y_col="log1p_mfr",
    fixed_cols=["age_DPD"],
    vc_cols=["donor_line", "batch_uid", "plate_number", "well_uid"],
)
print(fit.iccs)  # variance share per hierarchy level
ci = bootstrap_variance_components(df, "log1p_mfr", ["age_DPD"], ["donor_line", "batch_uid", "plate_number", "well_uid"], fit, n_boot=500)
```

### 2. Simulate nested MEA statistical power & Type-I error inflation

```python
from meavalidate import simulate_nested_power_cell

res = simulate_nested_power_cell(
    n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
    var_top=0.014, var_mid=0.469, var_resid=0.517,
    var_top_x_trt=0.15, effect_sd=1.0, design="within_plate", n_sims=2000,
)
print(res["reject_top_level"], res["reject_naive_well"])
```

### 3. Run leakage-free MEA cross-validation (`GroupedMEACV`)

```python
from meavalidate import GroupedMEACV, evaluate_cv_rung

# Raises RuntimeError if train and test ever share a group ID
cv = GroupedMEACV(mode="group_kfold", n_splits=5, random_state=42)
results_df = evaluate_cv_rung(
    df, feature_cols=feat_cols, label_col="treatment",
    splitter=cv, group_col="plate_id", perm_unit_col="plate_id", n_permutations=100,
)
```

---

## Reproducing all results from public data

Raw datasets are kept outside git (point `--data-root` or `MEA_VALIDATE_DATA_ROOT` to your local download directory):

- **Pavlinek et al. 2026 (CC0):** `doi:10.18742/30394168.v1`
- **Kapucu et al. 2022 (CC BY 4.0):** `doi:10.12751/g-node.wvr3jf`
- **US EPA ToxCast MEA NFA (US Gov Public Domain):** `USEPA/CompTox-DNT-NFA-Refinement` & `USEPA/CCTE_Shafer_MEA_dev_pre-processing_scripts`
- **Lonardoni et al. 2018 (CC0):** `https://zenodo.org/records/4977727`
- **Kosnik et al. 2020 (PMC):** `PMC7371233` (`Supplementary_file1.xlsx`)
- **Trujillo et al. 2019 (CC BY 4.0, optional sanity check):** `https://zenodo.org/records/4751759`

```bash
meavalidate-part1 --data-root ~/pharma_data --out-dir results/part1
meavalidate-part2 --data-root ~/pharma_data --out-dir results/part2
meavalidate-sensitivity --data-root ~/pharma_data --results-dir results
meavalidate-figures --results-dir results
```

---

## Explicit limitations & status

- This codebase and write-up are independent research analyses not yet externally peer-reviewed; see the **"What was not checked"** section of [`RESULTS.md`](RESULTS.md) for every scope boundary (including absence of public multi-site inter-laboratory variance and single-plate limits of Kapucu 2022).
- **Citation:** See [`CITATION.cff`](CITATION.cff) or use GitHub's *Cite this repository* button.
- **License:** MIT ([`LICENSE`](LICENSE)).
