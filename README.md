# mea-validate

[![Tests](https://github.com/lun-lun-lun-lun/mea-validate/actions/workflows/ci.yml/badge.svg)](https://github.com/lun-lun-lun-lun/mea-validate/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25409065.svg)](https://doi.org/10.5281/zenodo.25409065)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Interactive Calculator](https://img.shields.io/badge/Interactive_Calculator-GitHub_Pages-1b9e77.svg)](https://lun-lun-lun-lun.github.io/mea-validate/)

**Empirical REML variance components across 3 stratified neural MEA preparations, 3-level & 4-level multi-site statistical power simulations (mapped to the March 2026 FDA CDER NAMs Draft Guidance & ISTAND `DDT-IST-000074`), and a leakage-free `GroupedMEACV` validation suite for neural microelectrode-array (MEA) pharmacology.**

> **Live interactive tool (zero install):** Open the [Interactive MEA Power, Multi-Site ISTAND & FDA Reference-Panel Calculator](https://lun-lun-lun-lun.github.io/mea-validate/) (hosted via GitHub Pages from [`docs/index.html`](docs/index.html)) to plug in your own single-site or multi-site variance components or load empirical Pavlinek 2026, EPA Developmental NFA, and EPA Kosnik 2020 Acute BIC anchors.

---

## Why this repository exists

In March 2026, FDA CDER issued nonbinding draft recommendations (*General Considerations for the Use of New Approach Methodologies in Drug Development*, Docket `FDA-2025-D-6131`) encouraging sponsors to quantify cellular, batch, plate, donor, and site variability and justify statistical decision rules; in November 2026, Axion BioSystems' human stem-cell neural MEA seizure-liability assay entered FDA ISTAND qualification (`DDT-IST-000074`). Yet published neural MEA studies frequently (1) treat wells on the same plate, batch, or laboratory as independent replicates and (2) evaluate ML drug classifiers using random time-window splits that leak well/culture identity.

All primary analyses here were **pre-registered before inspecting any outcomes** ([`PREREGISTRATION.md`](PREREGISTRATION.md), originally locked at pre-release commit `3a29251`), strictly stratified by biological preparation (never pooling human organoids with rat developmental or acute cortical cultures), audited end-to-end in `v0.2.0` (full audit & deviation log in [`RESULTS.md`](RESULTS.md)), and verified with `28/28` unit & Node-backed JS calculator parity tests ([`tests/`](tests/)).

---

## Headline empirical findings (see [`RESULTS.md`](RESULTS.md) for all tables & limits)

1. **47–69% of baseline neural MEA variance sits above the well across all three independent preparations—and real acute convulsant exposure adds large batch × drug heterogeneity:**
   - **Pavlinek et al. 2026** (human 6-donor organoids × 15 line×batch groups × 9 partially crossed plates, $N=920$): differentiation batch (`batch + plate`) explains **41.2%** (`95% CI [0.129, 0.555]`) of `log1p(MFR)` across all ages and **61.3%** at mature age (`age_DPD = 29`; median **54.3%** total non-well ICC, rising to **58.9%** on the single connected 4-donor component). Subtracting paired pre-treatment baselines in Pavlinek E2 (3 treated donors) cuts total variance by **76–90%**.
   - **US EPA ToxCast MEA NFA** (rat developmental, 955 DIV-12 vehicle wells across 166 plates & 45 dates): date (`37.5–50.5%`) + plate (`9.6–18.9%`) account for **47.1–69.0%** of variance across all 6 primary endpoints (**median 60.0%**).
   - **US EPA Kosnik et al. 2020 Acute MEA** (rat acute pharmacology, DOI `10.23719/1504294`, `9,053` QC wells across `206` unique assay plates & `69` dates): DMSO baseline non-well clustering spans **55.9–66.6%** (**median 63.1%**; `9,053`-well baseline median **57.7%**), `33.7–48.3%` persists even after paired `DOSE − BASELINE` subtraction, and **204 paired plates of Bicuculline vs DMSO** reveal empirical **`var(date × BIC) / bl_var = 0.301`** (`39–68%` of plate-diff variance between dates!).
2. **Naive well-level testing inflates false positives up to 11.2× nominal $\alpha = 0.05$, and pooling donors across labs inflates multi-site false positives up to 4.3×:**
   - Under $\delta=0$ ($S=2{,}000$ sims/cell), a naive well-level Welch $t$-test rejects **47.3%** (Human hiPSC between-plate, 16 plates) to **56.1%** (EPA Rat unpaired culture dates, 16 plates; even plate-level testing rejects **15.5%**) vs **5.0–5.3%** for top-level inference.
   - In a **4-level multi-site FDA ISTAND study** (`L = 4` labs × `3` donors/lab, within-plate), pooling donors while ignoring inter-lab heterogeneity ($\sigma^2_{\text{site}\times\text{trt}} = 0.05\text{–}0.25$) inflates Type-I error to **12.7–21.3%**; calibrated site-level inference requires **3 → 4 → 5 independent labs** for $\ge 80\%$ power at $d = 1.0\text{ SD}$.
   - Under FDA §III.C–D, a 3-negative-compound arm (HESI NeuTox 10+3 panel) has an exact Clopper-Pearson 95% CI of **`[0.292, 1.000]`** even at 3/3; narrowing 95% CI width below `0.25` at 90% accuracy requires **$N \ge 30$ compounds/arm**.
3. **Random time-window splits leak well/culture identity on both spikes and LFP (`0.75–1.00` scrambled-label null), while leakage-free normalization rescues cross-date and Rat↔Human transfer:**
   - **Lonardoni 2018 BIC** (`4,096`-ch CMOS, exact `7702/7022 Hz`): random 30 s splits score `0.966 / 0.972` (**exact $2^4$ null `0.900 / 0.979`**); LOCO pooled OOF drops to **`0.653 / 0.649`** while within-culture fold AUROC stays **`0.935 / 0.782`**. On **Trujillo 2019 LFP** (`1000 Hz`, 60 Hz notch), RF collapses from `0.778` (null `0.774`) to **`0.518`** on physical-well holdout.
   - **EPA Dev. NFA & Kosnik Acute:** Label-free plate robust Z-scoring lifts EPA cross-date `HighDose vs Vehicle` RF by **`+0.094` (`0.737 → 0.831`)** cleanly separated from the `+0.080` vehicle-centering artifact (`0.911`). On Kosnik's **73 Truth chemicals**, holding out plates alone still leaks chemical identity (null `0.60–0.65`), whereas holding out chemicals (`Rung 3c`) restores exact chance null (`0.48`) with `0.890` RF / `0.901` SVM.
   - **Kapucu 2022 Rat ↔ Human transfer (`1,000` perms, 12-test BH-FDR/Holm):** baseline log-ratios rescue cross-species transfer with **5/12 surviving BH-FDR (`q_BH = 0.024–0.041`)** and **2/12 surviving Holm (`p_Holm = 0.024–0.044`)** (`SVM_RBF`: `Human→Rat 0.797`, `Rat→Human 0.794`; `RF`: `Rat→Human 0.794`), and reach **`0.975–1.000` AUROC** (`BalAcc 0.857–0.917`) in exploratory 3-class mechanism transfer (`Control` vs `Hyperexcitable` vs `NetworkSilencer`).

![Empirical variance decompositions across Pavlinek 2026 and EPA NFA](results/figures/fig1_variance_decompositions.png)

![Five-rung MEA split-leakage ladder and cross-species transfer](results/figures/fig4_mea_split_leakage_ladder.png)

![4-Level multi-site ISTAND power, cross-preparation non-well ICCs, and 1,000-perm BH-FDR Rung 5](results/figures/fig6_multisite_identifiability_and_fdr.png)

---

## Installation & Quickstart

```bash
git clone https://github.com/lun-lun-lun-lun/mea-validate.git
cd mea-validate
pip install -e ".[dev]"
pytest
```

### 1. Fit crossed/nested REML variance components & exact composite bootstrap CIs

```python
import pandas as pd
from meavalidate import fit_reml_variance_components, bootstrap_variance_components

vc_cols = ["donor_line", "batch_uid", "plate_number", "well_uid"]
fit = fit_reml_variance_components(df, y_col="log1p_mfr", fixed_cols=["age_DPD"], vc_cols=vc_cols)
ci = bootstrap_variance_components(
    df, "log1p_mfr", ["age_DPD"], vc_cols, fit, n_boot=500,
    composite_sums={"batch_plus_plate": ["batch_uid", "plate_number"], "non_well_total": vc_cols},
)
print(fit.iccs, ci["batch_plus_plate"])
```

### 2. Simulate 3-level single-site or 4-level multi-site MEA power & Type-I inflation

```python
from meavalidate import simulate_nested_power_cell, simulate_multisite_power_cell

res_single = simulate_nested_power_cell(
    n_top=4, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
    var_top=0.0155, var_mid=0.5275, var_resid=0.4570,
    var_top_x_trt=0.15, effect_sd=1.0, design="within_plate", n_sims=2000,
)
res_multi = simulate_multisite_power_cell(
    n_sites=4, n_top_per_site=3, n_mid_per_top=2, n_wells_per_cond_per_mid=6,
    var_site=0.15, var_top=0.0155, var_mid=0.5275, var_resid=0.4570,
    effect_sd=1.0, design="within_plate", var_site_x_trt=0.15, var_top_x_trt=0.05, n_sims=2000,
)
print(res_multi["reject_site_level"], res_multi["reject_donor_pooled"])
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
- **US EPA Kosnik et al. 2020 Acute MEA (US Gov Public Domain):** `doi:10.23719/1504294` (`https://pasteur.epa.gov/uploads/10.23719/1504294/MEA_All_Data_Scripts.zip`) & `PMC7371233` (`Supplementary_file1.xlsx`)
- **Lonardoni et al. 2018 (CC0):** `https://zenodo.org/records/4977727`
- **Trujillo et al. 2019 (CC BY 4.0, optional sanity check):** `https://zenodo.org/records/4751759`

```bash
meavalidate-part1 --data-root ~/pharma_data --out-dir results/part1
meavalidate-part2 --data-root ~/pharma_data --out-dir results/part2
meavalidate-sensitivity --data-root ~/pharma_data --results-dir results
meavalidate-figures --results-dir results
```

---

## Explicit limitations & status

- This codebase and write-up are independent research analyses not yet externally peer-reviewed; see the **"What was not checked"** section of [`RESULTS.md`](RESULTS.md) for all wet-lab-irreducible scope boundaries (absence of publicly downloadable multi-site raw well-level data, Pavlinek's disconnected donor×plate components & 3 treated E2 lines, single-plate limits of Kapucu 2022, and the nonbinding draft status of the March 2026 FDA guidance).
- **Citation:** See [`CITATION.cff`](CITATION.cff) or use GitHub's *Cite this repository* button.
- **License:** MIT ([`LICENSE`](LICENSE)).
