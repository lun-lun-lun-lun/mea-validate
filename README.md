# mea-validate

[![Tests](https://github.com/lun-lun-lun-lun/mea-validate/actions/workflows/ci.yml/badge.svg)](https://github.com/lun-lun-lun-lun/mea-validate/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25409065.svg)](https://doi.org/10.5281/zenodo.25409065)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Interactive Calculator](https://img.shields.io/badge/Interactive_Calculator-GitHub_Pages-1b9e77.svg)](https://lun-lun-lun-lun.github.io/mea-validate/)

**Woodbury $O(q^3)$ exact REML variance components with Satterthwaite & Kenward-Roger fixed-effect inference, correlated random-slope LMMs `(1 + x | group)`, longitudinal MMRM (`AR(1)`, `CS`, `UN`), `tcplfit2`-compatible Hill BMC/AC50 fitting with hierarchical cluster-bootstrap 95% CIs, realistic 3- & 4-level multi-site/multi-dose (true $D$-arm Dunnett FWER + disjunctive power, asymmetric well, QC dropout) statistical power simulations mapped to the March 2026 FDA CDER NAMs Draft Guidance (`FDA-2025-D-6131`), Jan 2025 FDA AI Credibility Draft Guidance (`FDA-2024-D-4689`), & ISTAND `DDT-IST-000074`, scale-invariant envelope network-burst/STTC/Log-ISI extraction, and a `scikit-learn`-compatible leakage-free `GroupedMEACV` validation suite.**

> **Live interactive tool (zero install):** Open the [Interactive MEA Power, Multi-Site ISTAND & FDA Reference-Panel Calculator](https://lun-lun-lun-lun.github.io/mea-validate/) (hosted via GitHub Pages from [`docs/index.html`](docs/index.html)) to configure single-site, multi-site (balanced or unbalanced), asymmetric 48-/96-well multi-dose Dunnett, convulsant variance-scaling (`trt_resid_var_scale`), and QC-dropout designs using empirical Pavlinek 2026, EPA Developmental NFA, and EPA Kosnik 2020 Acute BIC variance anchors—and export protocol JSON directly for an SAP.

---

## Why this repository exists

In March 2026, FDA CDER issued nonbinding draft recommendations (*General Considerations for the Use of New Approach Methodologies in Drug Development*, Docket `FDA-2025-D-6131`) encouraging sponsors to quantify cellular, batch, plate, donor, and site variability and justify statistical decision rules; in November 2026, Axion BioSystems' human stem-cell neural MEA seizure-liability assay entered FDA ISTAND qualification (`DDT-IST-000074`). Yet published neural MEA studies frequently (1) treat wells on the same plate, batch, or laboratory as independent replicates and (2) evaluate ML drug classifiers using random time-window splits that leak well/culture identity.

All primary analyses here were **pre-registered before inspecting any outcomes** ([`PREREGISTRATION.md`](PREREGISTRATION.md), originally locked at pre-release commit `3a29251`), strictly stratified by biological preparation (never pooling human organoids with rat developmental or acute cortical cultures), audited end-to-end through `v0.4.0` (full audit & deviation log in [`RESULTS.md`](RESULTS.md)), and verified with comprehensive unit & Node-backed JS calculator parity tests ([`tests/`](tests/)).

**Positioning in the MEA & biostatistics ecosystem:** `mea-validate` is a **statistical design, variance-audit, and leakage-validation layer** built to complement—not replace—upstream acquisition/sorting/curve-fitting suites (`Axion AxIS / Neural Metric Tool`, `SpikeInterface`, `meaRtools`, `MEAlytics`, US EPA `tcplfit2`) and regulatory GxP modeling platforms (`SAS PROC MIXED`, R `lme4`/`lmerTest`/`glmmTMB`).

---

## Headline empirical findings (see [`RESULTS.md`](RESULTS.md) for all tables & limits)

1. **A median 54–63% of baseline neural MEA variance sits above the well across all three independent preparations—and real acute convulsant exposure adds large batch × drug heterogeneity:**
   - **Pavlinek et al. 2026** (human 6-donor organoids × 15 line×batch groups × 9 partially crossed plates, $N=920$): differentiation batch (`batch + plate`) explains **41.2%** (`95% CI [0.129, 0.555]`) of `log1p(MFR)` across all ages and **61.3%** at mature age (`age_DPD = 29`; non-well ICC spans **22.4–62.7%** across the 5 primary endpoints, **median 54.3%**, rising to **58.9%** on the single connected 4-donor component). Subtracting paired pre-treatment baselines in Pavlinek E2 (3 treated donors) cuts total variance by **28.9–90.1%** across all 5 primary endpoints (`76.0%` MFR, `79.1%` burst %, `90.1%` cross-correlation, `33.5%` burst freq., `28.9%` burst duration).
   - **US EPA ToxCast MEA NFA** (rat developmental, 955 DIV-12 vehicle wells across 166 plates & 45 dates): date (`37.5–50.5%`) + plate (`9.6–18.9%`) account for **47.1–69.0%** of variance across all 6 primary endpoints (**median 60.0%**).
   - **US EPA Kosnik et al. 2020 Acute MEA** (rat acute pharmacology, DOI `10.23719/1504294`, `9,053` QC wells across `206` unique assay plates & `69` dates): DMSO baseline non-well clustering spans **55.9–66.6%** (**median 63.1%**; `9,053`-well baseline median **57.7%**), `33.7–48.3%` persists even after paired `DOSE − BASELINE` subtraction, and **204 paired plates of Bicuculline vs DMSO** reveal empirical **`var(date × BIC) / bl_var = 0.301`** (`39–68%` of plate-diff variance between dates).
2. **Naive well-level testing inflates false positives up to 11.2× nominal $\alpha = 0.05$, and pooling donors across labs inflates multi-site false positives up to 4.3×:**
   - Under $\delta=0$ ($S=2{,}000$ sims/cell), a naive well-level Welch $t$-test rejects **47.3%** (Human hiPSC between-plate, 16 plates, $K=4, P=2, W=12$) to **56.1%** (EPA Rat unpaired culture dates, 16 plates, $K=4, P=2, W=8$; even plate-level testing rejects **15.5%**) vs **5.0–5.3%** for top-level inference.
   - In a **4-level multi-site FDA ISTAND study** (`L = 4` labs × `3` donors/lab, within-plate), pooling donors while ignoring inter-lab heterogeneity ($\sigma^2_{\text{site}\times\text{trt}} = 0.05\text{–}0.25$) inflates Type-I error to **12.7–21.4%**; calibrated site-level inference requires **3 → 4 → 5 independent labs** for $\ge 80\%$ power at $d = 1.0\text{ SD}$.
   - Under FDA §III.C–D, a 3-negative-compound arm (HESI NeuTox Phase II 7-lab 10+3 panel; Roberts et al., 2026, *NeuroToxicology*, `10.1016/j.neuro.2026.103519`) has an exact Clopper-Pearson 95% CI of **`[0.292, 1.000]`** even at 3/3; narrowing 95% CI width below `0.25` at 90% accuracy requires **$N \ge 30$ compounds/arm**.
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

### 1. Fit crossed/nested Woodbury REML variance components, Kenward-Roger contrasts & Type-III ANOVA

```python
import pandas as pd
from meavalidate import fit_reml_variance_components, bootstrap_variance_components, load_axion_nmt_csv

# Ingest an Axion AxIS / NMT CSV (or any DataFrame); supports 'a*b' interactions & 'plate/well' nesting
vc_cols = ["donor_line", "donor_line/batch", "plate_number", "plate_number/well_id"]
fit = fit_reml_variance_components(
    df, y_col="log1p_mfr", fixed_cols=["treatment*age_DPD"], vc_cols=vc_cols,
    reference_levels={"treatment": "DMSO"},
)
print(fit.iccs, "singular:", fit.is_singular)
print(fit.fixed_effects_summary(method="kenward_roger"))  # estimate, KR SE, df, t, p, 95% CI
print(fit.anova(method="kenward_roger"))                  # Type-III omnibus KR scaled F-table
print(fit.contrast({"treatment_drug": 1.0}, method="kenward_roger"))

ci = bootstrap_variance_components(
    df, "log1p_mfr", ["treatment*age_DPD"], vc_cols, fit, n_boot=500,
    composite_sums={"batch_plus_plate": ["donor_line/batch", "plate_number"], "non_well_total": vc_cols},
)
print(ci["batch_plus_plate"])
```

### 2. Simulate realistic multi-dose 48-well or 4-level multi-site MEA power & Type-I inflation

```python
from meavalidate import simulate_nested_power_cell, simulate_multisite_power_cell

# Realistic 48-well layout: 8 DMSO wells vs 3 wells/dose across 5 concentrations (true 5-arm Dunnett FWER) + 10% QC dropout
res_48w = simulate_nested_power_cell(
    n_top=6, n_mid_per_top=2, n_wells_per_cond_per_mid=3, n_wells_veh_per_mid=8,
    var_top=0.0155, var_mid=0.5275, var_resid=0.4570,
    var_top_x_trt=0.10, effect_sd=[0.0, 0.2, 0.5, 0.8, 1.2], design="within_plate",
    n_doses=5, well_dropout_rate=0.10, n_sims=2000,
)
res_multi = simulate_multisite_power_cell(
    n_sites=4, n_top_per_site=[1, 2, 4, 9], n_mid_per_top=[1, 1, 2, 4], n_wells_per_cond_per_mid=6,
    var_site=0.15, var_top=0.0155, var_mid=0.5275, var_resid=0.4570,
    effect_sd=1.0, design="within_plate", var_site_x_trt=0.15, var_top_x_trt=0.05, n_sims=2000,
)
print(res_48w["reject_top_level"], res_48w["reject_any_dose_top_level"], res_multi["reject_site_level"])
```

### 4. Correlated Random-Slope LMMs, Longitudinal MMRM (`AR(1)` / `CS` / `UN`), & Cluster-Bootstrap Hill BMC (`v0.4.0`)

```python
from meavalidate import fit_correlated_random_slopes_reml, fit_mmrm_reml, fit_hill_bmc

# Correlated random intercept + maturation slope (1 + age_DPD | donor_line) with exact REML & Satterthwaite df
rs_fit = fit_correlated_random_slopes_reml(df, y_col="log1p_mfr", fixed_cols=["age_DPD"], group_col="donor_line", slope_col="age_DPD")

# Longitudinal MMRM across irregular DIV / DPD visits with continuous-time AR(1), CS, or Unstructured (UN) covariance
mmrm_fit = fit_mmrm_reml(df, y_col="log1p_mfr", fixed_cols=["treatment*div"], unit_col="well_id", time_col="div", cov_structure="ar1", continuous_time=True)

# US EPA tcplfit2-compatible 4-parameter Hill BMC/AC50 with plate/donor hierarchical cluster-bootstrap 95% CIs
bmc_res = fit_hill_bmc(dose_df, conc_col="conc_uM", y_col="mfr", cluster_col="plate_id", bmr_mode="sd", bmr_value=1.0, compare_naive_ci=True)
# Or via CLI: meavalidate bmc --csv dose.csv --conc conc_uM --y mfr --cluster plate_id --compare-naive
```

### 3. Run leakage-free MEA cross-validation (`GroupedMEACV`), nested Group-CV, & field-standard features

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from meavalidate import GroupedMEACV, evaluate_cv_rung, extract_window_features_from_unit

# Works natively inside scikit-learn (BaseCrossValidator) and supports crossed multi-axis holdouts
# with exempt plate-nested controls (e.g. 'DMSO') so shared vehicle controls stay in training!
cv = GroupedMEACV(mode="group_kfold", n_splits=5, random_state=42, exempt_secondary_values=["DMSO"])
scores = cross_val_score(LogisticRegression(), X, y, cv=cv, groups=df[["plate_id", "chem_canon"]].to_numpy())

# Or run full leakage-ladder audit with custom estimators, crossed axes, nested tuning, & permutation nulls
results_df = evaluate_cv_rung(
    df, feature_cols=feat_cols, label_col="treatment",
    splitter=cv, group_col=["plate_id", "chem_canon"], perm_unit_col="chem_canon",
    estimators={"MyRF": RandomForestClassifier(n_estimators=200, random_state=42)},
    inner_param_grids={"MyRF": {"max_depth": [3, 6]}},
    n_permutations=100,
)

# Extract 15 field-standard MEA biomarkers (Cutts & Eglen STTC, Pasquale Log-ISI bursts, & Envelope Network Bursts incl. AIMS #NU01 #spikes/NB)
win_df = extract_window_features_from_unit(
    spikes_by_channel, duration_sec=600.0, window_sec=30.0,
    n_total_channels=16, burst_method="log_isi", include_network_features=True,
    min_active_rate_hz=5.0 / 60.0,  # optional HESI/AIMS #NU01 >=5 spikes/min active-electrode threshold
    network_burst_kwargs={"preset": "cortical"},  # use "organoid" for slow 1–4 s 3D organoid bursts
)
```

### 4. User-facing CLI & upstream MEA adapters (Axion AxIS/NMT, MCS, MaxWell, Cortical Labs CL1, SpikeInterface, NWB)

```bash
# Run Woodbury REML + Kenward-Roger Type-III ANOVA on any CSV or Axion NMT export
meavalidate reml --csv my_screen.csv --y log1p_mfr --fixed "treatment*age" --vc donor donor/batch plate --ref treatment=DMSO --anova --boot 200

# Simulate 48-well 5-dose Dunnett power with 10% well QC dropout and correlated donor sensitivity
meavalidate power --preset pavlinek --design within_plate --K 6 --P 2 --W 3 --W-veh 8 --doses 5 --dropout 0.10 --dose-corr 0.7 --d 0,0.2,0.5,0.8,1.2

# Extract 15 field-standard spike/STTC/Log-ISI/network-burst biomarkers (incl. AIMS #NU01 #spikes/NB, >=5 spk/min QC, & organoid preset)
meavalidate extract-spikes --axion-spikes plate1_spike_list.csv --window 30 --burst-method log_isi --min-active-spikes-per-min 5.0 --network --csv-out features.csv
meavalidate extract-spikes --mcs-h5 recording.h5 --mcs-stream-type auto --window 30 --burst-method log_isi --network --network-preset organoid --csv-out mcs_features.csv
meavalidate extract-spikes --maxwell-h5 maxtwo.raw.h5 --window 30 --burst-method log_isi --network --csv-out maxwell_features.csv
meavalidate extract-spikes --cortical-labs-h5 cl1_recording.h5 --cl-exclude 0 7 56 63 --window 30 --burst-method log_isi --network --csv-out cl1_features.csv

# Audit Rung 1 leaky vs crossed plate+chemical Group-CV on any feature table
meavalidate audit-cv --csv features.csv --features mfr_active_hz mean_pair_sttc_50ms --label drug --group plate_id chem_id --exempt DMSO --compare-leaky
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

## Explicit limitations, modeling scope & status

- **Statistical modeling scope:** `fit_reml_variance_components` fits exact Gaussian linear mixed models with scalar uncorrelated random effects (`G = diag(sigma_k^2 I)`) and homoscedastic independent residuals (`R = sigma_e^2 I`), verified against published R `lme4`/`lmerTest`/`pbkrtest`/`SAS PROC MIXED` benchmarks (`Dyestuff`, Yates `Oats` split-plot). Satterthwaite and Kenward-Roger degrees of freedom use the exact **Expected** REML Fisher Information (matching `SAS PROC MIXED` and `pbkrtest`; R's `lmerTest` uses the Observed REML Hessian, which coincides on balanced designs and can differ slightly on small unbalanced designs). It does **not** fit correlated continuous random slopes `(1 + dose | donor)`, structured longitudinal residual covariances (`AR(1)` / Unstructured MMRM), zero-inflated/bounded GLMMs, or Hill/`BMC`/`AC50` dose-response curves — use `SAS PROC MIXED`, R `lme4`/`glmmTMB`/`mmrm`, and US EPA `tcplfit2` for those workflows. When strong convulsants inflate treated-well variance (e.g., Kosnik BIC `log1p_burst_dur`), pass scalar or per-dose vector `trt_resid_var_scale` (e.g., `[1.0, 1.5, 4.0]`) in `simulate_nested_power_cell` or `simulate_multisite_power_cell` and inspect `reject_unpooled_bonf_any_dose` alongside pooled-SE Dunnett; for unbalanced multi-site designs with `L <= 4` and `var_site_x_trt ~ 0`, note that Röver-Knapp-Hartung (`reject_reml_lmm`) is intentionally conservative.
- **Empirical data & review status:** This codebase and write-up are independent research analyses not yet externally peer-reviewed; see the **"What was not checked"** section of [`RESULTS.md`](RESULTS.md) for all wet-lab-irreducible scope boundaries (absence of publicly downloadable multi-site raw well-level data, Pavlinek's disconnected donor×plate components & 3 treated E2 lines, single-plate limits of Kapucu 2022, and the nonbinding draft status of the March 2026 FDA guidance).
- **Citation:** See [`CITATION.cff`](CITATION.cff) or use GitHub's *Cite this repository* button.
- **License:** MIT ([`LICENSE`](LICENSE)).
