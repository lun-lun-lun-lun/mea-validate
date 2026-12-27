# Pre-registration: Empirical variance components, FDA NAM statistical power, and split-leakage audit for neural MEA pharmacology

**Status:** Locked in git prior to inspecting any outcome statistics, effect sizes, ICCs, p-values, or classifier accuracies.  
**Date:** 18 December 2026.  
**Schema-only audit completed before lock:** Verified file integrity, column headers, row counts, and experimental-design nesting/crossing (`cell_line × batch × plate_number`, `date × apid.date × wllt`, treatment labels and doses) without reading or summarizing any electrophysiological outcome values.  
**Raw data location (outside git & OneDrive):** `~/pharma_data\` (see `~/pharma_data\MANIFEST.md`).

> **Provenance & v0.2.0 errata note (appended post-audit; original pre-registration text below is preserved verbatim):** The original pre-registration lock commit (`3a29251`) belonged to the pre-release development repository prior to public `v0.1.0`, and local development paths referenced below (`research_notes/...`, `regulatory/...`, `~/pharma_data\MANIFEST.md`) reflect that local workspace. All schema-level discoveries and methodological corrections made between `v0.1.0` and `v0.2.0` (including the Pavlinek E2 3-treated-donor audit, EPA primary endpoint names, Lonardoni embedded sampling frequencies, Trujillo 8 active wells, and the EPA Task A label-free plate z-score control) are logged transparently in [`RESULTS.md`](RESULTS.md).

---

## 1. Research questions

This integrated project addresses two linked methodological gaps identified in `research_notes/Standout neuro AI project ideas/pharmacology_projects.md` (Candidates 6 and 7):

- **Part 1 (FDA NAMs / ISTAND `DDT-IST-000074` variance-component and statistical power analysis):**
  1. Across open human iPSC/organoid and rat primary cortical MEA datasets, how does electrophysiological variance partition across **donor cell line**, **differentiation/culture batch (date)**, **assay plate**, **repeated well**, and **within-plate well residual**?
  2. How much do **Type-I error (false-positive rate)** and **required sample sizes** `(donors × batches × plates × wells)` change when hierarchical clustering is modeled properly versus ignored (naive well-level testing)?
  3. Given realistic pharmacological effect-size distributions from open multi-drug MEA screens (EPA ToxCast NFA & Kapucu 2022), what sample sizes achieve 80% and 90% power, and what 95% confidence-interval widths result from typical reference-compound validation panels (e.g., 10+3 vs 20+20 vs 30+30 compounds)?
- **Part 2 (MEA split-leakage and cross-hierarchy generalization ladder):**
  1. How much does drug/perturbation classification performance (macro-AUROC and balanced accuracy) drop across a five-rung validation hierarchy: **Rung 1 (random time-window / repeated-day split)** → **Rung 2 (well / culture-held-out)** → **Rung 3 (plate-held-out and culture-date-held-out)** → **Rung 4 (donor-line-held-out)** → **Rung 5 (species-held-out: rat ↔ human hPSC)**?
  2. Does per-well baseline normalization (`Pharma / Baseline` or log-ratio) improve cross-species (`rat ↔ human`) transfer compared with raw post-drug features?

---

## 2. Regulatory mapping (Part 1)

Every Part 1 output maps directly to a requirement in the **March 2026 FDA CDER Draft Guidance** (*General Considerations for the Use of New Approach Methodologies in Drug Development*, Docket `FDA-2025-D-6131`, `regulatory/FDA_March2026_NAMs_Draft_Guidance_FDA-2025-D-6131.pdf`) and the companion **November 2020 FDA Guidance** (*Qualification Process for Drug Development Tools*, Section 507 / ISTAND, `regulatory/FDA_Nov2020_DDT_Qualification_Process_Guidance.pdf`):

| Regulatory clause | Requirement | Project output |
|---|---|---|
| March 2026 §III.B (lines 163–167) | Neurotoxicity NAM cellular composition & baseline activity | Dataset-stratified baseline distributions (never pooling incompatible preparations) |
| March 2026 §III.C (lines 204–207) | Quantify all steps/processes introducing assay variability | Crossed/nested REML variance decompositions & ICCs (`donor`, `batch/date`, `plate`, `well`, `residual`) |
| March 2026 §III.C (lines 209–210) | Statistical methods & decision criteria | Type-I error calibration audit (naive well test vs mixed-effects / cluster-level inference) |
| March 2026 §III.C (lines 215–225) | Batch-to-batch stability & biological/donor variability | Pavlinek 6-line × 3-batch × 9-plate ICCs; EPA 45-date × 166-plate vehicle ICCs; E2 × donor-line interaction |
| March 2026 §III.C–D (lines 212–213, 227–228, 251–289) | Predictive performance (Sens/Spec/PPV/NPV) & reference compounds | Exact Clopper-Pearson & Wilson 95% CI width tables across panel sizes (incl. HESI 10+3, Kosnik 42-compound set, EPA DNT ref list) |
| Nov 2020 DDT / ISTAND QP SAP (`DDT-IST-000074`) | Sample-size justification before Full Qualification Package | Empirical Monte Carlo nested power curves `(donors × plates × wells)` & `(batches × plates × wells)` |

---

## 3. Datasets, design structures, and pre-registered exclusion rules

All datasets are analyzed **stratified by preparation** (we never pool dissociated human cerebral organoids, 2D hPSC/rat networks, and rat primary cortical NFA plates into a single pooled variance number).

| Dataset | Local folder | Confirmed hierarchy (schema-only) | Pre-registered exclusion rules |
|---|---|---|---|
| **Pavlinek et al. 2026** (CC0) | `pavlinek_2026/` | `Well_averages_developmenttimecourse_withNAP.csv`: 920 rows, **6 donor lines** (`KOLF`, `272XX`, `59XY`, `SCT`, `H1`, `H9`), **3 batches**, **9 plates** (**partially crossed** with donor lines: two lines share plates 2–8), 5 `age_DPD` levels (`6, 15, 22, 29, 37`). `Well_Averages_E2.csv`: 744 rows, **4 donor lines**, 2 batches, 8 treatment days, `E2 [10 nM]` vs `Vehicle [0 ]` (50/50 balanced). | Parse literal `"NA"` as `NaN`; keep all valid rows; never drop whole donor lines. In `Well_Averages_E2.csv`, define unique well ID as `cell_line + "_" + batch + "_" + well_id`. |
| **EPA ToxCast MEA NFA** (US Gov PD) | `epa_nfa/` | `dat2_apid.date.csv`: 124,389 rows = 7,317 well-records × 17 endpoints at DIV 12 across **45 culture dates**, **166 `apid.date` plates**, 242 chemicals; `wllt == 'n'` = 955 vehicle wells, `wllt == 't'` = 6,362 treated wells. `input_data/*_parameters_by_DIV.csv` (5 studies): 32,832 rows across DIV 5, 7, 9, 12 with `wllq` QC flag. | In `input_data/*_parameters_by_DIV.csv`, keep `wllq == 1` only. In `dat2_apid.date.csv`, keep finite values. Use `apid.date` as plate ID and `date` as culture-batch ID. |
| **Kapucu et al. 2022** (CC BY 4.0) | `kapucu_2022/` | `hPSC_MEA3Pharma` (24 active wells: 4 wells × 6 treatments) and `Rat_MEA2Pharma` (42 active wells: 7 wells × 6 treatments) at identical doses: `Control`, `CNQX` (50 µM), `D-AP5`/`DAP5` (50 µM), `GABA` (10 µM), `Gabazine` (30 µM), `KainicAcid` (5 µM); paired Baseline + TTX (1 µM) recordings + all 6 `*_spikes.csv` files (11.2M spikes). | Exclude `Treatment == "ExcludedWell"`. Canonicalize `"DAP5"` → `"D-AP5"`. Remove channels listed in each recording's `noisy_electrodes_*.csv` before computing spike-window features. |
| **Lonardoni et al. 2018** (CC0) | `lonardoni_2018/` | `BIC_recordings.zip`: 4 cultures (`d1`–`d4`), paired `basal` vs `BIC`. `APV_recordings.zip`: 2 cultures (`d1`–`d2`), paired `basal` vs `APV`. Sparse binary spike matrices (`Ch*`). | Include all 4 BIC cultures (primary) and 2 APV cultures (secondary); drop channels with 0 spikes across the entire recording when computing per-channel summaries. |
| **Kosnik et al. 2020** (US Gov / PMC) | `kosnik_2020_acute_mea/` | `Table S1` (neuroactive vs negative reference compounds), `Table S3` (2,060 active chemical × endpoint AC50s across acute MEA domains). | Use for reference-panel precision & acute-vs-developmental comparison only; no imputation of inactive AC50s as finite concentrations. |
| **Trujillo et al. 2019** (CC BY 4.0) | `trujillo_2019/` | `LFP_Sp_161217.mat` & `LFP_Sp_161217_Drugs.mat` (12 wells × 64 channels). | Used strictly as a single-pair session-confound sanity benchmark alongside Ontiveros Stage C (never claimed as multi-plate generalization). |

---

## 4. Part 1 pre-registered statistical models & power simulations

### 4.1 Primary endpoints (fixed in advance)
Four core neural MEA metrics spanning activity, bursting, burst structure, and network synchrony (transformed as `log1p(max(x, 0))` for strictly non-negative right-skewed rate/count metrics):

1. **Mean Firing Rate (MFR):** `log1p(Mean Firing Rate (Hz))` [Pavlinek], `log1p(firing_rate_mean)` [EPA], `log1p(meanfiringrate_by_active_electordes)` [Kapucu].
2. **Burst Rate:** `log1p(Burst Frequency - Avg (Hz))` [Pavlinek], `log1p(burst_rate)` [EPA], `log1p(bursts_per_min)` [Kapucu].
3. **Burst Structure (% spikes in bursts / burst duration):** `Burst Percentage - Avg` & `log1p(Burst Duration - Avg (sec))` [Pavlinek], `per_burst_spike_percent` & `log1p(burst_duration_mean)` [EPA], `per_spikes_in_burst` & `log1p(mean_dur)` [Kapucu].
4. **Network Synchrony:** `Synchrony Index` [Pavlinek], `mutual_information` (`mi`) & `correlation_coefficient` (`r`) [EPA], `STTC` [Kapucu].

Secondary descriptive endpoints: all remaining 17 EPA DIV-12 endpoints, Pavlinek `Number of Active Electrodes` and NAP graph metrics (`Eglob`, `CC`), and EPA official plate Z'-factors (`zprime/*.xlsx`).

### 4.2 Variance-component models (REML)
Because Pavlinek's donor lines and plates are **partially crossed**, we fit crossed/nested REML linear mixed models using `statsmodels.regression.mixed_linear_model.MixedLM` with variance components (`vc_formula`), cross-checked against an independent pure-SciPy REML profile-likelihood optimizer on synthetic data in unit tests:

1. **Pavlinek 6-line human baseline (`Well_averages_developmenttimecourse_withNAP.csv`):**
   $$y_{ijpwt} = \mu + \beta_t \mathbb{I}(\text{age\_DPD}=t) + u_{\text{donor}(i)} + u_{\text{batch}(i,b)} + u_{\text{plate}(p)} + u_{\text{well}(p,w)} + \varepsilon_{ijpwt}$$
   where `batch_uid = donor_line:batch` and `well_uid = plate:well_id`. Report variance proportions $\text{ICC}_k = \hat{\sigma}_k^2 / \sum_m \hat{\sigma}_m^2$ for each component and parametric bootstrap 95% CIs ($B = 500$ resamples, fixed seed `20261218`). Also run age-stratified fits at mature age (`age_DPD == 29`, where all 6 lines are recorded) to check stability without repeated-age correlation.
2. **Pavlinek 4-line E2 pharmacological test (`Well_Averages_E2.csv`):**
   $$y = \mu + \beta_{\text{E2}} \mathbb{I}(\text{E2}) + \beta_d \mathbb{I}(\text{day}=d) + u_{\text{donor}} + u_{\text{batch}} + u_{\text{well}} + u_{\text{donor}\times\text{E2}} + \varepsilon$$
   Quantifies both baseline donor variance and donor-by-treatment heterogeneity.
3. **EPA NFA DIV-12 vehicle controls (`dat2_apid.date.csv`, `wllt == 'n'`, 955 wells, 166 plates, 45 culture dates):**
   $$y_{dpw} = \mu + u_{\text{date}(d)} + u_{\text{plate}(d,p)} + \varepsilon_{dpw}$$
   Report $\text{ICC}_{\text{date}}$, $\text{ICC}_{\text{plate|date}}$, total non-well clustering $\text{ICC}_{\text{date+plate}}$, and parametric bootstrap 95% CIs ($B = 500$) across all 17 endpoints (both raw and `log1p`-transformed for positive rates).
4. **Empirical pharmacological effect-size distribution:**
   - **EPA NFA (`wllt == 't'` vs same-plate `wllt == 'n'`):** for every `(chemical, conc)` tested on $\ge 2$ plates, compute standardized shift $\Delta = (\bar{y}_{\text{trt}} - \bar{y}_{\text{veh}}) / s_{\text{pooled,veh}}$ on primary endpoints; report median, 25th, 75th, and 90th percentile $|\Delta|$ across active hits (`AUC_analysis_tcplfit2_res_30Apr2025.xlsx`) and DNT reference compounds.
   - **Kapucu 2022 (`hPSC` & `Rat`):** compute per-drug Hedges' $g$ vs same-plate `Control` and paired `Pharma - Baseline` standardized shift for all 6 drugs + TTX.

### 4.3 Nested Monte Carlo power & Type-I error simulator
- **Simulations per grid cell:** $S = 2{,}000$ (fixed seed `20261218`), two-sided $\alpha = 0.05$.
- **Grid A (Human hiPSC assay, anchored to Pavlinek empirical ICCs):**
  - `n_donors` $\in \{1, 2, 3, 4, 6, 8\}$
  - `n_plates_per_donor` $\in \{1, 2, 3\}$
  - `n_wells_per_cond_per_plate` $\in \{2, 4, 6, 8, 12\}$
  - Effect sizes $\delta \in \{0.0\text{ (null Type-I check)}, 0.5, 0.8, 1.0, 1.5\}$ SD (total baseline SD units, plus empirically calibrated median/IQR active-drug effect from EPA/Kapucu).
  - Two treatment-assignment designs compared explicitly: **(i) within-plate paired** (drug and vehicle both present on every plate — cancels plate main effect, exposed to donor×drug variance) vs **(ii) between-plate** (drug and vehicle on separate plates — exposed to full plate + batch variance).
- **Grid B (Rat cortical MEA assay, anchored to EPA NFA DIV-12 vehicle ICCs):**
  - `n_dates` (culture batches) $\in \{1, 2, 3, 4, 6\}$
  - `n_plates_per_date` $\in \{1, 2, 3\}$
  - `n_wells_per_cond_per_plate` $\in \{2, 3, 4, 6, 8\}$
- **Inference comparison:** Compare (a) **naive well-level Welch $t$-test** (ignoring clustering) against (b) **plate/donor cluster-mean $t$-test** and (c) **REML mixed model** to report exact empirical Type-I error under $\delta = 0$ and true power under $\delta > 0$.

### 4.4 Reference-compound validation panel precision (FDA §III.D)
Compute exact Clopper-Pearson (and Wilson) 95% confidence intervals for observed Sensitivity/Specificity $\in \{0.70, 0.80, 0.85, 0.90\}$ across reference-panel sizes $N_{\text{pos}}, N_{\text{neg}} \in \{3, 5, 10, 15, 20, 30, 50\}$ — highlighting HESI NeuTox (10 seizurogenic + 3 negative), Kosnik 2020 Table S1, and EPA DNT reference counts.

---

## 5. Part 2 pre-registered MEA split-leakage ladder

### 5.1 Leakage-free CV protocol (`GroupedMEACV`)
- All preprocessing (`SimpleImputer(strategy="median")` + `StandardScaler`) is fit **strictly inside each training fold** via `sklearn.pipeline.Pipeline`.
- No hyperparameter tuning on test folds; fixed model hyperparameters across all rungs:
  1. `LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42)`
  2. `RandomForestClassifier(n_estimators=300, max_depth=6, class_weight="balanced", random_state=42)`
  3. `SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=42)`
- **Primary metric:** Macro-averaged One-vs-Rest AUROC (`roc_auc_ovr` / binary `roc_auc`).
- **Co-primary metric:** Balanced Accuracy.
- **Null control:** 100 label permutations (permuting labels at the true experimental unit level — well/culture/chemical — and re-evaluating under the exact same CV split) to verify chance performance and expose split-induced leakage even under random labels where applicable.

### 5.2 Exact five-rung ladder & tasks

| Rung | Split unit (what is held out) | Datasets & tasks |
|---|---|---|
| **Rung 1: Window / repeated-day split (leaky)** | Random stratified 5-fold across 30 s time windows (same well/culture in train & test) or repeated well-days | (a) **Kapucu 2022 spikes**: 6-class drug ID on Rat (42 wells) and Human (24 wells) separately using 30 s non-overlapping windows (well-level spike-train features: active ch, firing rate, ISI CV, burst rate, burst fraction, mean burst dur, Fano factor, pairwise binned correlation); (b) **Lonardoni 2018**: binary `BIC vs basal` (4 cultures) & `APV vs basal` (2 cultures) on 30 s windows; (c) **Pavlinek 2026 E2**: binary `E2 vs Vehicle` on 744 well×day rows; (d) **Trujillo 2019**: binary `Drugs vs Control` on 30 s windows (session-confound sanity benchmark). |
| **Rung 2: Well / culture-held-out** | `StratifiedGroupKFold` / `LeaveOneGroupOut` holding out entire wells or cultures | (a) **Kapucu 2022**: GroupKFold by `well` on the exact same 30 s spike-window features AND on the 8 `meaRtools` well-level CSV features; (b) **Lonardoni 2018**: Leave-One-Culture-Out (`d1..d4` for BIC); (c) **Pavlinek 2026 E2**: GroupKFold by `well_uid` (all 8 days of a well held out together); (d) **EPA NFA DIV 12**: random 5-fold across wells (`treated` high-dose vs `vehicle`, and active vs inactive DNT reference compounds using the 17 MEA endpoints). |
| **Rung 3: Plate- & culture-date-held-out** | `GroupKFold` by `apid.date` (166 plates), by `date` (45 culture dates), and by `treatment` (chemical-held-out) | **EPA NFA DIV 12**: exact same 17-endpoint tasks as Rung 2d, comparing random well split vs plate-held-out vs culture-date-held-out vs chemical-held-out (and raw `rval` vs plate-vehicle-normalized `z.val`!). |
| **Rung 4: Donor-line-held-out** | `LeaveOneGroupOut` by `cell_line` (4 human donor lines) | **Pavlinek 2026 E2**: train on 3 human donor lines, test on held-out donor line (`KOLF`, `SCT`, `H9`, `H1`), both raw well features and batch/line-centered features. |
| **Rung 5: Species-held-out transfer (`Rat ↔ Human`)** | Train on Rat plate (42 wells), test on Human hPSC plate (24 wells), and reverse (`Human → Rat`) | **Kapucu 2022**: 6-class pharmacology (`Control`, `CNQX`, `D-AP5`, `GABA`, `Gabazine`, `KainicAcid`) using the shared 8 `meaRtools` well features AND shared spike-window features, comparing **(i) raw post-drug features** vs **(ii) per-well baseline-normalized log-ratios** `log((Pharma + ε) / (Baseline + ε))`. |

---

## 6. What will be reported regardless of outcome

1. Every variance component (including zeros or boundary estimates) with parametric bootstrap 95% CIs and sample sizes `(N_rows, N_wells, N_plates, N_batches, N_donors)`.
2. Any convergence warnings or boundary singularities in REML mixed models (with fallback/sensitivity checks).
3. Every rung's macro-AUROC, balanced accuracy, per-fold spread, and permutation null distribution — including null/chance results (e.g., if `E2 vs Vehicle` is near chance across donor lines or if `Rat → Human` transfer fails on raw features).
4. Explicit **"What was not checked"** section listing every limitation (e.g., Kapucu has 1 plate per species; EPA NFA is rat cortical developmental rather than human hiPSC acute seizure; Trujillo is 1 file pair with session confounding; no new wet-lab recordings were collected).
5. Any exploratory follow-up added after inspecting results will be labeled explicitly as **Post-hoc / Exploratory** and separated from pre-registered tables.
