# Empirical Variance Components, FDA NAM Statistical Power, and Split-Leakage Audit for Neural MEA Pharmacology

**Pre-registration lock:** [PREREGISTRATION.md](PREREGISTRATION.md) (originally locked at commit `3a29251` on 18 December 2026 prior to computing or inspecting any electrophysiological outcome statistics, ICCs, effect sizes, or classifier scores).  
**Package & tests:** [`src/meavalidate/`](src/meavalidate/) (`8/8` unit tests passing in [`tests/`](tests/), including exact analytical REML gradient verification `< 1e-5`, crossed REML agreement with `statsmodels.MixedLM`, Type-I calibration, and `GroupedMEACV` zero-overlap invariants).  
**Derived tables & figures:** [`results/part1/`](results/part1/), [`results/part2/`](results/part2/), [`results/sensitivity/`](results/sensitivity/), [`results/figures/`](results/figures/).

---

## Executive summary

1. **Roughly half (48–69%) of baseline neural MEA variance sits above the individual well—overwhelmingly in differentiation/culture batch, not well noise.** Across two independent preparations analyzed strictly separately:
   - **Human 6-donor cerebral organoid MEAs (Pavlinek et al. 2026, $N=920$ rows across 6 donor lines, 3 batches, 9 partially crossed plates, 5 ages):** differentiation batch (`donor_line × batch`) accounts for **41.2%** of `log1p(MFR)` variance (95% bootstrap CI `[0.112, 0.554]`), **23.5%** of `log1p(burst_freq)`, **27.9%** of `burst_pct`, and **38.5%** of `n_active_electrodes`, while shared plate main effects are near zero (`0.000–0.014`). At mature age (`age_DPD = 29`, $N=198$), `batch` rises to **61.3%** for `log1p(MFR)` and **59.1%** for normalized cross-correlation synchrony (median non-well variance **48.3%**).
   - **Rat primary cortical MEA vehicle controls (US EPA ToxCast NFA DIV-12, $N=955$ vehicle wells across 166 plates and 45 culture dates):** culture date (batch) accounts for **43.0%** of `log1p(firing_rate_mean)` (95% CI `[0.281, 0.556]`), **48.5%** of `log1p(burst_rate)`, **55.6%** of `log1p(network_spike_number)`, **50.2%** of `mutual_information_norm`, and **50.5%** of `correlation_coefficient_mean`; adding plate-within-date (`9.6–21.2%`) puts **total non-well clustering at 47.1–69.0%** across core endpoints (median **52.7%**).
2. **Ignoring plate/batch clustering inflates false positives up to 9× nominal $\alpha = 0.05$, while same-plate pairing cuts required sample size sharply.** Under null treatment ($\delta = 0$, $S=2{,}000$ Monte Carlo simulations anchored to Pavlinek DPD-29 ICCs), a naive well-level Welch $t$-test in a between-plate design (`4 donors × 2 plates/donor × 12 wells/plate`) rejects **45.3%** of null experiments instead of 5%, whereas a donor-level paired test stays calibrated at **5.1%**. Placing drug and vehicle on the **same plate** (`within_plate`) reaches $\ge 80\%$ donor-level power at $d = 1.0\text{ SD}$ with **3 donors × 1 plate × 12 wells/arm** (or **3 dates × 2 plates × 6 wells/arm** for EPA rat), whereas a `between_plate` design requires **6 donors × 3 plates** at $d = 1.0\text{ SD}$ and fails to reach 80% power anywhere in the grid at $d = 0.5\text{ SD}$ (max power 56.7%).
3. **Small reference-compound validation panels leave wide uncertainty bounds under FDA March 2026 §III.D.** Exact Clopper-Pearson 95% confidence intervals show that a 3-negative-compound specificity arm (matching HESI NeuTox's 10+3 panel) yields a 95% CI of **`[0.292, 1.000]`** even at 3/3 (100% observed) and **`[0.094, 0.992]`** at 2/3; a 10-positive arm at 9/10 yields **`[0.555, 0.997]`** (width `0.442`). Narrowing the 95% CI width below `0.25` at 90% sensitivity/specificity requires **$N \ge 30$ compounds per arm** (`27/30`: `[0.735, 0.979]`, width `0.244`).
4. **Random time-window splits leak well/culture identity even on completely permuted random labels (`0.74–0.995` null AUROC), whereas multi-plate screens with per-plate vehicle normalization actually generalize.**
   - On **Lonardoni et al. 2018** (4,096-ch CMOS MEA spikes, 30 s windows), `BIC vs basal` (4 cultures) collapses from `0.935` (LogReg) / `0.984` (RF) under random window split to **`0.573` / `0.629`** under Leave-One-Culture-Out CV (**−0.362 / −0.355 AUROC**); crucially, the **permuted-label null** under random window split scored **`0.856`** ($p = 0.347$), proving window splitting memorizes recording identity. `APV vs basal` (2 cultures) drops from `1.000` (null `0.995`) to `0.743` (LogReg) / `0.521` (RF).
   - On **Kapucu et al. 2022** (6-class pharmacology, 30 s windows), RF drops from `0.953 → 0.792` (Rat, 42 wells) and `0.969 → 0.843` (hPSC, 24 wells) when moving from window-random to well-held-out CV, while the permuted-label null collapses from `0.740 / 0.803` back to true chance (`0.471 / 0.446`).
   - On **Pavlinek et al. 2026 E2** (4 human donor lines, 10 nM 17β-estradiol vs vehicle, 744 well×day rows), repeated-day random splits create an apparent signal (`0.573` LogReg / `0.649` RF, permuted null `0.632`) that vanishes completely to chance under well-held-out (`0.462 / 0.431`) and donor-line-held-out (`0.488 / 0.474`) CV.
   - On **EPA ToxCast NFA DIV-12** (166 plates, 45 culture dates, 241 chemicals), holding out entire plates, culture dates, or chemicals causes minimal degradation on `EPA_Active vs Inactive` (`0.919 → 0.904` raw; `0.887 → 0.884` z-val), and **same-plate vehicle z-scoring (`z.val`) boosts cross-date `HighDose vs Vehicle` RandomForest AUROC by `+0.174` (`0.737 → 0.911`)** while shrinking the Well→Date gap from `−0.057` to `−0.008`.
   - On **Kapucu Rung 5 cross-species transfer (`Rat ↔ Human hPSC`, identical 6 drugs & doses)**, raw post-drug features fail completely (`Rat → Human`: LogReg `0.373`, BalAcc `0.083`, $p = 0.86$; spike-well `0.444`, $p = 0.69$), while **per-well baseline-normalized log-ratios** rescue `Rat → Human` transfer to **`0.725` (LogReg, $p = 0.040$, BalAcc `0.500`) / `0.798` (RF)** on spike features and **`0.669–0.702`** on `meaRtools` features (**+0.28 to +0.30 AUROC**).

---

## Deviations & data-hygiene notes relative to `PREREGISTRATION.md` (`3a29251`)

All deviations were forced by missing/non-finite fields discovered when loading the files (none were chosen after inspecting outcomes):

1. **Pavlinek synchrony column:** `Synchrony Index` (and `Kreuz SPIKE Distance`) contained $N = 0$ non-null entries in `Well_averages_developmenttimecourse_withNAP.csv`. We substituted Axion's populated synchrony column in the same table, `Area Under Normalized Cross-Correlation` ($N = 920$ finite).
2. **Pavlinek NAP clustering coefficient (`CC`):** Contained 65 `inf` entries (out of 725 non-null rows); `np.isfinite` filtering retained $N = 660$ finite rows.
3. **EPA NFA active-hit label (Part 2 Task B):** `Chem_243_mfr_chem_class_Jul_21_TJS.xlsx`'s `dev` column encodes testing mode (`'mc'` = 242, `'sc'` = 1), not binary activity. We used EPA's `tcplfit2` AUC table (`AUC_analysis_tcplfit2_res_30Apr2025.xlsx`, `max hitcall >= 0.9` per chemical = EPA's standard active-hit criterion: 157 active vs 84 inactive chemicals).
4. **EPA synchrony endpoint naming:** `dat2_apid.date.csv` names the synchrony endpoints `mutual_information_norm` and `correlation_coefficient_mean`. Both were fit by exact REML on all $N = 955$ vehicle wells.

---

## Part 1: FDA March 2026 NAMs / ISTAND `DDT-IST-000074` Variance & Power Analysis

### 1.1 Empirical variance decompositions (stratified by preparation)

![Empirical variance decompositions across Pavlinek 2026 human organoids and EPA NFA DIV-12 rat cortical vehicle controls](results/figures/fig1_variance_decompositions.png)

#### Table 1A — Pavlinek et al. 2026: 6 human donor lines × 3 batches × 9 partially crossed plates (`age_DPD` controlled, $B=500$ bootstrap CIs for primary)

| Endpoint | Tier | $N$ | $\text{ICC}_{\text{donor}}$ [95% CI] | $\text{ICC}_{\text{batch}}$ [95% CI] | $\text{ICC}_{\text{plate}}$ | $\text{ICC}_{\text{well}}$ | $\text{ICC}_{\text{resid}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `log1p_mfr` | Primary | 920 | 0.005 [0.000, 0.280] | **0.412** [0.112, 0.554] | 0.000 | 0.039 | 0.543 |
| `log1p_burst_freq` | Primary | 624 | 0.017 [0.000, 0.199] | **0.235** [0.023, 0.366] | 0.000 | 0.000 | 0.748 |
| `burst_pct` | Primary | 886 | 0.035 [0.000, 0.244] | **0.279** [0.041, 0.417] | 0.000 | 0.019 | 0.667 |
| `log1p_burst_dur` | Primary | 624 | 0.028 [0.000, 0.139] | **0.082** [0.000, 0.168] | 0.000 | 0.026 | 0.864 |
| `area_norm_xcorr` | Primary | 920 | 0.000 [0.000, 0.149] | **0.179** [0.018, 0.263] | 0.000 | 0.000 | 0.821 |
| `n_active_electrodes` | Secondary | 920 | 0.044 [0.000, 0.294] | **0.385** [0.067, 0.565] | 0.014 | 0.020 | 0.538 |
| `nap_eglob` | Secondary | 920 | 0.023 [0.000, 0.243] | **0.293** [0.071, 0.436] | 0.000 | 0.004 | 0.681 |
| `nap_cc` | Secondary | 660 | 0.000 [0.000, 0.032] | 0.033 [0.000, 0.063] | 0.000 | 0.000 | 0.967 |

*Mature cross-section (`age_DPD == 29`, $N=149\text{–}198$, 6 donor lines, 9 plates):* `log1p_mfr` $\text{ICC}_{\text{batch}} = 0.613$ `[0.094, 0.742]`, `area_norm_xcorr` $= 0.591$ `[0.079, 0.718]`, `burst_pct` $= 0.469$ `[0.049, 0.630]`, `log1p_burst_freq` $= 0.444$ `[0.000, 0.587]`, `log1p_burst_dur` $= 0.146$ `[0.000, 0.315]`.

#### Table 1B — US EPA ToxCast MEA NFA DIV-12 vehicle controls ($N=955$ wells, 166 plates, 45 culture dates; $B=500$ CIs for primary)

| Endpoint | Scale | $\text{ICC}_{\text{date}}$ [95% CI] | $\text{ICC}_{\text{plate}}$ [95% CI] | Total non-well ICC | $\text{ICC}_{\text{well resid}}$ | EPA DIV-12 $Z'_{\text{rob}}$ | EPA AUC $Z'_{\text{rob}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `firing_rate_mean` | `log1p` | **0.430** [0.281, 0.556] | **0.168** [0.112, 0.238] | **0.598** | 0.402 | −0.704 | 0.283 |
| `burst_rate` | `log1p` | **0.485** [0.326, 0.601] | **0.116** [0.066, 0.185] | **0.601** | 0.399 | −0.186 | 0.453 |
| `burst_duration_mean` | `log1p` | **0.403** [0.272, 0.524] | **0.105** [0.054, 0.154] | **0.508** | 0.492 | −2.549 | 0.427 |
| `per_burst_spike_percent` | `raw` | **0.375** [0.251, 0.478] | **0.096** [0.045, 0.147] | **0.471** | 0.529 | 0.833 | 0.746 |
| `network_spike_number` | `log1p` | **0.556** | 0.051 | **0.607** | 0.393 | 0.297 | 0.356 |
| `mutual_information_norm` | `raw` | **0.502** | **0.189** | **0.690** | 0.310 | −1.030 | 0.418 |
| `correlation_coefficient_mean` | `raw` | **0.505** | **0.160** | **0.665** | 0.335 | −0.933 | 0.597 |
| `active_electrodes_number` | `raw` | 0.136 | **0.183** | 0.319 | 0.681 | 0.940 | 0.713 |

### 1.2 Type-I error inflation & nested Monte Carlo power grids ($S = 2{,}000$ sims/cell)

![Type-I error inflation and human hiPSC MEA power curves](results/figures/fig2_type1_inflation_and_power_curves.png)

| Regime | Assignment | $d = 0.5\text{ SD}$ (Q25) | $d = 0.8\text{ SD}$ (moderate) | $d = 1.0\text{ SD}$ (EPA med.) | $d = 1.5\text{ SD}$ (strong tool drug) |
|---|---|---|---|---|---|
| **Human hiPSC** (Pavlinek ICCs) | **Within-plate paired** | 4 donors × 2 plates × 12 wells (87.6%) | 3 donors × 2 plates × 12 wells (89.7%) | 3 donors × 1 plate × 12 wells (82.2%) | 3 donors × 1 plate × 6 wells (86.3%) |
| **Human hiPSC** (Pavlinek ICCs) | **Between-plate** | *Not reached* (max 56.7%) | 8 donors × 3 plates × 2 wells (80.2%) | 6 donors × 3 plates × 2 wells (80.8%) | 4 donors × 3 plates × 2 wells (80.2%) |
| **Rat Cortical** (EPA ICCs) | **Within-plate paired** | 4 dates × 3 plates × 8 wells (89.2%) | 3 dates × 2 plates × 8 wells (81.7%) | 3 dates × 2 plates × 6 wells (85.7%) | 3 dates × 1 plate × 6 wells (88.2%) |
| **Rat Cortical** (EPA ICCs) | **Between-plate** | 6 dates × 3 plates × 8 wells (81.8%) | 4 dates × 3 plates × 6 wells (83.1%) | 4 dates × 2 plates × 4 wells (80.0%) | 3 dates × 2 plates × 6 wells (82.8%) |

### 1.3 Reference-compound validation panel precision (FDA March 2026 §III.D)

![FDA March 2026 Section III.D reference-compound panel precision](results/figures/fig3_reference_panel_ci_widths.png)

| Compounds per arm ($N$) | Benchmark context | Observed 80% — exact 95% CI (width) | Observed 90% — exact 95% CI (width) |
|---:|---|---|---|
| **3** | HESI NeuTox negative arm ($N=3$) | `2/3` (66.7%): `[0.094, 0.992]` (**0.897**) | `3/3` (100%): `[0.292, 1.000]` (**0.708**) |
| **10** | HESI NeuTox positive arm ($N=10$) | `8/10` (80.0%): `[0.444, 0.975]` (**0.531**) | `9/10` (90.0%): `[0.555, 0.997]` (**0.442**) |
| **20** | Mid-sized qualification arm | `16/20` (80.0%): `[0.563, 0.943]` (**0.379**) | `18/20` (90.0%): `[0.683, 0.988]` (**0.305**) |
| **30** | Kosnik 2020 Table S1 negatives ($N=32$) | `24/30` (80.0%): `[0.614, 0.923]` (**0.309**) | `27/30` (90.0%): `[0.735, 0.979]` (**0.244**) |
| **50** | Large panel (cf. Kosnik S1 pos $N=41$) | `40/50` (80.0%): `[0.663, 0.900]` (**0.237**) | `45/50` (90.0%): `[0.782, 0.967]` (**0.185**) |

---

## Part 2: Five-Rung MEA Split-Leakage & Generalization Ladder

![Five-rung MEA split-leakage ladder and cross-species transfer recovery](results/figures/fig4_mea_split_leakage_ladder.png)

| Dataset & Task ($N$ samples) | Rung | LogReg AUROC (BalAcc) | RF AUROC (BalAcc) | SVM AUROC (BalAcc) | Permuted-Null AUROC mean [95th] ($p$) |
|---|---|---:|---:|---:|---:|
| **Lonardoni BIC** (4 cultures, 184 × 30 s) | Rung 1: Window Random (leaky) | 0.935 (0.870) | 0.984 (0.897) | 0.952 (0.837) | **0.856** [0.962] ($p=0.347$) |
| **Lonardoni BIC** (4 cultures, 184 × 30 s) | Rung 2: Culture Held-Out (LOCO) | **0.573** (0.696) | **0.629** (0.533) | 0.762 (0.696) | 0.498 [0.641] ($p=0.317$) |
| **Lonardoni APV** (2 cultures, 164 × 30 s) | Rung 1: Window Random (leaky) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | **0.995** [1.000] ($p=0.535$) |
| **Lonardoni APV** (2 cultures, 164 × 30 s) | Rung 2: Culture Held-Out (LOCO) | **0.743** (0.557) | **0.521** (0.386) | 0.600 (0.371) | 0.394 [0.743] ($p=0.535$) |
| **Kapucu Rat** (6 drugs, 42 wells, 2,478 × 30 s) | Rung 1: Window Random (leaky) | 0.897 (0.634) | 0.953 (0.747) | 0.898 (0.648) | **0.740** [0.784] ($p=0.010$) |
| **Kapucu Rat** (6 drugs, 42 wells, 2,478 × 30 s) | Rung 2: Well Held-Out | **0.801** (0.554) | **0.792** (0.519) | 0.746 (0.504) | 0.471 [0.564] ($p=0.010$) |
| **Kapucu hPSC** (6 drugs, 24 wells, 1,416 × 30 s) | Rung 1: Window Random (leaky) | 0.933 (0.681) | 0.969 (0.787) | 0.944 (0.714) | **0.803** [0.854] ($p=0.010$) |
| **Kapucu hPSC** (6 drugs, 24 wells, 1,416 × 30 s) | Rung 2: Well Held-Out | **0.825** (0.509) | **0.843** (0.534) | 0.794 (0.487) | 0.446 [0.566] ($p=0.010$) |
| **Pavlinek E2** (4 donor lines, 744 well×days) | Rung 1: Row/Day Random (leaky) | 0.573 (0.543) | 0.649 (0.603) | 0.614 (0.590) | **0.632** [0.717] ($p=0.871$) |
| **Pavlinek E2** (4 donor lines, 744 well×days) | Rung 2: Well Held-Out | **0.462** (0.461) | **0.431** (0.460) | 0.461 (0.495) | 0.487 [0.629] ($p=0.644$) |
| **Pavlinek E2** (4 donor lines, 744 well×days) | Rung 4: Donor-Line LOGO (raw) | **0.488** (0.480) | **0.474** (0.461) | 0.513 (0.516) | 0.499 [0.623] ($p=0.554$) |
| **EPA NFA HighDose vs Veh** (`raw rval`, $N=1{,}787$) | Rung 2 → 3b Culture Date Held-Out | 0.779 → **0.746** | 0.794 → **0.737** | 0.788 → **0.743** | 0.499 [0.524] ($p=0.010$) |
| **EPA NFA HighDose vs Veh** (`plate z.val`, $N=1{,}787$) | Rung 2 → 3b Culture Date Held-Out | 0.804 → **0.783** | 0.919 → **0.911** | 0.894 → **0.887** | 0.495 [0.520] ($p=0.010$) |
| **EPA NFA Active vs Inactive** (`z.val`, $N=835$) | Rung 2 → 3c Chemical Held-Out | 0.887 → 0.884 | 0.920 → 0.918 | 0.888 → 0.886 | 0.500 [0.558] ($p=0.010$) |
| **Kapucu Rat → Human** (`spike_well`, raw) | Rung 5: Species Transfer | 0.444 (0.125) | 0.611 (0.250) | 0.444 (0.333) | 0.521 ($p=0.693$) |
| **Kapucu Rat → Human** (`spike_well`, baseline norm) | Rung 5: Species Transfer | **0.725** (0.500) | **0.798** (0.417) | **0.717** (0.583) | 0.501 (**$p=0.040$**) |
| **Trujillo 2019** (12+12 wells, 192 × 30 s, sanity) | Rung 1 → Rung 2 (same 2 files) | 0.568 → 0.422 | 0.801 → 0.547 | 0.562 → 0.443 | 0.662 → 0.471 |

---

## Post-hoc / Sensitivity Analyses (added after inspecting pre-registered results)

![Donor-by-drug heterogeneity sensitivity and Kapucu Rat-to-Human confusion matrices](results/figures/fig5_sensitivity_and_confusion.png)

### S1. Sensitivity to non-zero `donor × drug` interaction heterogeneity
Because Pavlinek's 10 nM E2 perturbation had near-zero mean effect, $\hat{\sigma}^2_{\text{donor}\times\text{drug}} = 0.000$ in the pre-registered grid. Sweeping $\sigma^2_{\text{donor}\times\text{drug}} \in \{0.00, 0.05, 0.15, 0.25\}$ (within-plate paired human hiPSC design, 2 plates/donor, 6 wells/arm/plate, $d = 1.0\text{ SD}$, $S=2{,}000$ sims/cell) shows that required independent donor lines for $\ge 80\%$ power rise from **3 donors** ($\sigma^2_{\text{donor}\times\text{drug}}=0$, 83.0%) → **4 donors** (at 0.05, 92.8%) → **5–6 donors** (at 0.15, 97.6% at 6; at 0.25, 64.6% at 4 and **91.0% at 6**).

### S2. Per-drug mechanism breakdown of Kapucu Rat → Human hPSC transfer
Decomposing the Rat→Human `LogReg_L2` spike-well predictions across the 24 human hPSC wells (4 wells per drug) shows why baseline normalization rescues cross-species transfer from 3/24 (12.5%) to 12/24 (50.0%):
- **Perfectly transferred classes (4/4 each = 100% recall):** `Control` (4/4), **`Gabazine`** (GABA-A convulsant/seizurogenic antagonist, 4/4), and **`CNQX`** (AMPA blocker / network silencer, 4/4).
- **Collapsed silencer classes:** `D-AP5` (4/4), `GABA` (4/4), and `KainicAcid` (4/4) were all predicted as `CNQX`—meaning cross-species linear transfer cleanly separates **unchanged Control vs hyperexcitable/seizurogenic (Gabazine) vs network-silencing mechanisms**, while fine-grained discrimination *among* distinct network-suppressing mechanisms does not transfer linearly on 8 coarse spike features.

---

## What was not checked (explicit limits)

1. **No human hiPSC acute seizure multi-plate dataset is public:** Part 1's human variance components come from Pavlinek et al.'s dissociated human cerebral organoids (6 lines, 9 plates), while multi-plate chemical variance and effect-size distributions come from EPA's rat cortical developmental Network Formation Assay (166 plates, 45 dates). Neither is identical to Axion BioSystems' 2D hiPSC acute seizure-liability MEA assay (`DDT-IST-000074`), so all estimates are kept strictly stratified.
2. **Kapucu et al. 2022 has only 1 pharmacology plate per species** (24 active human wells, 42 active rat wells), so Rung 5 is a single-plate-to-single-plate cross-species test.
3. **Inter-laboratory / site variance ($\sigma^2_{\text{site}}$) was not estimated:** Pavlinek (KCL), EPA NFA (EPA CCTE), and Kapucu (Tampere) are each single-site datasets; multi-site studies add another variance layer above batch/plate, making the sample sizes here **lower bounds** for multi-site qualification studies.
4. **Trujillo 2019 LFP spectra were not used:** We evaluated only 30 s spike-train features on Trujillo 2019 (`LFP_Sp_161217*.mat`) as a sanity benchmark.
5. **EPA acute 384-chemical well-level variance (`invitrodb v4.3` MySQL):** `clowder.edap-cluster.com` was unreachable during data acquisition; Kosnik 2020 `Table S1`/`S3` supplied acute reference-panel counts (`41` neuroactives, `32` negatives, `237` active chemicals) only.
