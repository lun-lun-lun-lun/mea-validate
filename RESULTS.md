# Empirical Variance Components, FDA NAM Statistical Power, and Split-Leakage Audit for Neural MEA Pharmacology

**Version:** `0.2.0` (post-audit remediation, EPA Kosnik 2020 acute MEA ingestion, 4-level multi-site planning, `1,000`-perm BH-FDR/Holm Rung 5, and Trujillo LFP spectral audit).  
**Pre-registration lock:** [PREREGISTRATION.md](PREREGISTRATION.md) (originally locked at pre-release commit `3a29251` on 18 December 2026 prior to computing or inspecting any electrophysiological outcome statistics, ICCs, effect sizes, or classifier scores; see provenance & v0.2.0 errata note).  
**Package & tests:** [`src/meavalidate/`](src/meavalidate/) (`28/28` unit & Node-backed JS math parity tests passing in [`tests/`](tests/) with zero warnings, covering exact analytical REML gradients `< 1e-5`, crossed REML agreement with `statsmodels.MixedLM`, exact replicate-level composite bootstrap CIs, 3-level & balanced/unbalanced 4-level multi-site Type-I calibration + Röver-Knapp-Hartung precision weighting, `GroupedMEACV` zero-overlap invariants, BH-FDR/Holm parity vs `scipy`, 60 Hz notch-masked LFP PSD extraction, and exact `docs/index.html` Imhof & noncentral-$t$ calculator parity against `scipy` & Monte Carlo).  
**Derived tables & figures:** [`results/part1/`](results/part1/), [`results/part2/`](results/part2/), [`results/sensitivity/`](results/sensitivity/), [`results/figures/`](results/figures/).

---

## Executive summary

1. **Across three independent, strictly stratified neural MEA preparations, 47–69% of baseline electrophysiological variance sits above the individual well—overwhelmingly in differentiation/culture batch:**
   - **Human 6-donor cerebral organoid MEAs (Pavlinek et al. 2026, $N=920$ rows across 6 donor lines, 15 line×batch groups, 9 partially crossed plates, 5 ages):** differentiation batch (`donor_line × batch`) accounts for **41.2%** of `log1p(MFR)` variance (exact `batch + plate` 95% bootstrap CI `[0.129, 0.555]`), **23.5%** of `log1p(burst_freq)`, **27.9%** of `burst_pct`, and **38.5%** of `n_active_electrodes`. At mature age (`age_DPD = 29`, $N=149\text{–}198$), median total non-well variance is **54.3%** (`log1p_mfr`: **62.7%**, 95% CI `[0.368, 0.756]`), rising to **58.9%** when restricted strictly to Pavlinek's single connected 4-donor bipartite component (`{H1, H9, KOLF, SCT}` on Plates `2, 3, 4, 5, 41, 42`; `max LRT(plate) = 0.0000`).
   - **Rat primary cortical developmental MEAs (US EPA ToxCast NFA DIV-12, $N=955$ vehicle wells across 166 plates and 45 culture dates):** across all 6 pre-registered primary endpoints, culture date (`37.5–50.5%`) + plate-within-date (`9.6–18.9%`) place **total non-well clustering at 47.1–69.0%** (**median 60.0%**; `firing_rate_mean`: `59.8%` `[0.485, 0.684]`; `mutual_information_norm`: `69.0%` `[0.590, 0.757]`). Longitudinally across `DIV 5, 7, 9, 12` ($N=1{,}038$ QC wells/DIV), non-well clustering is already `43–73%` at DIV 5 and `48–69%` at DIV 12 as plate-level variance grows from `4–8%` to `11–24%`.
   - **Rat primary cortical acute pharmacology MEAs (US EPA Kosnik et al. 2020, DOI `10.23719/1504294`, $N=9{,}053$ QC wells, `598` DMSO + `403` Bicuculline controls across `206` unique assay plates & `69` recording dates):** DMSO baseline non-well clustering spans **55.9–66.6%** (**median 63.1%**, `log1p_mfr`: **66.6%** `[0.576, 0.732]`; across all `9,053` QC wells: median **57.7%**). Crucially, even after subtracting each well's paired baseline (`DOSE − BASELINE`), **33.7–48.3%** of DMSO drift variance still clusters by date & plate—and across **204 paired plates and 69 culture dates**, real acute GABA-A convulsant exposure (**Bicuculline vs DMSO**) exhibits strong empirical **batch × drug heterogeneity** (`median var(date × BIC) / bl_var = 0.301`, range `0.248–0.570` across 5 endpoints and `5.15` on `log1p_burst_dur` where `d = +4.38 SD`, with `39–68%` of plate-difference variance sitting between culture dates!).
2. **Ignoring batch, plate, or inter-laboratory clustering inflates false positives up to 11.2× nominal $\alpha = 0.05$; within-plate pairing cuts required physical plate counts up to 10×:**
   - Under $\delta = 0$ ($S=2{,}000$ sims/cell), a naive well-level Welch $t$-test rejects **47.3%** (Human hiPSC between-plate, 16 plates, 9.5× nominal) and **56.1%** (EPA Rat unpaired culture dates, 16 plates, **11.2× nominal**; even plate-level testing rejects **15.5%**, 3.1× nominal), whereas top-level paired/clustered inference (`5.0–5.3%`) and exact balanced REML LMM stay calibrated.
   - In a **4-level multi-site FDA ISTAND study** (`L = 4` labs × `3` donors/lab × `2` within-plate plates), even **donor-level paired inference** that ignores inter-lab × drug heterogeneity ($\sigma^2_{\text{site}\times\text{trt}} = 0.05\text{–}0.25$) inflates Type-I error to **12.7–21.3%** (`2.5–4.3×` nominal), whereas site-level (`4.7–5.6%`) and 4-level REML LMM (`4.9–5.9%`) stay calibrated and require **3 → 4 → 5 independent laboratories** for $\ge 80\%$ power at $d = 1.0\text{ SD}$.
3. **Small reference-compound validation panels leave wide uncertainty bounds under FDA March 2026 Draft Guidance §III.C–D (nonbinding recommendations):** a 3-negative-compound specificity arm (HESI NeuTox 10+3 panel) yields an exact Clopper-Pearson 95% CI of **`[0.292, 1.000]`** (width `0.708`) even at 3/3; narrowing 95% CI width below `0.25` at 90% accuracy requires **$N \ge 30$ compounds/arm** (`27/30`: `[0.735, 0.979]`, width `0.244`).
4. **Random time-window splits leak well/culture identity even on scrambled labels (`0.75–1.00` null AUROC) on both spikes and LFP, whereas leakage-free normalization rescues cross-date and cross-species generalization:**
   - **Lonardoni et al. 2018** (4,096-ch CMOS, exact `7702/7022/7021 Hz`, exact $2^U$ enumeration): `BIC vs basal` scores `0.966 / 0.972` (LogReg/RF) under random window splits (**exact $2^4$ null `0.900 / 0.979`**, $p = 0.25 / 1.00$); under Leave-One-Culture-Out CV, pooled OOF drops to **`0.653 / 0.649`** while within-culture fold AUROC remains **`0.935 / 0.782`** (`APV`: OOF `0.659 / 0.517` vs fold `1.000 / 0.863`).
   - **Trujillo 2019 Spikes & LFP** (8 active physical wells, `1000 Hz` LFP with 60 Hz power-line notch): RF drops from `0.868 → 0.677` on spikes and **`0.778` (permuted null `0.774`, $p=0.463$) → `0.518`** on LFP spectral bandpowers when physical wells are held out.
   - **EPA Developmental NFA & Acute Kosnik 2020:** On EPA NFA `HighDose vs Vehicle`, **label-free plate robust z-scoring** boosts cross-date RF by **`+0.094` (`0.737 → 0.831`)** vs an extra **`+0.080`** vehicle-centering artifact in `plate_veh_zval_LEAKY_AUDIT` (`0.911`). On Kosnik Acute `BIC vs DMSO` (`69` dates), cross-date RF reaches **`0.997–0.998`**; on the **73 Kosnik Truth reference chemicals** (`41` Neuroactive vs `32` Negative), holding out plates alone still leaks chemical identity (`perm_null = 0.60–0.65`), whereas holding out chemicals (`Rung 3c`) restores exact chance null (`0.46–0.50`) with **`0.890` RF / `0.901` SVM** (`0.869 / 0.883` paired delta).
   - **Kapucu Rung 5 cross-species transfer (`Rat ↔ Human hPSC`, `1,000` permutations + 12-test BH-FDR/Holm):** raw features fail (`0.371–0.627`, 0/12 BH-FDR significant), whereas **per-well baseline log-ratios** lift every classifier in both directions—**5/12 survive BH-FDR (`q_BH = 0.024–0.041`)** and **2/12 survive strict Holm-Bonferroni (`p_Holm = 0.024–0.044`)** (`SVM_RBF` `Human→Rat spike_well = 0.797`, `Rat→Human meaRtools = 0.794`; `RF` `Rat→Human spike_well = 0.794`, `q_BH = 0.024`). In exploratory **3-class mechanism transfer** (`Control` vs `Hyperexcitable [Gabazine]` vs `NetworkSilencer`), baseline normalization reaches **`0.975–1.000` AUROC** (`BalAcc = 0.857–0.917`, `p_Holm = 0.012–0.044`).

---

## Deviations & `v0.1.0 → v0.2.0` Audit Remediation Log

All deviations from [`PREREGISTRATION.md`](PREREGISTRATION.md) were forced by data-file realities discovered during loading or full post-release audit (never post-hoc outcome selection):

1. **Pavlinek synchrony, NAP `CC`, & bipartite connectivity:** `Synchrony Index` and `Kreuz SPIKE Distance` had $N=0$ finite values (`Area Under Normalized Cross-Correlation` substituted; `CC` filtered with `np.isfinite`, retaining $N=660$). Programmatic BFS on `Well_averages_developmenttimecourse_withNAP.csv` (`pavlinek_design_connectivity.json`) confirmed **2 disconnected donor×plate components**: `{H1, H9, KOLF, SCT}` on Plates `2, 3, 4, 5, 41, 42` and `{272XX, 59XY}` on Plates `6, 7, 8`.
2. **Pavlinek E2 experimental design audit:** `Well_Averages_E2.csv` (`pavlinek_e2_design_audit.json`) mixes `408` baseline + `336` treated rows, `24` duplicate day-8 `KOLF_b1` baseline rows, and baseline-only `H1` / `SCT_b2`. `v0.2.0` filters strictly to the **3 treated donor lines (`H9`, `KOLF`, `SCT`; 48 wells, 336 treated rows)** plus paired `treated − baseline` delta models.
3. **EPA primary endpoints, 241-chemical canonical join, & Task A label-free control:** Fixed all 6 primary EPA endpoint names + $B=500$ CIs; reconciled 2 chemical-name aliases (`tributyltin methacrylate`, `loperamide`) for a 100% 241-chemical join; replaced leaky vehicle-centered `z.val` on `HighDose vs Vehicle` with **label-free plate robust Z-scoring** while preserving `plate_veh_zval_LEAKY_AUDIT` as a diagnostic control.
4. **US EPA Kosnik 2020 Acute MEA ingestion (Stage 1 post-audit discovery):** Acquired the official US EPA Public Domain well-level acute MEA archive (`DOI: 10.23719/1504294`, `pasteur.epa.gov`, SHA-256 verified) after `clowder.edap-cluster.com` remained unreachable. Forensic schema inspection caught **29 physical Axion MEA plates reused across 2–3 distinct recording dates** (`1,079` duplicate `(PlateID, WellID)` rows); disambiguating via `plate_uid = Date + "__" + PlateID` yields `206` clean assay plate runs across `69` dates with `0` duplicates. Analyzed strictly stratified (never pooled with developmental NFA or human organoids).
5. **Spike/LFP window extraction, Lonardoni `fs_hz`, & Trujillo 8 active wells:** Added 9th feature `mean_burst_dur_sec`, within-window top-64 channel selection, 2 s Kapucu boundary snap (`60×30 s`), exact embedded Lonardoni `SamplingFrequency` (`7702/7022/7021 Hz`) + `4096` ch denominator, dropped empty Trujillo wells `w00..w03` (8 active physical wells), and added 60 Hz power-line notch-masked Welch PSD LFP extraction at exact `fs_ds = 1000.0 Hz`.
6. **REML solver, 3-level & balanced/unbalanced 4-level multi-site power, `1,000`-perm FDR, & calculator hardening:** Added exact $-0.5\,\text{df}_{\text{REML}}\ln(2\pi)$ log-likelihood constant, fixed `statsmodels` non-alphabetical VC mapping, added exact replicate-level composite bootstrap CIs (`batch + plate`, `non-well total`), implemented `unpaired_top`, balanced REML LMM (`reject_reml_lmm`), and balanced + arbitrarily unbalanced 4-level `simulate_multisite_power_cell` (Röver-Knapp-Hartung hierarchical REML/HKSJ), upgraded Kapucu Rung 5 to `1,000` permutations with exact 12-test BH-FDR/Holm adjustment, replaced deprecated `SVC(probability=True)` with `_AdaptiveCalibratedRBFSVC`, and verified `docs/index.html` single-site, balanced multi-site, and exact Imhof (1961) unbalanced multi-site math via Node.js against `scipy` and Python Monte Carlo.

---

## Part 1: FDA March 2026 NAMs / ISTAND `DDT-IST-000074` Variance & Power Analysis

### 1.1 Empirical variance decompositions (strictly stratified across 3 preparations)

![Empirical variance decompositions across Pavlinek 2026 human organoids and EPA NFA DIV-12 rat cortical vehicle controls](results/figures/fig1_variance_decompositions.png)

#### Table 1A — Pavlinek et al. 2026: Human 6-donor organoids (`age_DPD` controlled, $B=500$ bootstrap CIs for primary, exact composite `batch + plate` CI)

| Endpoint | Tier | $N$ | $\text{ICC}_{\text{donor}}$ [95% CI] | $\text{ICC}_{\text{batch}}$ | $\text{ICC}_{\text{plate}}$ | **$\text{ICC}_{\text{batch+plate}}$ [exact 95% CI]** | $\text{ICC}_{\text{well}}$ | $\text{ICC}_{\text{resid}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `log1p_mfr` | Primary | 920 | 0.005 [0.000, 0.281] | 0.412 | 0.000 | **0.412** [0.129, 0.555] | 0.039 | 0.543 |
| `log1p_burst_freq` | Primary | 624 | 0.017 [0.000, 0.199] | 0.235 | 0.000 | **0.235** [0.054, 0.369] | 0.000 | 0.748 |
| `burst_pct` | Primary | 886 | 0.035 [0.000, 0.244] | 0.279 | 0.000 | **0.279** [0.087, 0.422] | 0.019 | 0.667 |
| `log1p_burst_dur` | Primary | 624 | 0.028 [0.000, 0.139] | 0.082 | 0.000 | **0.082** [0.003, 0.173] | 0.026 | 0.864 |
| `area_norm_xcorr` | Primary | 920 | 0.000 [0.000, 0.149] | 0.179 | 0.000 | **0.179** [0.046, 0.269] | 0.000 | 0.821 |
| `n_active_electrodes` | Secondary | 920 | 0.044 [0.000, 0.294] | 0.385 | 0.014 | **0.399** [0.136, 0.569] | 0.020 | 0.538 |
| `nap_eglob` | Secondary | 920 | 0.023 [0.000, 0.243] | 0.293 | 0.000 | **0.293** [0.111, 0.436] | 0.004 | 0.681 |
| `nap_cc` | Secondary | 660 | 0.000 [0.000, 0.032] | 0.033 | 0.000 | 0.033 [0.000, 0.068] | 0.000 | 0.967 |

*Mature cross-section (`age_DPD == 29`, $N=149\text{–}198$) & Identifiability Audit (`pavlinek_identifiability_audit.csv`, `pavlinek_design_connectivity.json`):* Total non-well ICC at DPD-29 is **0.627** `[0.368, 0.756]` (`log1p_mfr`), **0.591** `[0.336, 0.729]` (`area_norm_xcorr`), **0.543** `[0.281, 0.718]` (`burst_pct`), **0.444** `[0.226, 0.626]` (`log1p_burst_freq`), and **0.224** `[0.044, 0.420]` (`log1p_burst_dur`), with median **0.543**. Restricting strictly to the single connected 4-donor bipartite component (`{H1, H9, KOLF, SCT}` on Plates `2, 3, 4, 5, 41, 42`) raises median DPD-29 non-well ICC slightly to **0.589** (`log1p_mfr`: `0.719`), and adding `plate_number` over `batch_uid` yields `max LRT = 0.0000` across all primary endpoints.  
*Pavlinek E2 paired-baseline drop (`3 treated donor lines`, $N=336$ treated rows):* $\hat{\sigma}^2_{\text{donor}\times\text{E2}} \approx 0.000\text{–}0.014$, while subtracting each well's paired pre-treatment baseline (`treated − baseline`) reduces total outcome variance by **76.0%** (`log1p_mfr`), **79.1%** (`burst_pct`), and **90.1%** (`area_norm_xcorr`).

#### Table 1B — US EPA ToxCast MEA NFA DIV-12 vehicle controls (Rat Cortical Developmental, $N=955$ wells, 166 plates, 45 dates)

| Endpoint | Tier / Scale | $\text{ICC}_{\text{date}}$ [95% CI] | $\text{ICC}_{\text{plate}}$ [95% CI] | **Total non-well ICC [exact 95% CI]** | $\text{ICC}_{\text{well resid}}$ | DIV-12 $Z'_{\text{rob}}$ | AUC $Z'_{\text{rob}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `firing_rate_mean` | Primary (`log1p`) | **0.430** [0.281, 0.556] | **0.168** [0.112, 0.238] | **0.598** [0.485, 0.684] | 0.402 | −0.704 | 0.283 |
| `burst_rate` | Primary (`log1p`) | **0.485** [0.326, 0.601] | **0.116** [0.066, 0.185] | **0.601** [0.477, 0.687] | 0.399 | −0.186 | 0.453 |
| `burst_duration_mean` | Primary (`log1p`) | **0.403** [0.272, 0.524] | **0.105** [0.054, 0.154] | **0.508** [0.387, 0.604] | 0.492 | −2.549 | 0.427 |
| `per_burst_spike_percent` | Primary (`raw`) | **0.375** [0.251, 0.478] | **0.096** [0.045, 0.147] | **0.471** [0.369, 0.554] | 0.529 | 0.833 | 0.746 |
| `mutual_information_norm` | Primary (`raw`) | **0.502** [0.341, 0.608] | **0.189** [0.128, 0.274] | **0.690** [0.590, 0.757] | 0.310 | −1.030 | 0.418 |
| `correlation_coefficient_mean` | Primary (`raw`) | **0.505** [0.366, 0.612] | **0.160** [0.107, 0.224] | **0.665** [0.563, 0.740] | 0.335 | −0.933 | 0.597 |
| `network_spike_number` | Secondary (`log1p`) | **0.556** | 0.051 | **0.607** | 0.393 | 0.297 | 0.356 |
| `active_electrodes_number` | Secondary (`raw`) | 0.136 | **0.183** | 0.319 | 0.681 | 0.940 | 0.713 |

*Multi-DIV trajectory (`epa_multidiv_vehicle_variance.csv`, 169 plates, 45 dates, $N=1{,}038$ QC wells/DIV):* `firing_rate_mean` non-well ICC rises `0.432 (DIV 5) → 0.451 (DIV 7) → 0.675 (DIV 9) → 0.593 (DIV 12)`; `mutual_information_norm` stays `0.670–0.840`.  
*Stratified EPA effect sizes (`epa_effect_size_summary_stratified.csv`, $N=239$ chemicals):* Active hits (`hitcall >= 0.9`, $n=155$): Q25 `0.69–1.56 SD`, median `1.40–7.42 SD`; inactives ($n=84$): median `0.29–0.47 SD`; all combined ($n=239$): Q25 `0.29–0.50 SD`, median `0.88–1.49 SD`.

#### Table 1C — US EPA Kosnik et al. 2020 Acute Rat Cortical MEA (3rd Stratified Preparation: `206` assay plates, `69` dates, `9,053` QC wells)

| Endpoint | DMSO Baseline Non-Well [95% CI] (`N=598`) | All-QC Baseline Non-Well (`N=9,053`) | DMSO Paired Δ (`DOSE−BL`) Non-Well | **BIC vs DMSO Paired Effect $d$** | **Empirical `var(date×BIC) / bl_var`** (Plate-Diff Date ICC) |
|---|---:|---:|---:|---:|---:|
| `log1p_mfr` | **0.666** [0.576, 0.732] (date 0.485, pl 0.181) | **0.550** [0.471, 0.619] | **0.483** [0.377, 0.578] | `+1.71 SD` | **0.297** (`0.389`) |
| `log1p_burst_freq` | **0.624** [0.528, 0.699] (date 0.503, pl 0.121) | **0.520** [0.442, 0.583] | **0.382** [0.280, 0.461] | `+0.51 SD` | **0.570** (`0.568`) |
| `log1p_burst_dur` | **0.638** [0.548, 0.712] (date 0.463, pl 0.175) | **0.574** [0.492, 0.638] | **0.337** [0.245, 0.432] | `+4.38 SD` | **5.152** (`0.681`) |
| `burst_pct` | **0.559** [0.446, 0.647] (date 0.452, pl 0.107) | **0.581** [0.503, 0.639] | **0.483** [0.390, 0.567] | `+0.67 SD` | **0.305** (`0.613`) |
| `synchrony_index` | **0.593** [0.493, 0.669] (date 0.482, pl 0.111) | **0.620** [0.547, 0.681] | **0.451** [0.353, 0.540] | `+0.20 SD` | **0.248** (`0.613`) |
| `area_norm_xcorr` | **0.643** [0.554, 0.718] (date 0.552, pl 0.091) | **0.658** [0.578, 0.722] | **0.451** [0.350, 0.537] | `+1.15 SD` | **0.266** (`0.568`) |

*Key insight from Table 1C:* Across **204 real paired plates and 69 culture dates**, an acute GABA-A convulsant (`Bicuculline`) exhibits median `var(date × BIC) / bl_var = 0.301` (`plate-diff date ICC = 0.389–0.681`), empirically validating the upper end of our `var_top_x_trt` sensitivity sweep—and proving that **neither baseline subtraction nor within-plate DMSO pairing eliminates between-batch drug-effect heterogeneity**.

### 1.2 Type-I error inflation & nested Monte Carlo power grids ($S = 2{,}000$ sims/cell)

![Type-I error inflation and human hiPSC MEA power curves](results/figures/fig2_type1_inflation_and_power_curves.png)

*Physical plate accounting:* `within_plate` requires **$K \times P$ total plates**; `between_plate` and `unpaired_top` both require **$2 \times K \times P$ total plates**.

| Regime (Anchor ICCs) | Assignment (`total plates`) | $d = 0.5\text{ SD}$ | $d = 0.8\text{ SD}$ | $d = 1.0\text{ SD}$ | $d = 1.5\text{ SD}$ |
|---|---|---|---|---|---|
| **Human hiPSC** (`0.015 / 0.528 / 0.457`) | **Within-plate paired** (`K×P`) | 6 donors × 1 pl × 8 w (**6 pl**, 82.0%) | 4 donors × 1 pl × 8 w (**4 pl**, 86.3%) | 3 donors × 1 pl × 12 w (**3 pl**, 85.1%) | 3 donors × 1 pl × 6 w (**3 pl**, 89.3%) |
| **Human hiPSC** (`0.015 / 0.528 / 0.457`) | **Between-plate paired** (`2×K×P`) | *Not reached* (max 53.4%) | 8 donors × 3 pl/arm × 4 w (**48 pl**, 83.9%) | 8 donors × 2 pl/arm × 2 w (**32 pl**, 81.3%) | 8 donors × 1 pl/arm × 2 w (**16 pl**, 84.4%) |
| **Human hiPSC** (`0.015 / 0.528 / 0.457`) | **Unpaired donors** (`2×K×P`) | *Not reached* (max 54.5%) | 8/arm × 3 pl × 2 w (**48 pl**, 82.5%) | 6/arm × 2 pl × 12 w (**24 pl**, 81.1%) | 6/arm × 1 pl × 4 w (**12 pl**, 81.6%) |
| **Rat Dev.** (`0.461 / 0.139 / 0.400`) | **Within-plate paired** (`K×P`) | 6 dates × 1 pl × 8 w (**6 pl**, 86.9%) | 4 dates × 1 pl × 6 w (**4 pl**, 80.1%) | 4 dates × 1 pl × 4 w (**4 pl**, 83.4%) | 3 dates × 1 pl × 4 w (**3 pl**, 82.0%) |
| **Rat Dev.** (`0.461 / 0.139 / 0.400`) | **Between-plate, date-paired** (`2×K×P`) | *Not reached* (max 79.1%) | 4 dates × 3 pl/arm × 6 w (**24 pl**, 81.7%) | 6 dates × 1 pl/arm × 4 w (**12 pl**, 80.2%) | 4 dates × 1 pl/arm × 4 w (**8 pl**, 82.7%) |
| **Rat Dev.** (`0.461 / 0.139 / 0.400`) | **Unpaired culture dates** (`2×K×P`) | *Not reached* (max 18.4%) | *Not reached* (max 39.4%) | *Not reached* (max 57.6%) | 6/arm × 1 pl × 6 w (**12 pl**, 80.1%) |

### 1.3 Reference-compound validation panel precision (FDA March 2026 §III.C–D)

![FDA March 2026 Section III.C–D reference-compound panel precision](results/figures/fig3_reference_panel_ci_widths.png)

| Compounds per arm ($N$) | Benchmark context | Observed ~80% — exact 95% CI (width) | Observed ~90% — exact 95% CI (width) |
|---:|---|---|---|
| **3** | HESI NeuTox negative arm ($N=3$) | `2/3` (66.7%): `[0.094, 0.992]` (**0.897**) | `3/3` (100%): `[0.292, 1.000]` (**0.708**) |
| **5** | Small pilot arm | `4/5` (80.0%): `[0.284, 0.995]` (**0.711**) | `5/5` (100%): `[0.478, 1.000]` (**0.522**) |
| **10** | HESI NeuTox positive arm ($N=10$) | `8/10` (80.0%): `[0.444, 0.975]` (**0.531**) | `9/10` (90.0%): `[0.555, 0.997]` (**0.442**) |
| **20** | Mid-sized qualification arm | `16/20` (80.0%): `[0.563, 0.943]` (**0.379**) | `18/20` (90.0%): `[0.683, 0.988]` (**0.305**) |
| **30** | Kosnik 2020 Table S1 negatives ($N=32$) | `24/30` (80.0%): `[0.614, 0.923]` (**0.309**) | `27/30` (90.0%): `[0.735, 0.979]` (**0.244**) |
| **50** | Large panel (cf. Kosnik S1 pos $N=41$) | `40/50` (80.0%): `[0.663, 0.900]` (**0.237**) | `45/50` (90.0%): `[0.782, 0.967]` (**0.185**) |

---

## Part 2: Five-Rung MEA Split-Leakage & Generalization Ladder

![Five-rung MEA split-leakage ladder and cross-species transfer recovery](results/figures/fig4_mea_split_leakage_ladder.png)

All 195 evaluated rows live in [`results/part2/leakage_ladder_all_results.csv`](results/part2/leakage_ladder_all_results.csv), including per-classifier unit-preserving permutation nulls (`exact_2^U` complete enumeration for Lonardoni, `1,000` permutations + 12-test BH-FDR `perm_q_bh` and Holm `perm_p_holm` for Kapucu Rung 5).

| Dataset & Task ($N$ samples) | Rung | LogReg AUROC (BalAcc) | RF AUROC (BalAcc) | SVM AUROC (BalAcc) | Permuted Null / Adjusted Significance |
|---|---|---:|---:|---:|---:|
| **Lonardoni BIC** (4 cultures, 180×30 s) | Rung 1: Window Random (leaky) | 0.966 (0.894) | 0.972 (0.911) | 0.953 (0.894) | **0.900 / 0.979** (exact $2^4$, $p=0.250 / 1.000$) |
| **Lonardoni BIC** (4 cultures, 180×30 s) | Rung 2: Culture LOCO (*OOF* / *fold*) | **0.653** / **0.935** (0.689) | **0.649** / **0.782** (0.583) | 0.776 / 0.666 (0.683) | 0.504 / 0.461 (exact $2^4$, $p=0.250 / 0.375$) |
| **Lonardoni APV** (2 cultures, 166×30 s) | Rung 1: Window Random (leaky) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | **0.992 / 1.000** (exact $2^2$, $p=0.500 / 1.000$) |
| **Lonardoni APV** (2 cultures, 166×30 s) | Rung 2: Culture LOCO (*OOF* / *fold*) | **0.659** / **1.000** (0.511) | **0.517** / **0.863** (0.446) | 0.232 / 0.453 (0.371) | 0.330 / 0.337 (exact $2^2$, $p=0.500 / 0.500$) |
| **Kapucu Rat** (6 drugs, 42 w, 2,520×30 s) | Rung 1: Window Random (leaky) | 0.900 (0.633) | 0.954 (0.737) | 0.865 (0.650) | **0.749 / 0.913** ($p=0.010 / 0.048$) |
| **Kapucu Rat** (6 drugs, 42 w, 2,520×30 s) | Rung 2: Well Held-Out | **0.793** (0.546) | **0.770** (0.469) | 0.688 (0.481) | 0.479 / 0.466 ($p=0.010 / 0.048$) |
| **Kapucu hPSC** (6 drugs, 24 w, 1,440×30 s) | Rung 1: Window Random (leaky) | 0.938 (0.704) | 0.968 (0.795) | 0.913 (0.717) | **0.816 / 0.936** ($p=0.010 / 0.048$) |
| **Kapucu hPSC** (6 drugs, 24 w, 1,440×30 s) | Rung 2: Well Held-Out | **0.824** (0.515) | **0.850** (0.514) | 0.772 (0.467) | 0.449 / 0.453 ($p=0.010 / 0.048$) |
| **Pavlinek E2** (3 treated donors, 336 rows) | Rung 1: Row/Day Random (leaky) | 0.585 (0.574) | 0.592 (0.560) | 0.607 (0.607) | **0.615 / 0.663** ($p=0.693 / 0.951$) |
| **Pavlinek E2** (3 donors, raw / `treated−bl`) | Rung 4: Donor-Line LOGO | **0.446 / 0.485** | **0.401 / 0.425** | 0.463 / 0.505 | 0.474 / 0.457 ($p \ge 0.505$) |
| **EPA HighDose vs Veh** (`raw rval`, 164 pl) | Rung 2 → 3b Culture Date Held-Out | 0.780 → **0.747** | 0.794 → **0.737** | 0.787 → **0.732** | 0.499 / 0.482 ($p=0.010 / 0.048$) |
| **EPA HighDose vs Veh** (**`label-free Z`**) | Rung 2 → 3b Culture Date Held-Out | 0.822 → **0.801** | 0.847 → **0.831** | 0.848 → **0.831** | 0.498 / 0.475 ($p=0.010 / 0.048$) |
| **EPA HighDose vs Veh** (`z.val LEAKY AUDIT`) | Rung 2 → 3b Culture Date Held-Out | 0.804 → 0.782 | 0.919 → 0.911 | 0.894 → 0.887 | Target-centered audit (+0.080 artifact) |
| **EPA Active vs Inactive** (`plate veh z.val`, 241c) | Rung 2 → 3c Chemical Held-Out | 0.892 → **0.887** | 0.929 → **0.918** | 0.896 → **0.890** | 0.506 / 0.489 ($p=0.010 / 0.048$) |
| **Kosnik Acute BIC vs DMSO** (paired Δ, 69 dates) | Rung 2 → 3b Culture Date Held-Out | 0.998 → **0.998** | 0.997 → **0.997** | 0.996 → **0.996** | 0.494 / 0.504 ($p=0.010 / 0.048$) |
| **Kosnik Acute Truth-73** (`raw_dose`, 73 chems) | Rung 3a Plate → 3c Chem Held-Out | 0.885 → **0.839** | 0.915 → **0.890** | 0.915 → **0.901** | Plate null **0.60–0.65** → Chem null **0.48** |
| **Kosnik Acute Truth-73** (`paired Δ`, 73 chems) | Rung 3a Plate → 3c Chem Held-Out | 0.858 → **0.790** | 0.916 → **0.869** | 0.911 → **0.883** | Plate null **0.61–0.65** → Chem null **0.48** |
| **Kapucu Rat → Human** (`spike_well`, norm, 1k) | Rung 5: Species Transfer | **0.723** (0.500) | **0.794** (0.417) | **0.779** (0.500) | $q_{\text{BH}}$: LR 0.072 / **RF 0.024** / **SVM 0.039** |
| **Kapucu Human → Rat** (`spike_well`, norm, 1k) | Rung 5: Species Transfer | **0.623** (0.429) | **0.705** (0.310) | **0.797** (0.429) | $q_{\text{BH}}$: LR 0.152 / RF 0.056 / **SVM 0.024** ($p_{\text{Holm}}=0.024$) |
| **Kapucu Rat → Human** (`meaRtools`, norm, 1k) | Rung 5: Species Transfer | 0.667 (0.375) | 0.646 (0.333) | **0.794** (0.542) | **SVM $q_{\text{BH}}=0.024, p_{\text{Holm}}=0.044$** |
| **Kapucu Human → Rat** (`meaRtools`, norm, 1k) | Rung 5: Species Transfer | 0.545 (0.333) | 0.601 (0.310) | **0.699** (0.381) | **SVM $q_{\text{BH}}=0.041$** |
| **Trujillo 2019 Spikes** (8 active wells, 128 w) | Rung 1 → Rung 2 Physical Well | 0.580 → 0.368 | 0.868 → 0.677 | 0.334 → 0.440 | R2 null 0.496 / 0.505 ($p=0.891 / 0.146$) |
| **Trujillo 2019 LFP** (1000 Hz, 60 Hz notch, 128 w) | Rung 1 → Rung 2 Physical Well | 0.434 → 0.440 | **0.778 → 0.518** | 0.506 → 0.467 | R1 RF null **0.774** → R2 **0.509** ($p=0.463$) |

---

## Post-hoc / Sensitivity Analyses (added after inspecting pre-registered results)

![Donor-by-drug heterogeneity sensitivity and Kapucu Rat-to-Human confusion matrices](results/figures/fig5_sensitivity_and_confusion.png)

![4-Level multi-site ISTAND power, cross-preparation non-well ICCs, and 1,000-perm BH-FDR Rung 5](results/figures/fig6_multisite_identifiability_and_fdr.png)

### S1. Sensitivity to non-zero `donor × drug` interaction heterogeneity (`sensitivity_donor_x_drug_power.csv`)
Anchored to Pavlinek DPD-29 (within-plate paired, 2 plates/donor, 6 wells/arm/plate, $d = 1.0\text{ SD}$, $S=2{,}000$ sims/cell) and now empirically grounded by Kosnik Acute's real `var(date × BIC) = 0.301` across 69 dates: required independent donor lines for $\ge 80\%$ paired power rise from **3 donors** ($\sigma^2_{\text{donor}\times\text{drug}} = 0.00$: **86.0%**) → **4 donors** (at `0.05`: **94.6%**; at `0.15`: `79.4%`) → **5 donors** (at `0.15`: **93.8%**; at `0.25`: **83.7%**) → **6 donors** (at `0.25`: **92.0%**).

### S2. Bidirectional mechanism breakdown, pseudocount sweep, & exploratory 3-class mechanism transfer
- **6-class per-drug confusion (`cm_*.csv`, `LogReg_L2`):** `Rat → Human` improves from **2/24 (8.3%)** raw to **12/24 (50.0%)** baseline-normalized (`Control` 4/4, `Gabazine` 4/4, `CNQX` 4/4; `D-AP5`/`GABA`/`KainicAcid` collapse onto `CNQX`). `Human → Rat` improves from **5/42 (11.9%)** raw to **18/42 (42.9%)** (`Control` 7/7, `D-AP5` 6/7, `Gabazine` 4/7, `CNQX` 1/7).
- **Pseudocount & transform robustness (`sensitivity_kapucu_normalization_sweep.csv`, `LogReg_L2`):** `raw` (`0.450 / 0.531`) → `ε = 1e-3` (`0.723 / 0.623`) → `ε = 1e-2` (`0.750 / 0.633`) → `ε = 1e-1` (`0.754 / 0.631`) → `log1p_diff` (**`0.777`**, $p=0.020$ / **`0.655`**, $p=0.099$).
- **Exploratory 3-class mechanism transfer (`sensitivity_kapucu_3class_mechanism.csv`, `Control` vs `Hyperexcitable [Gabazine]` vs `NetworkSilencer`, `1,000` perms):** Raw features yield **0/6** BH-FDR significant evaluations (`q_BH = 0.165–0.586`, BalAcc `0.167–0.458`). Baseline normalization rescues both AUROC and balanced accuracy across the `1:1:4` imbalanced classes:
  - `logratio (ε = 1e-3)`: `Rat→Human` **RF `0.975`** (BalAcc **`0.875`**, `q_BH = 0.024`), **SVM `1.000`** (`0.667`, `q_BH = 0.024`); `Human→Rat` **LogReg `0.969`** (BalAcc **`0.857`**, **`p_Holm = 0.030`**), **RF `0.948`** (`0.714`, **`p_Holm = 0.035`**).
  - `log1p_diff`: `Rat→Human` **RF `0.988`** (BalAcc **`0.917`**, **`p_Holm = 0.044`**), **SVM `1.000`** (`0.750`, `q_BH = 0.025`); `Human→Rat` **LogReg `0.984`** (BalAcc **`0.786`**, **`p_Holm = 0.012`**), **RF `0.936`** (`0.691`, **`p_Holm = 0.025`**).

### S3. 4-Level Multi-Site FDA ISTAND Power & Donor-Pooled False-Positive Inflation (`sensitivity_multisite_power.csv`)
Sweeping `n_sites (L) ∈ {2, 3, 4, 5, 6, 8}` × `var_site_x_trt ∈ {0.00, 0.05, 0.15, 0.25}` (`K = 3` donors/dates per lab, `P = 2` within-plate plates, `W = 6` wells/arm/plate, `var_site = 0.15`, $d = 1.0\text{ SD}$, $S = 2{,}000$ sims/cell):
- **Human hiPSC multi-site (`var_top_x_trt = 0.05`):** Required independent labs for $\ge 80\%$ site-level paired power rise from **3 labs** (`var_site_x_trt = 0.00`: `98.4%`; `0.05`: `85.8%`) → **4 labs** (`0.15`: `88.8%`) → **5 labs** (`0.25`: `90.5%`, vs `77.5%` at 4 labs). Pooling all $4 \times 3 = 12$ donors while ignoring $\sigma^2_{\text{site}\times\text{trt}}$ inflates null Type-I error to **12.7% (`0.05`) → 19.9% (`0.15`) → 21.3% (`0.25`)** (`2.5–4.3×` nominal), whereas site-level (`4.7–5.6%`) and 4-level REML LMM (`4.9–5.9%`) stay calibrated.
- **Rat acute multi-site (`var_top_x_trt = 0.30`, anchored to empirical Kosnik BIC):** Required labs for $\ge 80\%$ power rise from **4 labs** (`0.00`: `97.8%`; `0.05`: `92.2%`) → **5 labs** (`0.15`: `93.0%`; `0.25`: `83.9%`), with donor-pooled null Type-I error reaching **11.6–14.8%** (`0.15–0.25`) vs **4.4–4.9%** for site-level inference.

---

## What was not checked (strictly wet-lab-irreducible bounds)

1. **No raw well-level multi-site / inter-laboratory MEA dataset is currently downloadable publicly:** The HESI NeuTox Phase II EPA catalog entry (`DOI: 10.23719/d-6pnm`, `clowder.edap-cluster.com`) timed out reproducibly during acquisition, and no other openly licensed well-level multi-lab neural MEA dataset was found on Zenodo, Figshare, Dryad, or OSF. Accordingly, $\sigma^2_{\text{site}}$ and $\sigma^2_{\text{site}\times\text{trt}}$ are modeled parametrically in Sensitivity S3 and the interactive calculator rather than estimated empirically.
2. **No public multi-plate human hiPSC acute-seizure MEA dataset exists:** Human variance components come from Pavlinek et al.'s dissociated human cerebral organoids (6 lines, 9 plates), while multi-plate chemical and acute convulsant (`BIC`) hierarchies come from US EPA rat cortical developmental NFA (166 plates, 45 dates) and US EPA Kosnik 2020 acute rat cortical MEA (206 plates, 69 dates). None is identical to Axion BioSystems' 2D hiPSC acute seizure-liability MEA assay (`DDT-IST-000074`), so all three preparations remain strictly stratified.
3. **Wet-lab design constraints of existing open datasets:** Pavlinek 2026's 6 donor lines split into 2 disconnected donor×plate components (`{H1, H9, KOLF, SCT}` vs `{272XX, 59XY}`) with 3 treated E2 lines (`H9`, `KOLF`, `SCT`), and Kapucu 2022 contains 1 pharmacology plate per species (24 human wells, 42 rat wells).
4. **FDA March 2026 Draft Guidance is nonbinding and subject to revision:** Regulatory clause mappings reflect the March 2026 CDER draft recommendations (`FDA-2025-D-6131`, lines 47–51) rather than binding final regulatory thresholds.
