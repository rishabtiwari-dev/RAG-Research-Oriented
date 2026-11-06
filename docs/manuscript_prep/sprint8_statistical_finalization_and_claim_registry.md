# Sprint 8 Statistical Finalization & Manuscript Claim Registry

**Project Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*  
**Repository:** `C:\Users\Rishab Tiwari\Desktop\rag-research`  
**Primary Confirmatory Run ID:** `confirmatory_20k_5n_20261029_095900`  
**Authoritative Statistical Package:** [final_manuscript_stats_v1.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/final_manuscript_stats_v1.json)  
**Source Statistical Ledger (Preserved Unchanged):** [confirmatory_1700_final_stats.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json)  
**Document ID:** `SPRINT-8-STATS-CLAIM-REGISTRY-20261030`  
**Date:** October 30, 2026  
**Sprint 8 Completion Status:** **PASS** (Independently recomputed and verified from raw reconciled records)

---

## 1. Statistical Methodology & Recomputation Verification

All statistical quantities in [final_manuscript_stats_v1.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/final_manuscript_stats_v1.json) were recomputed directly from the `1,700` reconciled valid paired records in [evaluation_records.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl) joined with [transition_records_1700.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_records_1700.jsonl) and [manifest_1700.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/manifest_1700.json). Every shared metric across all `25` strata in Tables 1–5 matches [confirmatory_1700_final_stats.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json) to `< 1e-12`.

### 1.1 Paired Difference Convention
For every query $i \in \{1, \dots, n\}$ and metric $M \in \{\text{EM}, \text{F1}\}$, the paired difference is strictly defined as:
$$\Delta_{i}^{(M)} = M_{i, \text{CE}} - M_{i, \text{No-CE}}$$
Positive values ($\Delta > 0$) indicate that Cross-Encoder reranking (`CE`) outperformed un-reranked first-stage BM25 selection (`No-CE`). Both raw proportion scales (`[0.0, 1.0]`) and percentage-point scales (`[-100.0, +100.0] pp`) are explicitly stored in `final_manuscript_stats_v1.json`.

### 1.2 Exact Two-Sided McNemar Test for Exact Match (`EM`)
- **Discordant Pair Definitions:**
  - $b = n_{01} = \sum_{i=1}^{n} \mathbb{I}(\text{EM}_{i,\text{No-CE}} = 0 \land \text{EM}_{i,\text{CE}} = 1)$ (**CE wins**)
  - $c = n_{10} = \sum_{i=1}^{n} \mathbb{I}(\text{EM}_{i,\text{No-CE}} = 1 \land \text{EM}_{i,\text{CE}} = 0)$ (**No-CE wins**)
  - Concordant ties: $n_{00}$ (both incorrect) and $n_{11}$ (both correct), with $n_{00} + b + c + n_{11} = n$ and $\Delta\text{EM} = (b - c) / n$.
- **Exact Test:** Two-sided exact binomial test `scipy.stats.binomtest(min(b, c), b + c, p=0.5, alternative="two-sided")` ([`compute_mcnemar_test`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/statistics.py#L46-L99)). When $b + c = 0$, the exact $p$-value is defined as `1.0`. Edwards' continuity-corrected $\chi^2_{\text{Edwards}} = (|b - c| - 1)^2 / (b + c)$ is reported alongside the exact binomial $p$-value.

### 1.3 Paired Two-Sided Pratt Wilcoxon Signed-Rank Test for Token $F_1$
- Computed via `scipy.stats.wilcoxon(ce_f1, no_ce_f1, zero_method="pratt", alternative="two-sided")` ([`compute_wilcoxon_signed_rank`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/statistics.py#L102-L163)), which incorporates zero-difference ties into the rank standardization rather than discarding tied observations.
- When all paired differences satisfy $|\Delta_i^{\text{F1}}| \le 10^{-6}$ or $n < 3$, `statistic = 0.0` and `p_value = 1.0`.

### 1.4 Paired Effect Size (`Cohen's d_z`)
- Computed strictly from the paired differences using sample standard deviation (`ddof = 1`):
  $$d_z = \frac{\bar{\Delta}}{s_{\Delta}}, \quad \text{where } \bar{\Delta} = \frac{1}{n}\sum_{i=1}^{n}\Delta_i, \quad s_{\Delta} = \sqrt{\frac{1}{n - 1}\sum_{i=1}^{n}(\Delta_i - \bar{\Delta})^2}$$
- **Zero-Variance / Small-Sample Safeguard:** Paired $d_z$ is never computed from independent-group standard deviations. Whenever $s_{\Delta} = 0.0$ (specifically `EXACT_ORDER_TIE` [$n = 4$] in Table 5, where all 4 pairs have identical contexts and $\Delta_i = 0.0$ for both EM and F1), `cohens_dz` is explicitly recorded as `null` (`None`) with `cohens_dz_status = "undefined_zero_variance"` rather than dividing by zero.

### 1.5 Non-Parametric Paired Percentile Bootstrap Confidence Intervals
- Computed via [`compute_paired_bootstrap_ci`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/statistics.py#L166-L238) and [`scripts/analyze_confirmatory_1700.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/analyze_confirmatory_1700.py#L65-L95):
  - Resample count: `n_resamples = 2,000`
  - Random generator & seed: `rng = np.random.default_rng(42)`
  - Paired index matrix: `indices = rng.integers(0, n, size=(2000, n))` applied to the paired query differences `deltas = ce - no_ce` (preserving exact query-level pairing across both branches).
  - Interval bounds: 95% percentile bootstrap interval (`alpha = 0.05`, `[2.5th, 97.5th]` percentiles via `np.percentile(boot_deltas, [2.5, 97.5])`).
  - Degenerate safeguard: If $n \le 1$ or all $\Delta_i$ are identical (e.g., `EXACT_ORDER_TIE` $n=4$), the interval is `[mean_diff, mean_diff]` with `bootstrap_degenerate = True`.

---

## 2. Holm-Bonferroni Multiplicity Correction Families (Task 8.4)

### 2.1 Step-Down Procedure and Family Architecture
For a predefined family of $m$ hypothesis tests with raw $p$-values sorted in ascending order $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$ (preserving table order on ties), the Holm-Bonferroni step-down adjusted $p$-value at rank $k \in \{1, \dots, m\}$ is:
$$p_{(k)}^{\text{HB}} = \max_{1 \le j \le k} \min\!\left(1.0,\ (m - j + 1) \cdot p_{(j)}\right)$$
with familywise error rate threshold $\alpha_{\text{FWER}} = 0.05$.

To satisfy all multiplicity safeguards without ambiguity:
1. **Primary vs. Secondary Separation:** The primary confirmatory overall tests ($N = 1,700$ EM and F1) form the **Primary Confirmatory Family ($m = 2$)** and are never mixed into secondary subgroup families.
2. **Both Metric-Specific ($m$) and Joint EM+F1 ($2m$) Families Reported:** In [final_manuscript_stats_v1.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/final_manuscript_stats_v1.json), every secondary table reports **both** the metric-specific within-table Holm-Bonferroni family ($m$ strata per metric) **and** the pooled joint EM+F1 within-table family ($2m$ tests combining EM and F1 across all strata in the table), preventing any selective family splitting.
3. **Handling of Zero-Discordant / Zero-Variance Strata:** In Table 5, `EXACT_ORDER_TIE` ($n = 4$) has $b = 0, c = 0$ on EM and all zero differences on F1, yielding a well-defined exact raw $p = 1.0000$. It remains included in the family at the final rank ($k = m$, multiplier $1$), so family size $m$ is never artificially reduced.

### 2.2 Complete Multiplicity Summary Across Primary & Predefined Secondary Families

#### Family 0 — Primary Confirmatory Family (`Overall N = 1,700`, $m = 2$)

| Stratum | Metric | $n$ | No-CE | CE | $\Delta$ (95% Bootstrap CI) | $b / c$ or $W$ | Paired $d_z$ | Raw $p$ | Holm $p_{\text{HB}}$ ($m=2$) | $\alpha=0.05$ |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| **Overall** | **EM** | 1,700 | 32.00% | 40.12% | **+8.12 pp** (`[+6.41, +9.82]`) | `187 / 49` ($\chi^2=79.53$) | `+0.2232` | `3.520e-20` | **`3.520e-20`** (rank 2, $\times 1$) | **PASS (Sig.)** |
| **Overall** | **F1** | 1,700 | 40.94% | 51.46% | **+10.52 pp** (`[+8.75, +12.16]`) | $W = 110,882.0$ (`283/75/1342`) | `+0.2925` | `4.267e-29` | **`8.535e-29`** (rank 1, $\times 2$) | **PASS (Sig.)** |

#### Family 1 — Table 2: Pre-Reranking Evidence Coverage Strata ($m = 7$ per metric; $2m = 14$ joint; plus Binary Pool Partition $m = 2$ / $2m = 4$)

| Stratum (`table2_evidence_coverage`) | $n$ | $\Delta\text{EM}$ (95% CI) | $b/c$ | $d_z$ (EM) | Raw $p_{\text{EM}}$ | $p_{\text{HB,EM}}$ ($m=7$) | $p_{\text{HB,Jt}}$ ($m=14$) | $\Delta F_1$ (95% CI) | $d_z$ (F1) | Raw $p_{\text{F1}}$ | $p_{\text{HB,F1}}$ ($m=7$) | $p_{\text{HB,Jt}}$ ($m=14$) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **Complete Evidence Pool** | 1,111 | **+12.06 pp** (`[+9.45, +14.58]`) | `178/44` | `+0.2801` | `2.65e-20` | **`1.86e-19`** | **`3.18e-19`** | **+15.45 pp** (`[+12.99, +17.87]`) | `+0.3664` | `7.86e-29` | **`5.51e-28`** | **`1.10e-27`** |
| **Incomplete Evidence Pool**\* | 589 | **+0.68 pp** (`[-0.51, +1.87]`) | `9/5` | `+0.0441` | `0.4240` | `1.0000` | `1.0000` | **+1.23 pp** (`[-0.07, +2.52]`) | `+0.0776` | `0.0340` | `0.1361` | `0.2722` |
| **Coverage 2/2** | 733 | **+13.64 pp** (`[+10.37, +16.92]`) | `131/31` | `+0.3030` | `7.86e-16` | **`4.72e-15`** | **`8.65e-15`** | **+18.09 pp** (`[+15.06, +21.29]`) | `+0.4204` | `1.91e-24` | **`1.15e-23`** | **`2.49e-23`** |
| **Coverage 1/2** | 401 | **+1.00 pp** (`[-0.50, +2.49]`) | `7/3` | `+0.0632` | `0.3438` | `1.0000` | `1.0000` | **+1.36 pp** (`[-0.11, +2.95]`) | `+0.0860` | `0.1006` | `0.2011` | `0.6033` |
| **Coverage 3/3** | 271 | **+9.96 pp** (`[+4.80, +15.13]`) | `38/11` | `+0.2406` | `1.42e-04` | **`7.10e-04`** | **`0.0013`** | **+11.36 pp** (`[+6.55, +16.69]`) | `+0.2711` | `5.39e-05` | **`2.70e-04`** | **`5.39e-04`** |
| **Coverage 2/3** | 80 | **+0.00 pp** (`[-3.75, +3.75]`) | `1/1` | `+0.0000` | `1.0000` | `1.0000` | `1.0000` | **+1.12 pp** (`[-2.62, +4.88]`) | `+0.0645` | `0.3236` | `0.3236` | `1.0000` |
| **Coverage 4/4** | 88 | **+4.55 pp** (`[-1.14, +11.36]`) | `6/2` | `+0.1516` | `0.2891` | `1.0000` | `1.0000` | **+6.08 pp** (`[-0.58, +12.96]`) | `+0.1819` | `0.0458` | `0.1374` | `0.3207` |

*\*Note on `Incomplete Evidence Pool` ($n = 589$) Holm-Adjusted F1 $p$-value:* When evaluated within the **Table 3 5-category transition partition ($m = 5$)** or the **Binary Pool Completeness joint EM+F1 family ($2m = 4$)** or the **2-metric within-stratum family ($m = 2$)**, `Incomplete Evidence Pool` F1 ($p_{\text{raw}} = 0.034021$) has multiplier $2$, yielding **$p_{\text{HB}} = 0.068042 \approx 0.0680$**. When evaluated within the 7-row Table 2 F1 family ($m = 7$), it has multiplier $4$, yielding **$p_{\text{HB}} = 0.136084 \approx 0.1361$**. Under every family definition, it is **not statistically significant** at $\alpha_{\text{FWER}} = 0.05$.

#### Family 2 — Table 3: Retrieval-to-Reranking Transition Categories ($m = 5$ per metric; $2m = 10$ joint)

| Stratum (`table3_transition_categories`) | $n$ | $\Delta\text{EM}$ (95% CI) | $b/c$ | $d_z$ (EM) | Raw $p_{\text{EM}}$ | $p_{\text{HB,EM}}$ ($m=5$) | $p_{\text{HB,Jt}}$ ($m=10$) | $\Delta F_1$ (95% CI) | $d_z$ (F1) | Raw $p_{\text{F1}}$ | $p_{\text{HB,F1}}$ ($m=5$) | $p_{\text{HB,Jt}}$ ($m=10$) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **PROMOTED** | 380 | **+41.58 pp** (`[+36.32, +46.58]`) | `161/3` | `+0.8164` | `6.29e-44` | **`3.14e-43`** | **`5.66e-43`** | **+50.14 pp** (`[+45.08, +54.76]`) | `+1.0614` | `7.97e-47` | **`3.99e-46`** | **`7.97e-46`** |
| **ALREADY_SATURATED** | 566 | **-2.65 pp** (`[-4.77, -0.53]`) | `10/25` | `-0.1071` | `0.01667` | `0.05002` | `0.08337` | **-1.62 pp** (`[-2.97, -0.22]`) | `-0.0959` | `0.1013` | `0.1013` | `0.3040` |
| **UNRECOVERED** | 131 | **+3.82 pp** (`[-0.76, +8.40]`) | `7/2` | `+0.1466` | `0.1797` | `0.3594` | `0.3594` | **+6.89 pp** (`[+2.34, +11.63]`) | `+0.2499` | `0.01028` | **`0.03084`** | `0.06168` |
| **DEMOTED** | 34 | **-41.18 pp** (`[-58.82, -26.47]`) | `0/14` | `-0.8243` | `1.22e-04` | **`4.88e-04`** | **`8.55e-04`** | **-55.13 pp** (`[-70.22, -40.74]`) | `-1.2308` | `5.10e-06` | **`2.04e-05`** | **`4.08e-05`** |
| **INCOMPLETE_POOL** | 589 | **+0.68 pp** (`[-0.51, +1.87]`) | `9/5` | `+0.0441` | `0.4240` | `0.4240` | `0.4240` | **+1.23 pp** (`[-0.07, +2.52]`) | `+0.0776` | `0.03402` | `0.06804` | `0.1361` |

#### Family 3 — Table 4: Question Type & Hop Count Strata ($m = 9$ published rows per metric; $2m = 18$ joint; plus 6-Cell Cross-Classification $m = 6$ / $2m = 12$)

| Stratum (`table4_question_and_hop`) | $n$ | $\Delta\text{EM}$ (95% CI) | $b/c$ | $d_z$ (EM) | Raw $p_{\text{EM}}$ | $p_{\text{HB,EM}}$ ($m=9$) | $p_{\text{HB,Jt}}$ ($m=18$) | $\Delta F_1$ (95% CI) | $d_z$ (F1) | Raw $p_{\text{F1}}$ | $p_{\text{HB,F1}}$ ($m=9$) | $p_{\text{HB,Jt}}$ ($m=18$) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **Bridge Questions** | 1,358 | **+5.52 pp** (`[+3.83, +7.29]`) | `120/45` | `+0.1604` | `4.57e-09` | **`2.74e-08`** | **`4.57e-08`** | **+8.01 pp** (`[+6.27, +9.75]`) | `+0.2372` | `3.85e-16` | **`2.70e-15`** | **`6.16e-15`** |
| **Comparison Questions** | 342 | **+18.42 pp** (`[+14.04, +22.81]`) | `67/4` | `+0.4414` | `8.74e-16` | **`7.86e-15`** | **`1.31e-14`** | **+20.49 pp** (`[+16.02, +24.92]`) | `+0.4853` | `2.10e-16` | **`1.68e-15`** | **`3.57e-15`** |
| **2-Hop Queries** | 1,145 | **+9.00 pp** (`[+6.81, +11.18]`) | `138/35` | `+0.2378` | `1.15e-15` | **`9.19e-15`** | **`1.61e-14`** | **+11.97 pp** (`[+9.83, +14.06]`) | `+0.3261` | `7.27e-24` | **`6.54e-23`** | **`1.31e-22`** |
| **3-Hop Queries** | 408 | **+6.62 pp** (`[+3.19, +10.05]`) | `39/12` | `+0.1903` | `1.98e-04` | **`7.92e-04`** | **`0.0014`** | **+7.99 pp** (`[+4.57, +11.60]`) | `+0.2253` | `1.76e-05` | **`7.06e-05`** | **`1.41e-04`** |
| **4+-Hop Queries** | 147 | **+5.44 pp** (`[+0.68, +10.20]`) | `10/2` | `+0.1934` | `0.03857` | `0.07715` | `0.07715` | **+6.29 pp** (`[+1.57, +10.99]`) | `+0.2042` | `0.01003` | **`0.02006`** | **`0.04012`** |
| **2-Hop Bridge** | 882 | **+5.67 pp** (`[+3.29, +8.05]`) | `82/32` | `+0.1596` | `3.14e-06` | **`1.57e-05`** | **`2.82e-05`** | **+8.83 pp** (`[+6.66, +11.02]`) | `+0.2608` | `1.42e-12` | **`7.10e-12`** | **`1.56e-11`** |
| **2-Hop Comparison** | 263 | **+20.15 pp** (`[+15.20, +25.86]`) | `56/3` | `+0.4693` | `1.19e-13` | **`8.32e-13`** | **`1.43e-12`** | **+22.50 pp** (`[+17.34, +28.01]`) | `+0.5180` | `3.50e-14` | **`2.10e-13`** | **`4.55e-13`** |
| **3-Hop Bridge** | 352 | **+5.68 pp** (`[+2.27, +9.38]`) | `31/11` | `+0.1665` | `0.00289` | **`0.00866`** | **`0.01444`** | **+7.16 pp** (`[+3.60, +10.74]`) | `+0.2050` | `3.13e-04` | **`9.38e-04`** | **`0.00188`** |
| **3-Hop Comparison** | 56 | **+12.50 pp** (`[+1.79, +23.21]`) | `8/1` | `+0.3252` | `0.03906` | `0.07715` | `0.07715` | **+13.21 pp** (`[+3.21, +23.21]`) | `+0.3426` | `0.01165` | **`0.02006`** | **`0.04012`** |

*(The two remaining cells of the 6-cell sampling grid are also included in `final_manuscript_stats_v1.json` under `table4_question_x_hop_6_cells`: `4+-Hop Bridge` [$n = 124$, $\Delta\text{EM} = +4.03\text{ pp}$, $p = 0.1797$, $p_{\text{HB}} = 0.3594$; $\Delta F_1 = +4.64\text{ pp}$, $p = 0.0582$, $p_{\text{HB}} = 0.0914$] and `4+-Hop Comparison` [$n = 23$, $\Delta\text{EM} = +13.04\text{ pp}$, $p = 0.2500$, $p_{\text{HB}} = 0.3594$; $\Delta F_1 = +15.22\text{ pp}$, $p = 0.0457$, $p_{\text{HB}} = 0.0914$].)*

#### Family 4 — Table 5: Context-Change Categories ($m = 3$ per metric; $2m = 6$ joint)

| Stratum (`table5_context_change`) | $n$ | $\Delta\text{EM}$ (95% CI) | $b/c$ | $d_z$ (EM) | Raw $p_{\text{EM}}$ | $p_{\text{HB,EM}}$ ($m=3$) | $p_{\text{HB,Jt}}$ ($m=6$) | $\Delta F_1$ (95% CI) | $d_z$ (F1) | Raw $p_{\text{F1}}$ | $p_{\text{HB,F1}}$ ($m=3$) | $p_{\text{HB,Jt}}$ ($m=6$) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **EXACT_ORDER_TIE** | 4 | **+0.00 pp** (`[+0.00, +0.00]`) | `0/0` | `null` (`sd=0`) | `1.0000` | `1.0000` | `1.0000` | **+0.00 pp** (`[+0.00, +0.00]`) | `null` (`sd=0`) | `1.0000` | `1.0000` | `1.0000` |
| **REORDERED_ONLY** | 93 | **+0.00 pp** (`[-4.30, +4.30]`) | `2/2` | `+0.0000` | `1.0000` | `1.0000` | `1.0000` | **-0.31 pp** (`[-2.57, +1.59]`) | `-0.0301` | `0.5629` | `1.0000` | `1.0000` |
| **DIFFERENT_TOP_N_SET** | 1,603 | **+8.61 pp** (`[+6.74, +10.42]`) | `185/47` | `+0.2322` | `1.51e-20` | **`4.52e-20`** | **`7.54e-20`** | **+11.18 pp** (`[+9.28, +12.94]`) | `+0.3032` | `2.50e-29` | **`7.49e-29`** | **`1.50e-28`** |

---

## 3. Provenance of Existing Hypotheses and Unified `H1–H5` Claim Registry (Task 8.5)

### 3.1 Audit of Existing Hypothesis Definitions in Repository Documentation
Before constructing the `H1–H5` claim registry, all repository documents in `docs/` were searched for prior hypothesis definitions:
1. **[`docs/statistical_analysis_plan.md`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/statistical_analysis_plan.md#L71-L150) (Frozen Pre-Execution SAP):**
   - Defines **Primary Hypothesis 1 ($H_0^{(1)}$ vs. $H_1^{(1)}$)**: Overall paired Exact Match (`EM`) difference tested via exact two-sided McNemar test on discordant pairs.
   - Defines **Primary Hypothesis 2 ($H_0^{(2)}$ vs. $H_1^{(2)}$)**: Overall paired Token $F_1$ difference tested via two-sided paired Wilcoxon signed-rank test with Pratt zero-handling.
2. **[`docs/sprint6_0_confirmatory_1700_final_report.md`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/sprint6_0_confirmatory_1700_final_report.md#L33-L45) (Section 2, Theoretical Framework):**
   - Defines four named mechanism propositions: **$H_1$ (Coverage-Conditioned Value)**, **$H_0$ (Incomplete Ceiling Invariance)**, **$H_2$ (Saturation Diminishing Returns)**, and **$H_3$ (Demotion Penalty)**, alongside the Table 5 context-reordering analysis (`REORDERED_ONLY` vs. `DIFFERENT_TOP_N_SET`).

Because no single historical file used a unified `H1–H5` numbering sequence, the registry below **preserves the exact pre-registered SAP primary hypotheses and Sprint 6.0 mechanism definitions** while explicitly labeling the unified `H1–H5` sequence as a **provisional manuscript claim-registry indexing** that maps each historical hypothesis to its verified statistical evidence and interpretation safeguards.

---

### 3.2 Structured Hypothesis-to-Claim Registry (`H1–H5`)

#### **H1 — Overall Confirmatory Paired Reranking Effect**
*(Preserves Pre-Registered SAP Primary Hypotheses $H^{(1)}$ [EM] and $H^{(2)}$ [Token F1])*

- **Hypothesis Statement:**
  - $H_{0,1}$: Cross-encoder reranking (`CE`, top-$N=5$ from BM25 $K=20$) yields zero net difference in downstream multi-hop Exact Match ($p_{01} = p_{10}$) and Token $F_1$ ($\text{Median}(\Delta F_1) = 0$) relative to un-reranked first-stage BM25 selection (`No-CE`, top-$N=5$).
  - $H_{1,1}$: Cross-encoder reranking produces a non-zero paired difference in downstream multi-hop Exact Match and Token $F_1$.
- **Status:** **Primary Confirmatory Hypothesis** (Pre-registered in `statistical_analysis_plan.md` §§4–5; experimental intervention randomized/paired at query level).
- **Relevant Comparison & Sample Size:** Full confirmatory manifest sample, $N = 1,700$ valid paired queries (`3,400` branch generations; `0` missing pairs).
- **Metrics & Statistical Tests:**
  - **Exact Match (`EM`):** `No-CE = 32.00%` ($\text{SD} = 46.66\%$) vs. `CE = 40.12%` ($\text{SD} = 49.03\%$); $\Delta\text{EM} = +8.12\text{ pp}$ (`+0.0812`); discordant pairs $b = 187$ CE wins vs. $c = 49$ No-CE wins ($236$ discordant pairs; $1,464$ ties: $n_{00} = 969, n_{11} = 495$); Edwards' continuity-corrected $\chi^2 = 79.53$.
  - **Token $F_1$:** `No-CE = 40.94%` ($\text{SD} = 45.98\%$) vs. `CE = 51.46%` ($\text{SD} = 45.93\%$); $\Delta F_1 = +10.52\text{ pp}$ (`+0.1052`); $283$ CE wins, $75$ No-CE losses, $1,342$ ties; Pratt Wilcoxon $W = 110,882.0$.
- **Raw and Holm-Adjusted $p$-Values:**
  - **EM:** Raw $p = 3.520 \times 10^{-20}$; Primary family ($m=2$) Holm-adjusted $p_{\text{HB}} = 3.520 \times 10^{-20}$.
  - **F1:** Raw $p = 4.267 \times 10^{-29}$; Primary family ($m=2$) Holm-adjusted $p_{\text{HB}} = 8.535 \times 10^{-29}$.
- **Effect Size & 95% Bootstrap Confidence Interval (`B = 2,000, seed = 42`):**
  - **EM:** Paired Cohen's $d_z = +0.2232$ ($\text{SD}_{\Delta} = 36.37\text{ pp}$); 95% CI `[+6.41 pp, +9.82 pp]`.
  - **F1:** Paired Cohen's $d_z = +0.2925$ ($\text{SD}_{\Delta} = 35.98\text{ pp}$); 95% CI `[+8.75 pp, +12.16 pp]`.
- **Supported Conclusion:** **CONFIRMED (`PASS`).** Cross-encoder reranking produces a statistically significant and practically meaningful positive improvement across the 1,700-query benchmark, generating $3.82\times$ as many EM wins as losses ($187$ vs. $49$) and raising absolute Exact Match by $+8.12\text{ pp}$ (a $+25.37\%$ relative increase over the $32.00\%$ baseline).
- **Approved Manuscript Wording:**
  > *"Across the confirmatory benchmark ($N = 1,700$ paired HotpotQA `dev_distractor` queries), cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, $K = 20 \to N = 5$) increased downstream Exact Match from $32.00\%$ to $40.12\%$ ($\Delta\text{EM} = +8.12\text{ pp}$, 95% paired bootstrap CI $[+6.41, +9.82]\text{ pp}$, $b = 187$ CE wins vs. $c = 49$ No-CE wins, exact two-sided McNemar $p = 3.52 \times 10^{-20}$, $d_z = +0.223$) and Token $F_1$ from $40.94\%$ to $51.46\%$ ($\Delta F_1 = +10.52\text{ pp}$, 95% CI $[+8.75, +12.16]\text{ pp}$, Pratt Wilcoxon $p = 4.27 \times 10^{-29}$, $d_z = +0.292$)."*
- **Limitations & Prohibited Claims:**
  - Do not rely solely on $p$-values without reporting the absolute effect magnitudes ($+8.12\text{ pp}$ EM, $+10.52\text{ pp}$ F1), 95% uncertainty intervals, and discordant win/loss counts ($187/49$).
  - Do not claim that this aggregate gain applies uniformly across all queries; as shown in H2–H4, the aggregate effect is highly heterogeneous across pre-reranking coverage and post-reranking transition strata.

---

#### **H2 — Pre-Reranking Candidate Pool Completeness Conditioning**
*(Preserves Sprint 6.0 Report §2 $H_1$ [Complete Pool Condition] and $H_0$ [Incomplete Pool Ceiling]; Provisional Unified Registry ID: `H2`)*

- **Hypothesis Statement:**
  - Pre-reranking candidate pool completeness ($K = 20$) conditions the downstream value of cross-encoder reranking: substantial positive gains occur when all required gold supporting evidence units are present in the initial BM25 top-20 pool (`Complete Evidence Pool`), whereas when the initial candidate pool is missing one or more required evidence units (`Incomplete Evidence Pool`), cross-encoder reranking cannot retrieve unindexed evidence and yields no statistically significant improvement after multiplicity correction.
- **Status:** **Secondary Pre-Reranking Conditioning Analysis** (Conditions strictly on first-stage BM25 pool coverage prior to cross-encoder execution, unlike post-reranking transition categories).
- **Relevant Comparison & Sample Size:**
  - `Complete Evidence Pool` ($n = 1,111$, `65.35%` of benchmark: all required gold evidence units present in BM25 top-20).
  - `Incomplete Evidence Pool` ($n = 589$, `34.65%` of benchmark: at least one required gold evidence unit absent from BM25 top-20).
- **Metrics & Statistical Tests:**
  - **Complete Evidence Pool ($n = 1,111$):**
    - **EM:** `43.83% -> 55.90%`, $\Delta\text{EM} = +12.06\text{ pp}$, $b = 178$ CE wins vs. $c = 44$ No-CE wins ($1,111 - 222 = 889$ ties: $n_{00}=446, n_{11}=443$), Edwards' $\chi^2 = 79.68$.
    - **F1:** `55.52% -> 70.97%`, $\Delta F_1 = +15.45\text{ pp}$, Pratt Wilcoxon $W = 58,819.0$ ($253$ wins / $55$ losses / $803$ ties).
  - **Incomplete Evidence Pool ($n = 589$):**
    - **EM:** `9.68% -> 10.36%`, $\Delta\text{EM} = +0.68\text{ pp}$, $b = 9$ CE wins vs. $c = 5$ No-CE wins ($575$ ties: $n_{00}=523, n_{11}=52$), Edwards' $\chi^2 = 0.6429$.
    - **F1:** `13.43% -> 14.66%`, $\Delta F_1 = +1.23\text{ pp}$, Pratt Wilcoxon $W = 5,737.0$ ($30$ wins / $20$ losses / $539$ ties).
- **Raw and Holm-Adjusted $p$-Values:**
  - **Complete Evidence Pool ($n = 1,111$):**
    - **EM:** Raw $p = 2.652 \times 10^{-20}$; Holm-adjusted $p_{\text{HB}} = 5.304 \times 10^{-20}$ (binary pool family $m=2$), `1.857e-19` (Table 2 $m=7$), `3.183e-19` (Table 2 joint $m=14$).
    - **F1:** Raw $p = 7.865 \times 10^{-29}$; Holm-adjusted $p_{\text{HB}} = 1.573 \times 10^{-28}$ (binary pool family $m=2$), `5.505e-28` (Table 2 $m=7$), `1.101e-27` (Table 2 joint $m=14$).
  - **Incomplete Evidence Pool ($n = 589$):**
    - **EM:** Raw $p = 0.4240$; Holm-adjusted $p_{\text{HB}} = 0.4240$ (binary pool family $m=2$ and Table 3 $m=5$), `1.0000` (Table 2 $m=7$ and joint $m=14$).
    - **F1:** Raw $p = 0.0340$ (`0.034021`); Holm-adjusted $p_{\text{HB}} = 0.0680$ (`0.068042` in Table 3 5-category F1 family $m=5$, binary pool joint EM+F1 family $m=4$, and within-stratum 2-metric family $m=2$) and $p_{\text{HB}} = 0.1361$ (`0.136084` in Table 2 7-stratum F1 family $m=7$; `0.2722` in Table 2 joint family $m=14$).
- **Effect Size & 95% Bootstrap Confidence Interval (`B = 2,000, seed = 42`):**
  - **Complete Evidence Pool:** EM $d_z = +0.2801$, 95% CI `[+9.45 pp, +14.58 pp]`; F1 $d_z = +0.3664$, 95% CI `[+12.99 pp, +17.87 pp]`.
  - **Incomplete Evidence Pool:** EM $d_z = +0.0441$, 95% CI `[-0.51 pp, +1.87 pp]`; F1 $d_z = +0.0776$, 95% CI `[-0.07 pp, +2.52 pp]`.
- **Supported Conclusion:** **CONFIRMED (`PASS`).** Pre-reranking pool completeness strongly conditions downstream reranking utility: `Complete Evidence Pool` queries achieve highly significant gains ($+12.06\text{ pp}$ EM, $+15.45\text{ pp}$ F1, $p_{\text{HB}} < 10^{-18}$), accounting for `134` of the `138` net EM wins (`97.1%`) across the entire benchmark. In contrast, for `Incomplete Evidence Pool` queries ($n = 589$), the data do not establish a statistically significant improvement on either EM ($p = 0.4240$) or F1 ($p_{\text{raw}} = 0.0340, p_{\text{HB}} = 0.0680$ in Table 3 / `0.1361` in Table 2; 95% CI `[-0.07, +2.52] pp` spanning zero) after multiplicity correction.
- **Approved Manuscript Wording:**
  > *"Conditioning on pre-reranking candidate pool completeness ($K = 20$)—a baseline retrieval property determined prior to cross-encoder scoring—reveals a sharp structural boundary. When the initial BM25 pool contains all required supporting evidence (`Complete Evidence Pool`, $n = 1,111$), cross-encoder reranking improves Exact Match by $+12.06\text{ pp}$ (95% CI $[+9.45, +14.58]\text{ pp}$, $b/c = 178/44$, $p = 2.65 \times 10^{-20}$, $p_{\text{HB}} = 1.86 \times 10^{-19}$, $d_z = +0.280$) and Token $F_1$ by $+15.45\text{ pp}$ (95% CI $[+12.99, +17.87]\text{ pp}$, $p = 7.86 \times 10^{-29}$, $p_{\text{HB}} = 5.51 \times 10^{-28}$, $d_z = +0.366$). Conversely, when the initial candidate pool is incomplete (`Incomplete Evidence Pool`, $n = 589$), the observed differences are small ($\Delta\text{EM} = +0.68\text{ pp}$, 95% CI $[-0.51, +1.87]\text{ pp}$, $p = 0.4240$; $\Delta F_1 = +1.23\text{ pp}$, 95% CI $[-0.07, +2.52]\text{ pp}$, unadjusted $p = 0.0340$, Holm-adjusted $p_{\text{HB}} = 0.0680$ in the 5-category transition family and $0.1361$ in the 7-stratum coverage family), and the data do not establish a statistically significant improvement after Holm-Bonferroni correction."*
- **Limitations & Prohibited Claims:**
  - **Do not claim that the effect in `Incomplete Evidence Pool` is proven to be zero**, and **do not describe the 95% confidence intervals (`[-0.51, +1.87] pp` for EM; `[-0.07, +2.52] pp` for F1) as proof of equivalence**, because no equivalence margin or two one-sided tests (TOST) procedure was prespecified. Describe the confidence intervals strictly as uncertainty bounds around the point estimates.
  - Clearly distinguish pre-reranking pool completeness (`Complete` vs. `Incomplete Pool`, defined solely by first-stage BM25 top-20 recall) from post-reranking transition categories (`PROMOTED`, `ALREADY_SATURATED`, `UNRECOVERED`, `DEMOTED`), which depend on post-reranking top-5 movement.

---

#### **H3 — Post-Reranking Evidence Promotion vs. Demotion Empirical Decomposition**
*(Preserves Sprint 6.0 Report §2 $H_1$ [Promotion Mechanism] and $H_3$ [Demotion Penalty]; Provisional Unified Registry ID: `H3`)*

- **Hypothesis Statement:**
  - Within `Complete Evidence Pool` queries ($n = 1,111$), observed downstream accuracy changes decompose asymmetrically across post-reranking evidence transitions across the $N = 5$ context boundary: queries where reranking promotes missing gold evidence from ranks 6–20 into top-5 (`PROMOTED`) exhibit large positive gains, queries where reranking demotes gold evidence out of top-5 (`DEMOTED`) suffer large negative losses, and queries where missing evidence remains stranded in ranks 6–20 (`UNRECOVERED`) show no significant Exact Match gain.
- **Status:** **Secondary Observational Post-Reranking Decomposition** (Categories are defined by observed post-reranking top-5 movement; this is an empirical decomposition of where paired differences concentrate, not an independently randomized treatment within each category).
- **Relevant Comparison & Sample Size:**
  - `PROMOTED`: $n = 380$ (`22.35%` of total benchmark; `34.20%` of complete-pool queries).
  - `DEMOTED`: $n = 34$ (`2.00%` of total benchmark; `3.06%` of complete-pool queries; note the $11.18:1$ promotion-to-demotion ratio).
  - `UNRECOVERED`: $n = 131$ (`7.71%` of total benchmark; `11.79%` of complete-pool queries).
- **Metrics, Statistical Tests, Effect Sizes & Confidence Intervals:**
  - **`PROMOTED` ($n = 380$):**
    - **EM:** `20.00% -> 61.58%`, $\Delta\text{EM} = +41.58\text{ pp}$, 95% CI `[+36.32 pp, +46.58 pp]`, $b/c = 161/3$ ($n_{00}=143, n_{11}=73$), $d_z = +0.8164$, raw $p = 6.289 \times 10^{-44}$, Table 3 Holm $p_{\text{HB}} = 3.144 \times 10^{-43}$ (`5.660e-43` joint).
    - **F1:** `26.83% -> 76.97%`, $\Delta F_1 = +50.14\text{ pp}$, 95% CI `[+45.08 pp, +54.76 pp]`, $W = 814.0$ ($209/7/164$), $d_z = +1.0614$, raw $p = 7.975 \times 10^{-47}$, Table 3 Holm $p_{\text{HB}} = 3.987 \times 10^{-46}$ (`7.975e-46` joint).
  - **`DEMOTED` ($n = 34$):**
    - **EM:** `64.71% -> 23.53%`, $\Delta\text{EM} = -41.18\text{ pp}$, 95% CI `[-58.82 pp, -26.47 pp]`, $b/c = 0/14$ ($n_{00}=12, n_{11}=8$), $d_z = -0.8243$, raw $p = 1.221 \times 10^{-4}$, Table 3 Holm $p_{\text{HB}} = 4.883 \times 10^{-4}$ (`8.545e-4` joint).
    - **F1:** `86.07% -> 30.94%`, $\Delta F_1 = -55.13\text{ pp}$, 95% CI `[-70.22 pp, -40.74 pp]`, $W = 0.0$ ($0/19/15$), $d_z = -1.2308$, raw $p = 5.101 \times 10^{-6}$, Table 3 Holm $p_{\text{HB}} = 2.040 \times 10^{-5}$ (`4.081e-5` joint).
  - **`UNRECOVERED` ($n = 131$):**
    - **EM:** `18.32% -> 22.14%`, $\Delta\text{EM} = +3.82\text{ pp}$, 95% CI `[-0.76 pp, +8.40 pp]`, $b/c = 7/2$ ($n_{00}=100, n_{11}=22$), $d_z = +0.1466$, raw $p = 0.1797$, Table 3 Holm $p_{\text{HB}} = 0.3594$ (`0.3594` joint).
    - **F1:** `23.70% -> 30.60%`, $\Delta F_1 = +6.89\text{ pp}$, 95% CI `[+2.34 pp, +11.63 pp]`, $W = 476.0$ ($21/4/106$), $d_z = +0.2499$, raw $p = 0.01028$, Table 3 metric-specific Holm $p_{\text{HB}} = 0.03084$, joint EM+F1 Holm $p_{\text{HB,Jt}} = 0.06168$.
- **Supported Conclusion:** **CONFIRMED AS EMPIRICAL DECOMPOSITION (`PASS`).** The net benchmark benefit of cross-encoder reranking is overwhelmingly driven by the `PROMOTED` stratum ($n = 380$, $+158$ net EM wins, $\Delta\text{EM} = +41.58\text{ pp}$), which outweighs the opposite-magnitude loss in the much smaller `DEMOTED` stratum ($n = 34$, $-14$ net EM losses, $\Delta\text{EM} = -41.18\text{ pp}$) because promotion occurs $11.18\times$ as frequently as demotion ($380$ vs. $34$).
- **Approved Manuscript Wording:**
  > *"Decomposing the complete-pool queries by observed post-reranking evidence movement across the top-$N = 5$ boundary shows where the paired differences concentrate. In `PROMOTED` queries ($n = 380$), where reranking moves missing gold evidence from ranks 6–20 into the top-5 context, Exact Match increases by $+41.58\text{ pp}$ ($20.00\% \to 61.58\%$, 95% CI $[+36.32, +46.58]\text{ pp}$, $b/c = 161/3$, $p_{\text{HB}} = 3.14 \times 10^{-43}$, $d_z = +0.816$) and Token $F_1$ increases by $+50.14\text{ pp}$ (95% CI $[+45.08, +54.76]\text{ pp}$, $p_{\text{HB}} = 3.99 \times 10^{-46}$, $d_z = +1.061$). Conversely, in `DEMOTED` queries ($n = 34$), where reranking displaces a gold document out of the top-5 window, Exact Match drops by $-41.18\text{ pp}$ ($64.71\% \to 23.53\%$, 95% CI $[-58.82, -26.47]\text{ pp}$, $b/c = 0/14$, $p_{\text{HB}} = 4.88 \times 10^{-4}$, $d_z = -0.824$) and Token $F_1$ drops by $-55.13\text{ pp}$ ($p_{\text{HB}} = 2.04 \times 10^{-5}$, $d_z = -1.231$). Because these categories are defined by post-reranking evidence movement, this contrast represents an empirical decomposition of observed outcomes rather than an independently randomized treatment within each subgroup."*
- **Limitations & Prohibited Claims:**
  - Must explicitly state that `PROMOTED`, `DEMOTED`, `UNRECOVERED`, and `ALREADY_SATURATED` depend on post-reranking evidence movement and are therefore observational post-treatment partitions rather than randomized subgroup interventions.
  - Do not claim that this subgroup decomposition alone proves a universal causal mechanism independent of query difficulty or scorer calibration.

---

#### **H4 — Post-Reranking Already-Saturated Context Non-Improvement**
*(Preserves Sprint 6.0 Report §2 $H_2$ [Saturation Diminishing Returns]; Provisional Unified Registry ID: `H4`)*

- **Hypothesis Statement:**
  - When all required gold evidence units are already present in the first-stage `No-CE` top-5 context (`ALREADY_SATURATED`, $n = 566$) and remain in the `CE` top-5 context, cross-encoder reranking yields no positive accuracy improvement.
- **Status:** **Secondary Observational Post-Reranking Subgroup Analysis.**
- **Relevant Comparison & Sample Size:** `ALREADY_SATURATED`, $n = 566$ (`33.29%` of benchmark; `50.95%` of complete-pool queries).
- **Metrics & Statistical Tests:**
  - **EM:** `No-CE = 64.49%` vs. `CE = 61.84%`, $\Delta\text{EM} = -2.65\text{ pp}$ (`-0.0265`), $b = 10$ CE wins vs. $c = 25$ No-CE wins ($531$ ties: $n_{00}=191, n_{11}=340$), Edwards' $\chi^2 = 5.600$.
  - **F1:** `No-CE = 80.32%` vs. `CE = 78.70%`, $\Delta F_1 = -1.62\text{ pp}$ (`-0.0162`), Pratt Wilcoxon $W = 12,232.5$ ($23$ wins / $25$ losses / $518$ ties).
- **Raw and Holm-Adjusted $p$-Values:**
  - **EM:** Raw $p = 0.0167$ (`0.016674`); Table 3 ($m = 5$) Holm-adjusted $p_{\text{HB}} = 0.05002$ (`0.050022`); Table 3 joint EM+F1 ($m = 10$) Holm-adjusted $p_{\text{HB,Jt}} = 0.08337$.
  - **F1:** Raw $p = 0.1013$ (`0.101342`); Table 3 ($m = 5$) Holm-adjusted $p_{\text{HB}} = 0.1013$; Table 3 joint ($m = 10$) $p_{\text{HB,Jt}} = 0.3040$.
- **Effect Size & 95% Bootstrap Confidence Interval (`B = 2,000, seed = 42`):**
  - **EM:** Paired Cohen's $d_z = -0.1071$ ($\text{SD}_{\Delta} = 24.75\text{ pp}$); 95% CI `[-4.77 pp, -0.53 pp]`.
  - **F1:** Paired Cohen's $d_z = -0.0959$ ($\text{SD}_{\Delta} = 16.92\text{ pp}$); 95% CI `[-2.97 pp, -0.22 pp]`.
- **Supported Conclusion:** **CONFIRMED (`PASS`).** When the initial top-5 context is already saturated with all required gold evidence, cross-encoder reranking provides **zero positive benefit**; empirically, it exhibits a small negative point shift ($\Delta\text{EM} = -2.65\text{ pp}$, $\Delta F_1 = -1.62\text{ pp}$) associated with distractor replacement and ordering changes within the top-5 window, though the EM shift is borderline non-significant after within-table Holm-Bonferroni correction ($p_{\text{HB}} = 0.05002 \ge 0.05$) and F1 is non-significant ($p = 0.1013$).
- **Approved Manuscript Wording:**
  > *"In `ALREADY_SATURATED` queries ($n = 566$), where the initial BM25 top-5 window already contains all required gold evidence and CE retains full coverage, reranking provides no positive accuracy gain. Instead, we observe a slight negative point difference of $\Delta\text{EM} = -2.65\text{ pp}$ ($64.49\% \to 61.84\%$, 95% CI $[-4.77, -0.53]\text{ pp}$, $b/c = 10/25$, raw $p = 0.0167$, Holm-adjusted $p_{\text{HB}} = 0.05002$, $d_z = -0.107$) and $\Delta F_1 = -1.62\text{ pp}$ ($80.32\% \to 78.70\%$, 95% CI $[-2.97, -0.22]\text{ pp}$, raw $p = 0.1013$, $p_{\text{HB}} = 0.1013$, $d_z = -0.096$), which does not cross the familywise $\alpha = 0.05$ significance threshold after Holm-Bonferroni adjustment."*
- **Limitations & Prohibited Claims:**
  - Do not claim that `ALREADY_SATURATED` demonstrates a statistically significant degradation after familywise multiplicity correction ($p_{\text{HB}} = 0.05002$ on EM; $p_{\text{HB}} = 0.1013$ on F1), nor dismiss the negative point estimate (`[-4.77, -0.53] pp` unadjusted 95% CI); report both the unadjusted CI and the Holm-adjusted $p$-value transparently.
  - Emphasize that `ALREADY_SATURATED` is a post-reranking observational stratum (requiring that CE did not demote the already-saturated gold evidence; the 34 queries where initially saturated evidence was displaced are classified in `DEMOTED`).

---

#### **H5 — Within-Window Context Reordering Sensitivity (`REORDERED_ONLY`)**
*(Consolidates Table 5 Context-Change Analysis; Provisional Unified Registry ID: `H5`)*

- **Hypothesis Statement:**
  - When cross-encoder reranking alters only the relative ordering of the exact same 5 documents selected by BM25 (`REORDERED_ONLY`, $n = 93$), downstream multi-hop QA accuracy is substantially invariant compared to cases where reranking replaces one or more documents in the top-5 set (`DIFFERENT_TOP_N_SET`, $n = 1,603$).
- **Status:** **Secondary Observational Post-Reranking Context-Change Analysis** (Provisional H5 registry label for Table 5).
- **Relevant Comparison & Sample Size:**
  - `REORDERED_ONLY`: $n = 93$ (`5.47%` of benchmark: identical 5-document set between `No-CE` and `CE`, permuted rank order).
  - `EXACT_ORDER_TIE`: $n = 4$ (`0.24%` of benchmark: identical 5-document set in identical rank order).
  - `DIFFERENT_TOP_N_SET`: $n = 1,603$ (`94.29%` of benchmark: at least one document swapped across the rank-5 boundary).
- **Metrics & Statistical Tests (`REORDERED_ONLY`, $n = 93$):**
  - **EM:** `No-CE = 36.56%` vs. `CE = 36.56%`, $\Delta\text{EM} = 0.00\text{ pp}$ (`0.0000`), $b = 2$ CE wins vs. $c = 2$ No-CE wins ($89$ ties: $n_{00}=57, n_{11}=32$), Edwards' $\chi^2 = 0.2500$.
  - **F1:** `No-CE = 52.26%` vs. `CE = 51.95%`, $\Delta F_1 = -0.31\text{ pp}$ (`-0.0031`), Pratt Wilcoxon $W = 361.5$ ($4$ wins / $5$ losses / $84$ ties).
- **Raw and Holm-Adjusted $p$-Values (`REORDERED_ONLY`, $n = 93$):**
  - **EM:** Raw $p = 1.0000$; Table 5 ($m = 3$) Holm-adjusted $p_{\text{HB}} = 1.0000$ (`1.0000` joint).
  - **F1:** Raw $p = 0.5629$ (`0.562930`); Table 5 ($m = 3$) Holm-adjusted $p_{\text{HB}} = 1.0000$ (`1.0000` joint).
  - *(By contrast, `DIFFERENT_TOP_N_SET` [$n = 1,603$] achieves $\Delta\text{EM} = +8.61\text{ pp}$, 95% CI `[+6.74, +10.42] pp`, $b/c = 185/47$, $d_z = +0.2322$, $p_{\text{HB}} = 4.52 \times 10^{-20}$, and $\Delta F_1 = +11.18\text{ pp}$, 95% CI `[+9.28, +12.94] pp`, $d_z = +0.3032$, $p_{\text{HB}} = 7.49 \times 10^{-29}$.)*
- **Effect Size & 95% Bootstrap Confidence Interval (`REORDERED_ONLY`, $n = 93$):**
  - **EM:** Paired Cohen's $d_z = 0.0000$ ($\text{SD}_{\Delta} = 20.85\text{ pp}$); 95% CI `[-4.30 pp, +4.30 pp]`.
  - **F1:** Paired Cohen's $d_z = -0.0301$ ($\text{SD}_{\Delta} = 10.22\text{ pp}$); 95% CI `[-2.57 pp, +1.59 pp]`.
- **Supported Conclusion:** **CONFIRMED WITHIN EXPERIMENTAL SCOPE (`PASS`).** Every net EM win across the entire 1,700-query benchmark (`+138` net wins: `185 - 47 = +138` in `DIFFERENT_TOP_N_SET` vs. `2 - 2 = 0` in `REORDERED_ONLY` and `0 - 0 = 0` in `EXACT_ORDER_TIE`) comes from changing the set of documents inside the top-5 window rather than permuting the order of an unchanged 5-document set. The `REORDERED_ONLY` result is consistent with limited order sensitivity when both branches select the same five-document set in this experimental configuration.
- **Approved Manuscript Wording:**
  > *"Partitioning queries by context-set dynamics (Table 5) indicates that the downstream gains of cross-encoder reranking arise from set composition changes across the top-$N = 5$ boundary (`DIFFERENT_TOP_N_SET`, $n = 1,603$: $\Delta\text{EM} = +8.61\text{ pp}$, 95% CI $[+6.74, +10.42]\text{ pp}$, $p_{\text{HB}} = 4.52 \times 10^{-20}$; $\Delta F_1 = +11.18\text{ pp}$, $p_{\text{HB}} = 7.49 \times 10^{-29}$). When both branches select the exact same five documents in a different permutation (`REORDERED_ONLY`, $n = 93$), we observe $\Delta\text{EM} = 0.00\text{ pp}$ ($36.56\% \to 36.56\%$, 95% CI $[-4.30, +4.30]\text{ pp}$, $b/c = 2/2$, $p = 1.0000$, $d_z = 0.000$) and $\Delta F_1 = -0.31\text{ pp}$ ($52.26\% \to 51.95\%$, 95% CI $[-2.57, +1.59]\text{ pp}$, $p = 0.5629$, $d_z = -0.030$). This finding is consistent with limited order sensitivity when both branches select the same five-document set in this particular experimental configuration ($N = 5$ short paragraphs with `gemini-3.8-flash`)."*
- **Limitations & Prohibited Claims:**
  - **Do not generalize the `REORDERED_ONLY` finding to every LLM generator, larger context window ($N \gg 5$), or general RAG architecture** (e.g., long-context "lost-in-the-middle" regimes). With $n = 93$, the 95% bootstrap uncertainty interval on $\Delta\text{EM}$ is `[-4.30 pp, +4.30 pp]`, and the context window consists of only $N = 5$ short Wikipedia paragraphs.

---

## 4. Summary Verification Checklist for Sprint 8

- **Final Statistical Package Generated (`final_manuscript_stats_v1.json`):** **PASS**
- **100% Agreement with `confirmatory_1700_final_stats.json` on Shared Fields (`25/25` Strata):** **PASS**
- **Paired Cohen's $d_z$ Recomputed with `ddof = 1` and Zero-Variance Safeguard (`EXACT_ORDER_TIE` = `null`):** **PASS**
- **Paired Percentile Bootstrap (`B = 2,000, seed = 42`) Verified Against Code:** **PASS**
- **Holm-Bonferroni Multiplicity Families Computed & Monotonicity Verified (Metric-Specific & Joint EM+F1):** **PASS**
- **Hypothesis-to-Claim Registry (`H1–H5`) & All Required Interpretation Safeguards Documented:** **PASS**
- **Overall Sprint 8 Status:** **PASS**

---

## 5. Cross-Reference to Authoritative Artifacts

- **Frozen Artifact Inventory:** [`data/experiments/confirmatory_1700/frozen_artifact_inventory.json`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/frozen_artifact_inventory.json) (11 read-only research artifacts with verified SHA-256 digests and structural counts).
- **Authoritative Statistical Package:** [`data/experiments/confirmatory_1700/final_manuscript_stats_v1.json`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/final_manuscript_stats_v1.json).
- **Sprint 7 Research Freeze & Discrepancy Closure Report:** [`docs/manuscript_prep/sprint7_research_freeze_and_discrepancy_closure.md`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/manuscript_prep/sprint7_research_freeze_and_discrepancy_closure.md).
- **Regression Test Suite:** [`tests/test_sprint7_8_freeze_and_stats.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_sprint7_8_freeze_and_stats.py).

---

## Section 6: Pre-Sprint 9 Gate Verification (Full Suite, Partitioned Multiplicity & Bootstrap Audit)

### 6.1 Full Repository Test-Suite Execution (`pytest -v` from Repository Root)

Prior to Sprint 9 figure generation, the complete repository test suite was executed offline from `C:\Users\Rishab Tiwari\Desktop\rag-research` with Hugging Face offline environment enforcement (`$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"`):

- **Exact Command Executed:** `$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; pytest -v`
- **Python & Test Runner Environment:**
  - OS / Platform: `win32` (`Windows-11-10.0.26200-SP0`)
  - Python Interpreter: `Python 3.13.5` (`C:\Users\Rishab Tiwari\AppData\Local\Programs\Python\Python313\python.exe`)
  - Pytest & Plugins: `pytest-8.4.2`, `pluggy-1.6.0`, `anyio-4.12.1`, `langsmith-0.9.3`, `asyncio-1.2.0`
  - NumPy / SciPy / Pandas: `numpy 2.3.3`, `scipy 1.16.2`, `pandas 2.3.3`
- **Baseline Full-Suite Run (Pre-Sprint 8.1 Test Additions):**
  - Collected: `210` items across 20 test modules
  - Passed: `209`
  - Failed: `0`
  - Skipped: `1` (`tests/test_reranker.py::test_real_model_smoke_test`, gated behind `RUN_REAL_MODEL_TESTS=1`)
  - Errors: `0`
  - Warnings: `1` (`PydanticDeprecatedSince212` in external `google/genai/types.py:9256`)
  - Total Execution Time: `63.90s` (`0:01:03`)
- **Post-Sprint 8.1 Full-Suite Run (With Expanded Partition-Aligned & Bootstrap Regression Tests in `tests/test_sprint7_8_freeze_and_stats.py`):**
  - Collected: `215` items (`15` tests in `tests/test_sprint7_8_freeze_and_stats.py`, up from `10`)
  - Passed: `214`
  - Failed: `0`
  - Skipped: `1` (`tests/test_reranker.py::test_real_model_smoke_test`)
  - Errors: `0`
  - Warnings: `1` (`PydanticDeprecatedSince212` in `google/genai/types.py:9256`)
  - Total Execution Time: `22.52s`
- **Git Working-Tree Verification:**
  - `git status --short` was captured before and after `pytest -v`. Zero frozen files were touched, and running `pytest -v` produced zero side-effect modifications to the repository working tree.

---

### 6.2 Multiplicity-Family Audit: Pre-Specification Classification & Partition-Aligned Holm-Bonferroni Families

#### 6.2.1 Methodological Classification of Hypothesis Families Across Project Documentation
An audit of [`docs/statistical_analysis_plan.md`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/statistical_analysis_plan.md) (`SAP-RAG-2026-v1.0`), [`docs/sprint5_16_truncation_mechanism_and_confirmatory_protocol.md`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/sprint5_16_truncation_mechanism_and_confirmatory_protocol.md), and [`docs/sprint6_0_confirmatory_1700_final_report.md`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/sprint6_0_confirmatory_1700_final_report.md) establishes four distinct analytical tiers that must be clearly separated in the manuscript:

1. **Tier 1 — Pre-Registered Primary Confirmatory Family (`SAP-RAG-2026-v1.0` §4, §5, §7.1, §11; Claim Registry `H1`):**
   - Evaluates the two co-primary endpoints ($\Delta\text{EM}$ via exact two-sided McNemar test; $\Delta F_1$ via paired two-sided Pratt Wilcoxon signed-rank test) on the full valid confirmatory sample ($N = 1,700$ queries).
   - Controlled at $\alpha_{\text{FWER}} = 0.05$ via Holm-Bonferroni with $m = 2$.
2. **Tier 2 — Planned Secondary Pre-Reranking Coverage Conditioning Families (`sprint6_0_confirmatory_1700_final_report.md` §2 $H_1, H_0$ & Table 2; Claim Registry `H2`):**
   - Conditioned strictly on pre-reranking BM25 top-20 candidate pool coverage ($C_{\text{pool}}$), a baseline covariate fixed prior to cross-encoder scoring.
   - Because Table 2 in `confirmatory_1700_final_stats.json` displays 7 rows—combining the **2 parent binary partition rows** (`Complete Evidence Pool` $n = 1,111$ and `Incomplete Evidence Pool` $n = 589$, where $1,111 + 589 = 1,700$) with **5 child granular coverage-fraction rows** (`Coverage 2/2` $n = 733$, `Coverage 1/2` $n = 401$, `Coverage 3/3` $n = 271$, `Coverage 2/3` $n = 80$, `Coverage 4/4` $n = 88$; total $n = 1,573$, with the remaining $127$ queries in smaller partial/4+ coverage fractions not tabulated separately)—pooling all 7 rows into a single family ($m = 7$) mixes parent totals with child strata.
   - To eliminate parent-child pooling while preserving full transparency, `final_manuscript_stats_v1.json` now records:
     - **Family 2a (`pre_reranking_parent_pool_partition_2`):** Non-overlapping binary pool partition (`Complete Pool` $n = 1,111$, `Incomplete Pool` $n = 589$), with $m = 2$ per metric and $2m = 4$ joint.
     - **Family 2b (`pre_reranking_granular_coverage_fractions_5`):** Non-overlapping granular coverage-fraction strata (`Coverage 2/2`, `1/2`, `3/3`, `2/3`, `4/4`), with $m = 5$ per metric and $2m = 10$ joint.
     - **Table 2 Pooled Reference (`table2_coverage_strata`):** All 7 rows of Table 2 ($m = 7$ per metric, $2m = 14$ joint), retained unchanged for backward compatibility.
3. **Tier 3 — Planned Secondary / Exploratory Pre-Reranking Query-Topology Families (Table 4 & `manifest_1700.json` Stratification Axes):**
   - Conditioned on pre-reranking query structure (`question_type` and `hop_count`).
   - Because Table 4 in `confirmatory_1700_final_stats.json` displays 9 rows—pooling the **2 Question-Type marginals** (`Bridge` $n = 1,358$, `Comparison` $n = 342$), the **3 Hop-Count marginals** (`2-Hop` $n = 1,145$, `3-Hop` $n = 408$, `4+-Hop` $n = 147$), and **4 of the 6 cross-classified cells**—`final_manuscript_stats_v1.json` now separates them into three mutually exclusive, exhaustive ($N = 1,700$) partition-aligned families alongside the 9-row table reference:
     - **Family 4a (`pre_reranking_question_type_partition_2`):** `Bridge Questions` ($n = 1,358$) vs. `Comparison Questions` ($n = 342$), with $m = 2$ per metric and $2m = 4$ joint.
     - **Family 4b (`pre_reranking_hop_count_partition_3`):** `2-Hop Queries` ($n = 1,145$), `3-Hop Queries` ($n = 408$), `4+-Hop Queries` ($n = 147$), with $m = 3$ per metric and $2m = 6$ joint.
     - **Family 4c (`pre_reranking_question_x_hop_6_cells`):** Complete 6-cell cross-classification (`2-Hop Bridge` $n = 882$, `2-Hop Comparison` $n = 263$, `3-Hop Bridge` $n = 352$, `3-Hop Comparison` $n = 56$, `4+-Hop Bridge` $n = 124$, `4+-Hop Comparison` $n = 23$), with $m = 6$ per metric and $2m = 12$ joint.
     - **Table 4 Pooled Reference (`table4_question_and_hop`):** All 9 published rows of Table 4 ($m = 9$ per metric, $2m = 18$ joint), retained unchanged.
4. **Tier 4 — Post-Reranking Observational Transition and Context-Change Families (Tables 3 & 5; Claim Registry `H3, H4, H5`):**
   - Conditioned on **observed post-reranking document transitions** across the $N = 5$ boundary rather than pre-reranking baseline covariates alone (`PROMOTED`, `ALREADY_SATURATED`, `UNRECOVERED`, and `DEMOTED` partition the $1,111$ complete-pool queries by how CE moved gold evidence relative to BM25; `DIFFERENT_TOP_N_SET`, `REORDERED_ONLY`, and `EXACT_ORDER_TIE` partition all $1,700$ queries by post-reranking top-5 set overlap and permutation).
   - Both families are already mutually exclusive and exhaustive ($N = 1,700$):
     - **Family 3 (`post_reranking_transition_categories_5`):** `PROMOTED` ($n = 380$), `ALREADY_SATURATED` ($n = 566$), `UNRECOVERED` ($n = 131$), `DEMOTED` ($n = 34$), `INCOMPLETE_POOL` ($n = 589$), with $m = 5$ per metric and $2m = 10$ joint.
     - **Family 5 (`post_reranking_context_change_partition_3`):** `DIFFERENT_TOP_N_SET` ($n = 1,603$), `REORDERED_ONLY` ($n = 93$), `EXACT_ORDER_TIE` ($n = 4$), with $m = 3$ per metric and $2m = 6$ joint.

#### 6.2.2 Complete Partition-Aligned Holm-Bonferroni Summary Table

| Partition-Aligned Family | Conditioning Tier & Partition Sum | Stratum ($n$) | EM Raw $p$ | EM Rank ($k/m$, Mult) | EM Partition $p_{\text{HB}}$ ($m$) | EM Joint $p_{\text{HB,Jt}}$ ($2m$) | F1 Raw $p$ | F1 Rank ($k/m$, Mult) | F1 Partition $p_{\text{HB}}$ ($m$) | F1 Joint $p_{\text{HB,Jt}}$ ($2m$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Primary Confirmatory** (`m = 2`) | Tier 1: Pre-registered primary ($N = 1,700$) | `Overall (N=1,700)` | `3.5202e-20` | `2/2` ($\times 1$) | **`3.5202e-20`** | **`3.5202e-20`** | `4.2674e-29` | `1/2` ($\times 2$) | **`8.5349e-29`** | **`8.5349e-29`** |
| **2a. Pre-Reranking Parent Pool Partition** (`m = 2`, `2m = 4`) | Tier 2: Pre-reranking binary partition ($\sum n = 1,700$) | `Complete Evidence Pool` ($1,111$) | `2.6521e-20` | `1/2` ($\times 2$) | **`5.3043e-20`** | **`7.9564e-20`** | `7.8648e-29` | `1/2` ($\times 2$) | **`1.5730e-28`** | **`3.1459e-28`** |
| | | `Incomplete Evidence Pool` ($589$) | `0.42395` | `2/2` ($\times 1$) | `0.42395` (NS) | `0.42395` (NS) | `0.034021` | `2/2` ($\times 1$) | `0.034021`* | `0.068042` (NS) |
| **2b. Pre-Reranking Granular Coverage Fractions** (`m = 5`, `2m = 10`) | Tier 2: Pre-reranking granular fractions ($\sum n = 1,573$) | `Coverage 2/2` ($733$) | `7.8646e-16` | `1/5` ($\times 5$) | **`3.9323e-15`** | **`7.0781e-15`** | `1.9151e-24` | `1/5` ($\times 5$) | **`9.5755e-24`** | **`1.9151e-23`** |
| | | `Coverage 3/3` ($271$) | `1.4197e-04` | `2/5` ($\times 4$) | **`5.6788e-04`** | **`9.9379e-04`** | `5.3907e-05` | `2/5` ($\times 4$) | **`2.1563e-04`** | **`4.3125e-04`** |
| | | `Coverage 4/4` ($88$) | `0.28906` | `3/5` ($\times 3$) | `0.86719` (NS) | `1.0000` (NS) | `0.045811` | `3/5` ($\times 3$) | `0.13743` (NS) | `0.27487` (NS) |
| | | `Coverage 1/2` ($401$) | `0.34375` | `4/5` ($\times 2$) | `0.86719` (NS) | `1.0000` (NS) | `0.10055` | `4/5` ($\times 2$) | `0.20111` (NS) | `0.50277` (NS) |
| | | `Coverage 2/3` ($80$) | `1.0000` | `5/5` ($\times 1$) | `1.0000` (NS) | `1.0000` (NS) | `0.32356` | `5/5` ($\times 1$) | `0.32356` (NS) | `1.0000` (NS) |
| **3. Post-Reranking Transition Categories** (`m = 5`, `2m = 10`) | Tier 4: Post-reranking observational ($\sum n = 1,700$) | `PROMOTED` ($380$) | `6.2889e-44` | `1/5` ($\times 5$) | **`3.1444e-43`** | **`5.6600e-43`** | `7.9747e-47` | `1/5` ($\times 5$) | **`3.9874e-46`** | **`7.9747e-46`** |
| | | `DEMOTED` ($34$) | `1.2207e-04` | `2/5` ($\times 4$) | **`4.8828e-04`** | **`8.5449e-04`** | `5.1007e-06` | `2/5` ($\times 4$) | **`2.0403e-05`** | **`4.0806e-05`** |
| | | `ALREADY_SATURATED` ($566$) | `0.016674` | `3/5` ($\times 3$) | `0.050022` (NS) | `0.083369` (NS) | `0.10134` | `5/5` ($\times 1$) | `0.10134` (NS) | `0.30401` (NS) |
| | | `UNRECOVERED` ($131$) | `0.17969` | `4/5` ($\times 2$) | `0.35938` (NS) | `0.35938` (NS) | `0.010280` | `3/5` ($\times 3$) | **`0.030841`** | `0.061682` (NS) |
| | | `INCOMPLETE_POOL` ($589$) | `0.42395` | `5/5` ($\times 1$) | `0.42395` (NS) | `0.42395` (NS) | `0.034021` | `4/5` ($\times 2$) | `0.068042` (NS) | `0.13608` (NS) |
| **4a. Pre-Reranking Question Type** (`m = 2`, `2m = 4`) | Tier 3: Pre-reranking marginal ($\sum n = 1,700$) | `Comparison Questions` ($342$) | `8.7358e-16` | `1/2` ($\times 2$) | **`1.7472e-15`** | **`1.7472e-15`** | `2.0999e-16` | `1/2` ($\times 2$) | **`4.1997e-16`** | **`8.3994e-16`** |
| | | `Bridge Questions` ($1,358$) | `4.5693e-09` | `2/2` ($\times 1$) | **`4.5693e-09`** | **`4.5693e-09`** | `3.8501e-16` | `2/2` ($\times 1$) | **`4.1997e-16`** | **`1.1550e-15`** |
| **4b. Pre-Reranking Hop Count** (`m = 3`, `2m = 6`) | Tier 3: Pre-reranking marginal ($\sum n = 1,700$) | `2-Hop Queries` ($1,145$) | `1.1489e-15` | `1/3` ($\times 3$) | **`3.4468e-15`** | **`5.7446e-15`** | `7.2694e-24` | `1/3` ($\times 3$) | **`2.1808e-23`** | **`4.3617e-23`** |
| | | `3-Hop Queries` ($408$) | `1.9804e-04` | `2/3` ($\times 2$) | **`3.9608e-04`** | **`5.9412e-04`** | `1.7638e-05` | `2/3` ($\times 2$) | **`3.5275e-05`** | **`7.0550e-05`** |
| | | `4+-Hop Queries` ($147$) | `0.038574` | `3/3` ($\times 1$) | **`0.038574`**† | **`0.038574`**† | `0.010029` | `3/3` ($\times 1$) | **`0.010029`** | **`0.020058`** |
| **4c. Pre-Reranking Question $\times$ Hop 6-Cells** (`m = 6`, `2m = 12`) | Tier 3: Pre-reranking cross-cells ($\sum n = 1,700$) | `2-Hop Comparison` ($263$) | `1.1893e-13` | `1/6` ($\times 6$) | **`7.1360e-13`** | **`1.3083e-12`** | `3.5014e-14` | `1/6` ($\times 6$) | **`2.1009e-13`** | **`4.2017e-13`** |
| | | `2-Hop Bridge` ($882$) | `3.1385e-06` | `2/6` ($\times 5$) | **`1.5693e-05`** | **`2.8247e-05`** | `1.4193e-12` | `2/6` ($\times 5$) | **`7.0964e-12`** | **`1.4193e-11`** |
| | | `3-Hop Bridge` ($352$) | `2.8872e-03` | `3/6` ($\times 4$) | **`0.011549`** | **`0.020211`** | `3.1258e-04` | `3/6` ($\times 4$) | **`0.001250`** | **`0.002501`** |
| | | `3-Hop Comparison` ($56$) | `0.039062` | `4/6` ($\times 3$) | `0.11719` (NS) | `0.19531` (NS) | `0.011649` | `4/6` ($\times 3$) | **`0.034946`** | `0.069892` (NS) |
| | | `4+-Hop Bridge` ($124$) | `0.17969` | `5/6` ($\times 2$) | `0.35938` (NS) | `0.35938` (NS) | `0.058205` | `6/6` ($\times 1$) | `0.091351` (NS) | `0.19531` (NS) |
| | | `4+-Hop Comparison` ($23$) | `0.25000` | `6/6` ($\times 1$) | `0.35938` (NS) | `0.35938` (NS) | `0.045676` | `5/6` ($\times 2$) | `0.091351` (NS) | `0.19531` (NS) |
| **5. Post-Reranking Context-Change** (`m = 3`, `2m = 6`) | Tier 4: Post-reranking observational ($\sum n = 1,700$) | `DIFFERENT_TOP_N_SET` ($1,603$) | `1.5078e-20` | `1/3` ($\times 3$) | **`4.5234e-20`** | **`7.5390e-20`** | `2.4973e-29` | `1/3` ($\times 3$) | **`7.4918e-29`** | **`1.4984e-28`** |
| | | `EXACT_ORDER_TIE` ($4$) | `1.0000` | `2/3` ($\times 2$) | `1.0000` (NS) | `1.0000` (NS) | `1.0000` | `3/3` ($\times 1$) | `1.0000` (NS) | `1.0000` (NS) |
| | | `REORDERED_ONLY` ($93$) | `1.0000` | `3/3` ($\times 1$) | `1.0000` (NS) | `1.0000` (NS) | `0.56289` | `2/3` ($\times 2$) | `1.0000` (NS) | `1.0000` (NS) |

*\*Note on `Incomplete Evidence Pool` F1 ($p_{\text{raw}} = 0.034021$):* In the 2-stratum F1-only binary pool family ($m=2$), `Complete Pool` F1 is rejected at rank 1 ($\times 2$), leaving `Incomplete Pool` F1 at rank 2 with multiplier $1$ ($p_{\text{HB}} = 0.034021$). However, when adjusting across the 2 co-primary metrics within `Incomplete Pool` ($m=2$, multiplier $2$), or in the joint EM+F1 binary pool family ($2m=4$, rank 3, multiplier $2$), or in the 5-category transition family (`Table 3`, $m=5$, rank 4, multiplier $2$), $p_{\text{HB}} = 0.068042 \ge 0.05$ (and $0.136084$ in the 7-row Table 2 family $m=7$), and its 95% paired bootstrap CI (`[-0.07 pp, +2.52 pp]`) spans zero. Both values must be stated transparently in the manuscript.  
*†Note on `4+-Hop Queries` EM ($p_{\text{raw}} = 0.038574$):* When evaluated in the partition-aligned 3-stratum hop-count family ($m=3$, or $2m=6$ joint), both `2-Hop` and `3-Hop` are strongly rejected ($p < 10^{-3}$), placing `4+-Hop` EM last at multiplier $1$ ($p_{\text{HB}} = 0.038574 < 0.05$). In the 9-row Table 4 pooled family ($m=9$), `4+-Hop` EM ranks ahead of `3-Hop Comparison` EM ($0.039062$) with multiplier $2$ ($p_{\text{HB}} = 0.077148 \ge 0.05$). Reporting both the partition-aligned ($m=3$) and table-pooled ($m=9$) adjustments makes this sensitivity completely transparent.

---

### 6.3 Paired Bootstrap Implementation & Monte Carlo Uncertainty Audit

An independent code-level inspection and numerical verification was conducted on both bootstrap implementations in the repository:

1. **Exact Code Locations & Parameter Alignment:**
   - [`src/evaluation/statistics.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/statistics.py#L205-L266) (`compute_paired_bootstrap_ci`, lines 205–266):
     - Resamples query-level paired differences `diff_arr = np.asarray(differences, dtype=np.float64)` where $d_i = M_{\text{CE},i} - M_{\text{NoCE},i}$.
     - PRNG: `rng = np.random.Generator(np.random.PCG64(seed))` with `seed = 42` and `num_replicates = 2000`.
     - Resampling index matrix: `indices = rng.integers(0, n, size=(num_replicates, n))` of shape `(2000, n)`.
     - Bootstrap replicate means: `boot_means = np.mean(diff_arr[indices], axis=1)`.
     - Percentile bounds: `np.percentile(boot_means, 2.5)` and `np.percentile(boot_means, 97.5)` using NumPy's default `method="linear"` interpolation, rounded to 4 decimal places (`round(ci_lower, 4)`).
   - [`scripts/analyze_confirmatory_1700.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/analyze_confirmatory_1700.py#L45-L86) (`compute_bootstrap_ci`, lines 45–86):
     - Computes paired differences `deltas = arr_b - arr_a` where `arr_a` is No-CE and `arr_b` is CE.
     - PRNG: `rng = np.random.default_rng(seed)` with `seed = 42` and `n_resamples = 2000`.
     - Resampling index matrix: `indices = rng.integers(0, n, size=(n_resamples, n))` of shape `(2000, n)`.
     - Bootstrap replicate means: `boot_deltas = np.mean(deltas[indices], axis=1)`.
     - Percentile bounds: `np.percentile(boot_deltas, 2.5)` and `np.percentile(boot_deltas, 97.5)` (`method="linear"`), persisted at full IEEE-754 float64 precision in JSON and rounded to 4 decimal places in tables.
2. **Pairing & Bit-Identity Verification:**
   - Because `np.random.default_rng(42)` instantiates `Generator(PCG64(42))` in NumPy `2.3.3`, both functions generate the **exact same bit-for-bit `(2000, n)` integer index matrix** (`np.array_equal(idx_default_rng, idx_pcg64) == True`).
   - Across all 27 evaluated strata, resampling `arr_a[indices]` and `arr_b[indices]` with the shared index matrix `indices` and subtracting their replicate means satisfies:
     $$\max_{b \in \{1,\dots,2000\}} \left|\frac{1}{n}\sum_{j=1}^n M_{\text{CE}, I_{b,j}} - \frac{1}{n}\sum_{j=1}^n M_{\text{NoCE}, I_{b,j}} - \frac{1}{n}\sum_{j=1}^n d_{I_{b,j}}\right| < 10^{-15}$$
     confirming 100% query-level pairing with zero independent branch resampling.
   - Although `src/evaluation/statistics.py` checks `if n < 3 or np.all(diff_arr == diff_arr[0])` while `scripts/analyze_confirmatory_1700.py` checks `if n == 1 or np.all(deltas == deltas[0])`, the smallest stratum in the study has $n = 4$ (`EXACT_ORDER_TIE`, where all $d_i = 0.0$ so both functions trigger the degenerate branch `[0.0, 0.0]`), followed by `4+-Hop Comparison` ($n = 23$) and `DEMOTED` ($n = 34$). Thus both functions agree to 4 decimal places on **100% of strata (`27/27`)**.
3. **Monte Carlo Endpoint Uncertainty of $B = 2,000$ Replicates:**
   - By the asymptotic variance of sample quantiles (Bahadur order-statistic representation), the Monte Carlo standard error of an empirical quantile $\hat{Q}_p$ at $p \in \{0.025, 0.975\}$ across $B = 2,000$ bootstrap replicates is:
     $$\text{SE}_{\text{MC}}(\hat{Q}_p) \approx \frac{\sqrt{p(1-p)/B}}{\phi(z_{0.975})} \cdot \text{SE}_{\hat{\Delta}} = \frac{\sqrt{0.024375 / 2000}}{0.058441} \cdot \text{SE}_{\hat{\Delta}} = 0.05973 \cdot \text{SE}_{\hat{\Delta}}$$
   - For the primary overall benchmark ($N = 1,700$):
     - **Overall $\Delta\text{EM}$ (`+8.12 pp`, 95% CI `[+6.41 pp, +9.82 pp]`):** Analytical $\text{SE}_{\hat{\Delta}} = 0.8822\text{ pp}$ (empirical bootstrap SD $= 0.8719\text{ pp}$), yielding a Monte Carlo endpoint standard error of only **$\text{SE}_{\text{MC}} = \pm 0.0527\text{ pp}$** (`95% MC band = ±0.1033 pp`).
     - **Overall $\Delta F_1$ (`+10.52 pp`, 95% CI `[+8.75 pp, +12.16 pp]`):** Analytical $\text{SE}_{\hat{\Delta}} = 0.8726\text{ pp}$ (empirical bootstrap SD $= 0.8572\text{ pp}$), yielding a Monte Carlo endpoint standard error of only **$\text{SE}_{\text{MC}} = \pm 0.0521\text{ pp}$** (`95% MC band = ±0.1021 pp`).
   - Exact seed pinning (`seed = 42`, PCG64) makes every reported bootstrap interval 100% deterministic and reproducible across executions.

---

### 6.4 Cost and Telemetry Reporting Rule for Manuscript

All manuscript sections and tables reporting token consumption or expenditure must adhere to the following verified accounting distinction:

1. **Exact Verified Token Totals Across All 3,400 Reconciled Valid Branches ($N = 1,700$ Pairs):**
   - `prompt_tokens`: **`2,455,785`** (`1,227,540` No-CE + `1,228,245` CE; mean `722.29` / branch)
   - `completion_tokens` (visible answer tokens): **`12,411`** (`6,345` No-CE + `6,066` CE; mean `3.65` / branch)
   - `thinking_tokens` (internal reasoning tokens): **`782,227`** (`400,256` No-CE + `381,971` CE; mean `230.07` / branch)
   - `total_tokens`: **`3,250,423`** (`1,634,141` No-CE + `1,616,282` CE; mean `956.01` / branch)
   - Additive identity verified on all 3,400 branches: $2,455,785 + 12,411 + 782,227 = 3,250,423$.
2. **Three-Way Financial Distinction:**
   - **Local Script Formula Estimate:** **`$0.4226 USD` (`$0.422575275` exact) / `₹35.50 INR` (`₹35.4963231` exact)**, computed deterministically from the reconciled token totals using the runner's hardcoded Gemini Flash pricing constants (`$0.075 / 1M` prompt tokens + `$0.30 / 1M` completion and thinking tokens at `84.0 INR/USD` in [`scripts/run_confirmatory_1700.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L274-L275)).
   - **Historical Checkpoint Spend-Cap Observation at Q#381 (`380` Completed Pairs):** Raw ledger lines `382–386` in [`evaluation_records.jsonl`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl#L382-L386) record `429 RESOURCE_EXHAUSTED: Your project has exceeded its monthly spending cap` at `2026-10-29T05:37:01Z` when the Google AI Studio project monthly spend cap was configured at `₹100.00 INR` (`docs/sprint5_13_recovery_batch13_execution_report.md`), before the user raised the cap to `₹500.00 INR` (`docs/sprint6_0_confirmatory_1700_final_report.md` Table 6). Any specific provider-console meter readout at that checkpoint (such as `₹109.43 INR`) is an external historical run-note from the Google AI Studio UI and is not stored in local repository files.
   - **Final Provider-Billed Total Across All 1,700 Pairs:** **Unverified in local repository artifacts (`UNVERIFIED_NO_LOCAL_BILLING_EXPORT`)**—no Google Cloud / AI Studio invoice export is stored in the repository (though cumulative project billing remained strictly below the `₹500.00 INR` project spend cap). Never present the `$0.4226 USD / ₹35.50 INR` script formula estimate as an audited provider invoice.

---

### 6.5 Final Pre-Sprint 9 Gate Status

- **Full Repository Test Suite (`pytest -v`):** **PASS (`214 passed, 1 skipped, 0 failed, 0 errors`)**
- **Frozen Artifact Byte-for-Byte Immutability (`11/11` files):** **PASS**
- **Partition-Aligned Holm-Bonferroni Families Added & Verified (`final_manuscript_stats_v1.json`):** **PASS**
- **Paired Bootstrap Implementation & Monte Carlo Endpoint Uncertainty Verified:** **PASS**
- **Cost & Telemetry Three-Way Distinction Documented:** **PASS**
- **Pre-Sprint 9 Gate Verdict:** **`PASS` (Ready for Sprint 9 Figure Generation)**
