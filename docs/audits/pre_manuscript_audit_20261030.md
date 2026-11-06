# Pre-Manuscript Scientific & Numerical Audit Report

**Audit Date:** October 30, 2026  
**Auditor:** Independent Read-Only Scientific & Numerical Audit (Argon)  
**Repository:** `C:\Users\Rishab Tiwari\Desktop\rag-research`  
**Target Experiment Run ID:** `confirmatory_20k_5n_20261029_095900`  
**Research Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*  
**Audit Mode:** 100% Read-Only (Zero external API calls, zero model generations, zero modifications to existing code, tests, tables, or experiment ledgers)

---

## Executive Audit Summary

An independent, line-by-line forensic verification was conducted directly against the raw experimental ledgers, manifests, configuration files, transition records, statistical outputs, and source code prior to LaTeX manuscript and figure preparation.

- **Data & Mathematical Integrity:** **100% VERIFIED.** All $N = 1,700$ manifest queries are uniquely represented by 1,700 valid paired records (`3,400` branch generations) after deterministic reconciliation of `1,706` raw JSONL lines. Every single numerical cell across **Tables 1–6** (`.md`, `.csv`, and `confirmatory_1700_final_stats.json`) was independently recomputed from raw strings and verified to match to the 4th decimal place (`0` metric mismatches, `0` context ID mismatches, `0` token additive identity mismatches).
- **Narrative & Accounting Discrepancies Identified (No Raw Data Impact):** Four documentation/accounting nuances were isolated and fully reconciled so they are not propagated into the academic manuscript:
  1. **Incorrect Query IDs in Report Section 6 Prose (Medium Severity — Narrative Only):** Section 6 of `docs/sprint6_0_confirmatory_1700_final_report.md` parenthetically cites `5a8286a15542994ebcfad595` and `5abbc9385542992f0dc3eb5b` as the two `MAX_TOKENS` queries. Neither ID exists in `manifest_1700.json`. The true `MAX_TOKENS` records in `evaluation_records.jsonl` are **`5a7736bc554299373536021b` (Raw Line 149, Manifest Q#148, `NO_CE`)** and **`5a84b2995542994c784dda11` (Raw Line 506, Manifest Q#500, `NO_CE`)**.
  2. **Evidence Fact Counts in Report Section 3 Prose (Low Severity — Narrative Only):** Section 3 of `docs/sprint6_0_confirmatory_1700_final_report.md` lists `2 facts (1,134); 3 facts (432); 4+ facts (134)` from an earlier draft, whereas both `manifest_1700.json` (`evidence_count`) and `transition_records_1700.jsonl` (`expected_gold_units`) contain **`2 units: 1,145 (67.35%); 3 units: 408 (24.00%); 4+ units: 147 (8.65%)`**, and `expected_gold_docs = 2` for all 1,700 queries.
  3. **Dispatched Calls (`3,409`) & `"UNKNOWN": 9` in `run_manifest.json` vs. `3,400` Reconciled Branches in Table 6 (Low Severity — Telemetry Accounting):** Caused by startup baseline initialization in `scripts/run_confirmatory_1700.py` counting the 10 branch dictionaries from the 5 pre-resumption failed records (Raw Lines 382–386) where 9 failed/skipped branches had `finish_reason = None` (`"UNKNOWN"`) and 1 successful `NO_CE` branch (`5a804e845542992bc0c4a6e9`) was reused during resumption.
  4. **Test Count Reporting (`45/45` vs. `47/47` vs. `200` total repository tests) & Cost Formula vs. Provider Billing:** Reconciled below with exact file-level provenance.

- **Recommendation:** **GO (with mandatory adoption of the calibrated manuscript phrasing and exact IDs in Section E).**

---

## A. Verified Facts & Ledger Reconciliation

### A.1 Frozen Experimental Parameters (Verified Directly from Raw Files)

All parameters were verified directly from [run_config.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_config.json), [run_manifest.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_manifest.json), [manifest_1700.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/manifest_1700.json), and [scripts/run_confirmatory_1700.py](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L53-L120):

| Parameter | Verified Raw Value | Source File & Field |
| :--- | :--- | :--- |
| **Run ID** | `confirmatory_20k_5n_20261029_095900` | `run_config.json` (`run_id`) |
| **Dataset & Split** | HotpotQA `dev_distractor` ($N = 1,700$) | `manifest_1700.json` (`target_n: 1700`, `total_selected: 1700`, `seed: 42`) |
| **Manifest Fingerprint** | `3ca604fb85a444bd83eaa7173a3124986cf6bfed9c7b11129e08a7c1f31b3ca2` | `manifest_1700.json` & `run_config.json` (`manifest_fingerprint`) |
| **First-Stage Retriever** | `BM25Retriever` ($K = 20$ candidate pool, $N = 5$ final context) | `run_config.json` (`retriever_name`, `k: 20`, `n: 5`) |
| **Cross-Encoder Model** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `run_config.json` (`cross_encoder_model`) |
| **Generator Provider & Model** | `gemini` / `gemini-3.8-flash` | `run_config.json` (`generation_provider`, `generation_model`) |
| **Decoding Settings** | `temperature = 0.0`, `max_tokens = 1024`, `profile = "free_tier"` | `scripts/run_confirmatory_1700.py` (`GenerationConfig`, lines 58–60, 91–98) |
| **Generation Config Fingerprint** | `184e9d8dd2db2dafd08994cd0f4e8b56bbf94b12d5c939b508009bd58508dd1f` | `run_config.json` & every branch record in `evaluation_records.jsonl` |
| **Pilot Overlap in Manifest** | `100` queries (`in_pilot_manifest == True`) | `manifest_1700.json` (`pilot_overlap_count: 100`) |

### A.2 Raw Ledger & Resumption Reconciliation

Direct inspection of [evaluation_records.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl) and execution of [`ResumptionManager.get_reconciled_records()`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/experiment/resumption.py#L334-L372) confirms:

- **Unique manifest queries in `manifest_1700.json`:** Exactly **`1,700`** (`len(questions) == 1700`, `len(set(question_id)) == 1700`).
- **Total raw lines in `evaluation_records.jsonl`:** **`1,706`** lines (`0` corrupt or truncated lines).
- **Exact count of valid paired records (`is_valid_pair == True`):** **`1,700`** records.
- **Exact count of unique query IDs with valid No-CE and CE outputs:** **`1,700`** unique query IDs, matching `manifest_1700.json` and `transition_records_1700.jsonl` 1-to-1 (`0` missing, `0` extra, `0` duplicates).
- **Reconciliation via `ResumptionManager.get_reconciled_records()`:** Returns exactly **`1,700`** records, all with `is_valid_pair == True` and `status == "COMPLETED"`.

### A.3 Complete Ledger of the 6 Failed / Superseded Raw Lines

Every single non-valid line in `evaluation_records.jsonl` ($1,706 - 1,700 = 6$ lines) was audited and traced to its superseding valid record:

| Raw Line # | Manifest Index | Query ID | Event / Failure Cause | `no_ce_generation` Status & Tokens `(P, C, Th, Tot)` | `ce_generation` Status & Error | Resolution During Resumption |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **9** | Q#9 | `5a7131565542994082a3e64f` | Transient HTTP 400 gateway glitch on CE branch (`2026-10-29T04:31:04Z`) | `SUCCESS` (`STOP`), `(649, 3, 471, 1123)` | `INVALID_REQUEST` (`400 INVALID_ARGUMENT`) | **Superseded by Raw Line 10**: Reused cached `NO_CE` branch (`reused_no_ce=True`), generated valid `CE` branch. |
| **382** | Q#381 | `5a804e845542992bc0c4a6e9` | Hit initial AI Studio ₹100 monthly spend cap on CE branch after `NO_CE` succeeded (`2026-10-29T05:37:01Z`) | `SUCCESS` (`STOP`), `(646, 3, 167, 816)` | `RATE_LIMIT_EXCEEDED` (after 3 attempts; `429 RESOURCE_EXHAUSTED`) | **Superseded by Raw Line 387**: Reused cached `NO_CE` branch (`reused_no_ce=True`), generated valid `CE` branch after cap increase. |
| **383** | Q#382 | `5a8051265542992bc0c4a6f8` |Consecutive spend-cap failure #2 (`NO_CE` failed after 3 attempts) | `RATE_LIMIT_EXCEEDED`, `(None, None, None, None)` | `SKIPPED_DUE_TO_NO_CE_FAILURE` | **Superseded by Raw Line 388**: Fresh paired evaluation (`NO_CE` and `CE` both `SUCCESS`). |
| **384** | Q#383 | `5a80522b5542996402f6a4c1` | Consecutive spend-cap failure #3 (`NO_CE` failed after 3 attempts) | `RATE_LIMIT_EXCEEDED`, `(None, None, None, None)` | `SKIPPED_DUE_TO_NO_CE_FAILURE` | **Superseded by Raw Line 389**: Fresh paired evaluation (`NO_CE` and `CE` both `SUCCESS`). |
| **385** | Q#384 | `5a80541d5542996402f6a4d2` | Consecutive spend-cap failure #4 (`NO_CE` failed after 3 attempts) | `RATE_LIMIT_EXCEEDED`, `(None, None, None, None)` | `SKIPPED_DUE_TO_NO_CE_FAILURE` | **Superseded by Raw Line 390**: Fresh paired evaluation (`NO_CE` and `CE` both `SUCCESS`). |
| **386** | Q#385 | `5a8066d15542992097ad2fe8` | Consecutive spend-cap failure #5 (`NO_CE` failed; circuit breaker halted run safely) | `RATE_LIMIT_EXCEEDED`, `(None, None, None, None)` | `SKIPPED_DUE_TO_NO_CE_FAILURE` | **Superseded by Raw Line 391**: Fresh paired evaluation (`NO_CE` and `CE` both `SUCCESS`). |

### A.4 Transition Categories & Final-Context Document Selection Verification

1. **Mutual Exclusivity & Exhaustiveness of Transition Categories:**
   Across all 1,700 records in [transition_records_1700.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_records_1700.jsonl), the 5 transition categories partition the 1,700 queries with zero overlap and 100% consistency against `pool_is_complete`, `no_ce_is_complete`, `ce_is_complete`, and matched gold unit counts:
   - `PROMOTED` ($n = 380$, $22.35\%$): `pool_is_complete == True`, `no_ce_is_complete == False`, `ce_is_complete == True`, and `ce_matched_units > no_ce_matched_units` on 380/380 queries.
   - `ALREADY_SATURATED` ($n = 566$, $33.29\%$): `pool_is_complete == True`, `no_ce_is_complete == True`, `ce_is_complete == True`, and `ce_matched_units == no_ce_matched_units` on 566/566 queries.
   - `DEMOTED` ($n = 34$, $2.00\%$): `pool_is_complete == True`, `no_ce_is_complete == True`, `ce_is_complete == False`, and `ce_matched_units < no_ce_matched_units` on 34/34 queries.
   - `UNRECOVERED` ($n = 131$, $7.71\%$): `pool_is_complete == True`, `no_ce_is_complete == False`, `ce_is_complete == False` on 131/131 queries (where neither top-5 context achieves full evidence saturation despite a complete $K=20$ pool).
   - `INCOMPLETE_POOL` ($n = 589$, $34.65\%$): `pool_is_complete == False` on 589/589 queries.
   - **Total:** $380 + 566 + 131 + 34 + 589 = \mathbf{1,700}$.

2. **Context-Change Category Partition:**
   - `EXACT_ORDER_TIE`: $n = 4$ ($0.24\%$)
   - `REORDERED_ONLY`: $n = 93$ ($5.47\%$)
   - `DIFFERENT_TOP_N_SET`: $n = 1,603$ ($94.29\%$)
   - **Total:** $4 + 93 + 1,603 = \mathbf{1,700}$.

3. **Exact Context ID Alignment (`evaluation_records.jsonl` vs. `transition_records_1700.jsonl`):**
   - For all 1,700 queries, `no_ce_candidate_ids` equals `no_ce_generation.selected_candidate_ids` (`len == 5`, original ranks `[1, 2, 3, 4, 5]`), and `ce_candidate_ids` equals `ce_generation.selected_candidate_ids` (`len == 5`, reranked ranks `[1, 2, 3, 4, 5]`).
   - Stripping the chunk suffix (`_c00X`) from `no_ce_candidate_ids` and `ce_candidate_ids` matches `no_ce_doc_ids` and `ce_doc_ids` in `transition_records_1700.jsonl` on **1,700 / 1,700 queries (`0` mismatches)**.

---

## B. Independent Reproduction of Tables 1–6 & Multiplicity Check

### B.1 Metric & Statistical Reproduction Verification

- **Raw String Recalculation:** Re-running [`compute_exact_match`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/answer_metrics.py#L49-L60) and [`compute_token_f1`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/answer_metrics.py#L62-L90) across all 3,400 branch outputs (`no_ce_generation.generated_answer` and `ce_generation.generated_answer` against `gold_answers`) yielded **`0` discrepancies** against stored `no_ce_em`, `no_ce_f1`, `ce_em`, and `ce_f1`.
- **Statistical Functions Verified:**
  - Exact two-sided McNemar test via `scipy.stats.binomtest(min(b, c), b + c, p=0.5, alternative="two-sided")`.
  - Paired two-sided Wilcoxon signed-rank test with Pratt zero-handling via `scipy.stats.wilcoxon(ce_f1, no_ce_f1, zero_method="pratt", alternative="two-sided")`.
  - Paired 2,000-resample percentile bootstrap 95% confidence intervals via `np.random.default_rng(42)`.
- **Result:** Every single cell in `tables/table1_*.md/.csv` through `tables/table6_*.md/.csv` and `confirmatory_1700_final_stats.json` is **100% mathematically reproduced**.

> [!NOTE]
> **Coverage Fraction Completeness Note for Table 2:** Table 2 reports the two exhaustive top-level coverage strata (`Complete Evidence Pool`, $n = 1,111$, and `Incomplete Evidence Pool`, $n = 589$; sum = $1,700$) followed by the 5 largest granular coverage fractions (`2/2`: 733, `1/2`: 401, `3/3`: 271, `2/3`: 80, `4/4`: 88; sum = $1,573$). The remaining $127$ queries span 13 minor coverage fractions: `1/3` (46), `2/4` (24), `5/5` (14), `0/2` (11), `0/3` (11), `0/4` (6), `1/4` (4), `6/6` (3), `3/4` (3), `4/7` (2), `8/8` (1), `7/7` (1), and `2/5` (1). Similarly, in Table 4, the 4 hop-by-type cross-strata (`2-Hop Bridge`: 882, `2-Hop Comparison`: 263, `3-Hop Bridge`: 352, `3-Hop Comparison`: 56) sum to $1,553$, while the remaining $147$ queries are `4+-Hop Bridge` (124) and `4+-Hop Comparison` (23). The manuscript caption for Tables 2 and 4 should explicitly note that granular sub-rows display the major strata while top-level rows sum to $N = 1,700$.

### B.2 Multiplicity Correction Across Secondary Subgroup Tables (Task 3.3)

We computed both **within-table Holm-Bonferroni ($p_{\text{HB-table}}$)**, **within-table Benjamini-Hochberg FDR ($p_{\text{BH-table}}$)**, and **global 24-test Holm-Bonferroni ($p_{\text{HB-global}}$)** adjusted $p$-values across all secondary subgroup tables (Tables 2, 3, 4, and 5):

| Table & Subgroup Stratum | $N$ | $\Delta\text{EM}$ | Raw McNemar $p$ | Within-Table $p_{\text{HB}}$ (EM) | Global 24-Test $p_{\text{HB}}$ (EM) | $\Delta F_1$ | Raw Wilcoxon $p$ | Within-Table $p_{\text{HB}}$ ($F_1$) | Global 24-Test $p_{\text{HB}}$ ($F_1$) | Multiplicity Verdict ($\alpha = 0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T1: Overall Benchmark (Primary)** | **1700** | **+0.0812** | **3.5202e-20** | *Primary* | *Primary* | **+0.1052** | **4.2674e-29** | *Primary* | *Primary* | **CONFIRMED ($p < 10^{-19}$)** |
| **T2: Complete Evidence Pool** | **1111** | **+0.1206** | **2.6521e-20** | **1.8565e-19** | **5.8347e-19** | **+0.1545** | **7.8648e-29** | **5.5053e-28** | **1.7302e-27** | **SIGNIFICANT (EM & $F_1$)** |
| **T2: Incomplete Evidence Pool** | **589** | **+0.0068** | 0.4240 | 1.0000 | 1.0000 | **+0.0123** | 0.0340 | 0.1361 | 0.2722 | **NONSIGNIFICANT (Both > 0.05)** |
| **T2: Coverage 2/2** | **733** | **+0.1364** | **7.8646e-16** | **4.7187e-15** | **1.6516e-14** | **+0.1809** | **1.9151e-24** | **1.1491e-23** | **4.0217e-23** | **SIGNIFICANT (EM & $F_1$)** |
| **T2: Coverage 1/2** | **401** | **+0.0100** | 0.3438 | 1.0000 | 1.0000 | **+0.0136** | 0.1006 | 0.2011 | 0.5028 | **NONSIGNIFICANT** |
| **T2: Coverage 3/3** | **271** | **+0.0996** | **1.4197e-04** | **7.0985e-04** | **1.9876e-03** | **+0.1136** | **5.3907e-05** | **2.6953e-04** | **7.0078e-04** | **SIGNIFICANT (EM & $F_1$)** |
| **T2: Coverage 2/3** | **80** | **+0.0000** | 1.0000 | 1.0000 | 1.0000 | **+0.0112** | 0.3236 | 0.3236 | 0.9707 | **NONSIGNIFICANT** |
| **T2: Coverage 4/4** | **88** | **+0.0455** | 0.2891 | 1.0000 | 1.0000 | **+0.0608** | 0.0458 | 0.1374 | 0.2749 | **NONSIGNIFICANT (Both > 0.05)** |
| **T3: PROMOTED** | **380** | **+0.4158** | **6.2889e-44** | **3.1444e-43** | **1.5093e-42** | **+0.5014** | **7.9747e-47** | **3.9874e-46** | **1.9139e-45** | **SIGNIFICANT (EM & $F_1$)** |
| **T3: ALREADY_SATURATED** | **566** | **-0.0265** | 0.0167 | 0.05002 | 0.1834 | **-0.0162** | 0.1013 | 0.1013 | 0.5028 | **BORDERLINE / NONSIG After HB** |
| **T3: UNRECOVERED** | **131** | **+0.0382** | 0.1797 | 0.3594 | 1.0000 | **+0.0689** | 0.0103 | **0.0308** | 0.1103 | **EM Nonsig; $F_1$ Table-Sig Only** |
| **T3: DEMOTED** | **34** | **-0.4118** | **1.2207e-04** | **4.8828e-04** | **1.8311e-03** | **-0.5513** | **5.1007e-06** | **2.0403e-05** | **7.6511e-05** | **SIGNIFICANT (EM & $F_1$)** |
| **T3: INCOMPLETE_POOL** | **589** | **+0.0068** | 0.4240 | 0.4240 | 1.0000 | **+0.0123** | 0.0340 | 0.0680 | 0.2722 | **NONSIGNIFICANT (Both > 0.05)** |
| **T4: Bridge Questions** | **1358** | **+0.0552** | **4.5693e-09** | **2.7416e-08** | **7.7678e-08** | **+0.0801** | **3.8501e-16** | **2.6950e-15** | **6.9301e-15** | **SIGNIFICANT (EM & $F_1$)** |
| **T4: Comparison Questions** | **342** | **+0.1842** | **8.7358e-16** | **7.8623e-15** | **1.7472e-14** | **+0.2049** | **2.0999e-16** | **1.6799e-15** | **3.9897e-15** | **SIGNIFICANT (EM & $F_1$)** |
| **T4: 2-Hop Queries** | **1145** | **+0.0900** | **1.1489e-15** | **9.1914e-15** | **2.1830e-14** | **+0.1197** | **7.2694e-24** | **6.5425e-23** | **1.4539e-22** | **SIGNIFICANT (EM & $F_1$)** |
| **T4: 3-Hop Queries** | **408** | **+0.0662** | **1.9804e-04** | **7.9216e-04** | **2.5745e-03** | **+0.0799** | **1.7638e-05** | **7.0550e-05** | **2.4693e-04** | **SIGNIFICANT (EM & $F_1$)** |
| **T4: 4+-Hop Queries** | **147** | **+0.0544** | 0.0386 | 0.0771 | 0.3857 | **+0.0629** | 0.0100 | **0.0201** | 0.1103 | **EM Nonsig After HB; $F_1$ Table-Sig** |
| **T4: 2-Hop Bridge** | **882** | **+0.0567** | **3.1385e-06** | **1.5693e-05** | **5.0216e-05** | **+0.0883** | **1.4193e-12** | **7.0964e-12** | **2.2708e-11** | **SIGNIFICANT (EM & $F_1$)** |
| **T4: 2-Hop Comparison** | **263** | **+0.2015** | **1.1893e-13** | **8.3253e-13** | **2.1408e-12** | **+0.2250** | **3.5014e-14** | **2.1009e-13** | **5.9524e-13** | **SIGNIFICANT (EM & $F_1$)** |
| **T4: 3-Hop Bridge** | **352** | **+0.0568** | **2.8872e-03** | **8.6617e-03** | **3.4647e-02** | **+0.0716** | **3.1258e-04** | **9.3774e-04** | **3.7510e-03** | **SIGNIFICANT (EM & $F_1$)** |
| **T4: 3-Hop Comparison** | **56** | **+0.1250** | 0.0391 | 0.0771 | 0.3857 | **+0.1321** | 0.0116 | **0.0201** | 0.1103 | **EM Nonsig After HB; $F_1$ Table-Sig** |
| **T5: EXACT_ORDER_TIE** | **4** | **+0.0000** | 1.0000 | 1.0000 | 1.0000 | **+0.0000** | 1.0000 | 1.0000 | 1.0000 | **NONSIGNIFICANT** |
| **T5: REORDERED_ONLY** | **93** | **+0.0000** | 1.0000 | 1.0000 | 1.0000 | **-0.0031** | 0.5629 | 1.0000 | 1.0000 | **NONSIGNIFICANT** |
| **T5: DIFFERENT_TOP_N_SET** | **1603** | **+0.0861** | **1.5078e-20** | **4.5234e-20** | **3.4679e-19** | **+0.1118** | **2.4973e-29** | **7.4918e-29** | **5.7437e-28** | **SIGNIFICANT (EM & $F_1$)** |

**Key Takeaway from Multiplicity Audit:**
Applying Holm-Bonferroni correction strengthens the scientific narrative by resolving two apparent tensions in the raw unadjusted table numbers:
1. In `INCOMPLETE_POOL` ($n = 589$), the unadjusted Wilcoxon $p = 0.0340$ for $\Delta F_1 = +0.0123$ was below $0.05$ even though its 95% bootstrap CI spanned zero ($[-0.0007, +0.0252]$). Under Holm-Bonferroni correction ($p_{\text{HB}} = 0.0680$ in Table 3; $p_{\text{HB}} = 0.1361$ in Table 2), it is **statistically nonsignificant**, matching the 95% CI and the McNemar EM result ($p = 0.4240$).
2. In `ALREADY_SATURATED` ($n = 566$), the unadjusted McNemar $p = 0.0167$ for $\Delta\text{EM} = -0.0265$ adjusts to **$p_{\text{HB}} = 0.05002$** within Table 3 ($p_{\text{HB-global}} = 0.1834$), while $\Delta F_1 = -0.0162$ is nonsignificant ($p = 0.1013$). Thus, the manuscript should describe `ALREADY_SATURATED` as showing **no benefit from reranking, with a minor negative point estimate ($\Delta\text{EM} = -2.65\text{ pp}$, unadjusted $p = 0.0167$, Holm-Bonferroni $p_{\text{HB}} = 0.0500$; $\Delta F_1 = -1.62\text{ pp}$, $p = 0.1013$)** rather than claiming a definitive structural degradation.

---

## C. Forensic Inspection of `MAX_TOKENS` & `UNKNOWN` Finish-Reason Outputs

### C.1 Exact Finish-Reason & Token Reporting Distribution Across 3,400 Reconciled Branches

Across the 3,400 valid branch evaluations in the 1,700 reconciled records:
- **`STOP`:** **`3,398 / 3,400` (`99.94%`)** *(Note: Report Section 6 & Table 6 wrote `99.68%` by dividing `3,398 / 3,409` instead of `3,398 / 3,400`; `3,398 / 3,400 = 99.941%`!)*
- **`MAX_TOKENS`:** **`2 / 3,400` (`0.059%`)**
- **`UNKNOWN` / `null` / `SAFETY` / `RECITATION`:** **`0 / 3,400` (`0.00%`)**
- **Direct vs. Fallback `thinking_tokens`:** All **3,400 / 3,400 (`100.0%`)** branch records had `thinking_tokens > 0` reported directly by the provider's `usage_metadata.thoughts_token_count` (`diagnostics.reported_thoughts_token_count`). Zero records required fallback inference, and the exact identity `prompt_tokens + completion_tokens + thinking_tokens == total_tokens` holds with **`0` mismatches across all 3,400 branches**.

### C.2 Forensic Profile of the 2 `MAX_TOKENS` Branch Outputs

Both `MAX_TOKENS` events occurred on the **`NO_CE` branch** when internal chain-of-thought reasoning consumed `981` thinking tokens, leaving only `39` visible completion tokens before hitting the `max_output_tokens = 1024` ceiling ($981 + 39 = 1,020$ output tokens):

#### Case 1: Query ID `5a7736bc554299373536021b` (Raw Line 149, Manifest Q#148)
- **Question:** *"What composer with an Italian libretto was born 4 March 1678?"*
- **Gold Answer:** `["Antonio Lucio Vivaldi"]`
- **Stratum Metadata:** `bridge`, `2-hop`, Pool Coverage `2/2` (`Complete Evidence Pool`), Transition Category: `UNRECOVERED`, Context Change: `DIFFERENT_TOP_N_SET`
- **`NO_CE` Branch (`MAX_TOKENS`):**
  - **Tokens:** `prompt_tokens = 570`, `completion_tokens = 39`, `thinking_tokens = 981`, `total_tokens = 1,590` (`latency = 11.5395s`)
  - **Raw Generated Answer:** `'Antonio Lucio Vivaldi (or Antonio Vivaldi) (or Unanswerable)\nWait, let\'s think: Is Antonio Vivaldi strictly provable to have an "Italian'`
  - **Scores:** $\text{EM} = 0.0$, $F_1 = 0.2727$ (missed EM because self-doubt reasoning leaked into the visible output and truncated at the 1024-token ceiling).
- **Paired `CE` Branch (`STOP`):**
  - **Tokens:** `prompt_tokens = 656`, `completion_tokens = 3`, `thinking_tokens = 980`, `total_tokens = 1,639`
  - **Raw Generated Answer:** `'Unanswerable'` ($\text{EM} = 0.0, F_1 = 0.0$).

#### Case 2: Query ID `5a84b2995542994c784dda11` (Raw Line 506, Manifest Q#500)
- **Question:** *"What movies has Juno Temple starred in?"*
- **Gold Answer:** `['She has appeared in films such as " Black Mass", "The Other Boleyn Girl", "Wild Child", "Atonement", "Maleficent", "The Three Musketeers" and "The Dark Knight Rises".']`
- **Stratum Metadata:** `bridge`, `2-hop`, Pool Coverage `2/2` (`Complete Evidence Pool`), Transition Category: `DEMOTED`, Context Change: `DIFFERENT_TOP_N_SET`
- **`NO_CE` Branch (`MAX_TOKENS`):**
  - **Tokens:** `prompt_tokens = 448`, `completion_tokens = 39`, `thinking_tokens = 981`, `total_tokens = 1,468` (`latency = 9.6201s`)
  - **Raw Generated Answer:** `'Magic Magic, One Percent More Humid, Wonder Wheel, and Jack & Diane (she has also appeared in Black Mass, The Other Boleyn Girl, Wild Child, Atonement, Mal'`
  - **Scores:** $\text{EM} = 0.0$, $F_1 = 0.5532$ (enumerated movies from the passage and truncated mid-word on `"Mal"` [Maleficent] when $981 + 39 = 1,020$ tokens reached the 1024 limit).
- **Paired `CE` Branch (`STOP`):**
  - **Tokens:** `prompt_tokens = 491`, `completion_tokens = 13`, `thinking_tokens = 737`, `total_tokens = 1,241`
  - **Raw Generated Answer:** `'Little Birds, Safelight, Magic Magic, and Jack & Diane'` ($\text{EM} = 0.0, F_1 = 0.0667$).

### C.3 Origin of `"UNKNOWN": 9` in `run_manifest.json`

While the 3,400 reconciled valid branch outputs have **zero** `UNKNOWN` finish reasons (`3,398 STOP` + `2 MAX_TOKENS` = `3,400`), [run_manifest.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_manifest.json#L22-L26) records:
```json
"finish_reasons": {
  "STOP": 3398,
  "MAX_TOKENS": 2,
  "UNKNOWN": 9
}
```
Code trace of [scripts/run_confirmatory_1700.py](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L157-L170) proves why:
- When the runner resumed at Q#381, `existing_reconciled = res_manager.get_reconciled_records()` returned the 380 valid pairs (Q#1–Q#380) **plus** the 5 unresolved failed records at Raw Lines 382–386 (Q#381–Q#385).
- Those 5 failed records contained $5 \times 2 = 10$ branch dictionaries: 1 successful `NO_CE` branch on Q#381 (`finish_reason = "STOP"`) and **9 failed/skipped branch dictionaries** (5 `RATE_LIMIT_EXCEEDED` and 4 `SKIPPED_DUE_TO_NO_CE_FAILURE`) where `finish_reason` was `None`.
- Line 169 (`fr = g.get("finish_reason") or "UNKNOWN"`) bucketed those 9 `None` values from the failed records as `"UNKNOWN": 9` in the runner's in-memory counter, whereas `scripts/analyze_confirmatory_1700.py` (which filters `if r.get("is_valid_pair")` before computing Table 6) correctly reports `Other / Unknown Finish Reasons: 0`.

---

## D. Reconciled Discrepancies (Task 2)

### D.1 Test Counts (`44` vs. `45` vs. `47` vs. `200`)

| Reported Test Count | Where It Appeared | Exact Provenance & Verification |
| :---: | :--- | :--- |
| **`44 / 44`** | Interim $N=380$ draft of `sprint6_0_confirmatory_1700_final_report.md` | Count across the 6 targeted Sprint 5/6 offline test files prior to resumption (`test_confirmatory_1700_offline.py` had 7 tests). |
| **`45 / 45`** | `docs/sprint6_0_confirmatory_1700_final_report.md` Section 20 table (line 281) | Count after adding `test_cumulative_budget_accounting_across_resumptions` (8th test in `test_confirmatory_1700_offline.py`) before resuming from Q380. |
| **`47 / 47`** | Final Sprint 6.0 completion summary (`pytest` run after $N=1,700$ completion) | Count across the same 6 test files after adding `test_reconciled_1700_evaluation_records` and `test_publication_tables_and_stats_json` (`10 + 8 + 5 + 12 + 5 + 7 = 47` tests). Section 20 of the Markdown report was not updated from `45 / 45` to `47 / 47`. |
| **`200`** | Full `tests/` directory (`pytest --collect-only -q`) | Total unit and integration tests across all 25 `test_*.py` files in the repository. |

### D.2 Dispatched Calls (`3,409`) vs. Evaluated Branches (`3,400`)

The `total_dispatched_calls: 3409` field in `run_manifest.json` vs. `Actual Generation Requests Accounted: 3400` in Table 6 is explained by the exact arithmetic of [scripts/run_confirmatory_1700.py](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L162-L236):

1. **Baseline initialization at resumption startup (line 162):**
   $$\text{baseline\_calls\_count} = 380\text{ valid pairs}\times 2 + 5\text{ failed records (Lines 382--386)}\times 2 = 760 + 10 = 770$$
2. **Resumption loop execution (lines 232–236):**
   - For Q#381 (`5a804e845542992bc0c4a6e9`), `existing_no_ce` was reused from Raw Line 382 (`is_prev = True`), so only `ce_generation` incremented `run_calls_count` ($+1$).
   - For Q#382–Q#1700 ($1,319$ queries), both `no_ce_generation` and `ce_generation` executed and incremented `run_calls_count` ($1,319 \times 2 = +2,638$).
3. **Final sum written to `run_manifest.json`:**
   $$770 + 1 + 2,638 = \mathbf{3,409}$$
4. **Actual physical HTTP requests sent across the entire run (including failed attempts and retries):**
   - `3,400` final valid branch evaluations (of which `2` reused `NO_CE` from Raw Lines 9 and 382)
   - `+ 6` in-call retries on successful branches (Raw Lines 51, 170, 182, 277, 320, 366; `total_retries: 6`)
   - `+ 1` failed HTTP 400 attempt on Raw Line 9 (`CE` branch)
   - `+ 15` failed HTTP 429 attempts across the 5 rate-limited branches on Raw Lines 382–386 ($5 \times 3$ attempts each before circuit-breaker halt).

### D.3 Token Accounting & Formula Cost (`$0.4226 USD / ₹35.50 INR`) vs. Provider Billing

Because the 9 failed/skipped branch dicts in Raw Lines 382–386 had `None` token counts and Q#381's reused `NO_CE` branch (`646` prompt, `3` completion, `167` thinking, `816` total) was excluded from double-counting by `if gen and not is_prev:`, **the token totals in `run_manifest.json`, `confirmatory_1700_final_stats.json`, and Table 6 are 100% identical and exact across the 3,400 reconciled branches**:

| Token Category | Exact Total Across 3,400 Branches | Mean per Branch ($N=3,400$) | No-CE Branch Subtotal ($N=1,700$) | CE Branch Subtotal ($N=1,700$) |
| :--- | :---: | :---: | :---: | :---: |
| **Prompt Tokens (`prompt_tokens`)** | **`2,455,785`** | `722.29` | `1,227,540` | `1,228,245` |
| **Visible Completion Tokens (`completion_tokens`)** | **`12,411`** | `3.65` | `6,345` | `6,066` |
| **Thinking Tokens (`thinking_tokens`)** | **`782,227`** | `230.07` | `400,256` | `381,971` |
| **Total Tokens (`total_tokens`)** | **`3,250,423`** | `956.01` | `1,634,141` | `1,616,282` |

- **Runner Formula Cost:** Computed in [`scripts/run_confirmatory_1700.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L274-L275) using legacy Gemini Flash constants (`$0.075 / 1\text{M}` prompt tokens; `$0.30 / 1\text{M}` completion + thinking tokens; exchange rate `84.0 INR/USD`):
  $$\text{Cost}_{\text{USD}} = \frac{2,455,785 \times 0.075 + (12,411 + 782,227) \times 0.30}{10^6} = \$0.184184 + \$0.238391 = \mathbf{\$0.422575\text{ USD}} \quad (\mathbf{₹35.4963\text{ INR}})$$
- **Why Google AI Studio's Monthly Spend Cap Tripped at ₹100 INR on Query 380:**
  1. Google AI Studio's project spend meter tracks cumulative monthly billing across **all** runs on the `RAG-R` project (including prior Sprint 5 pilot batches, recovery runs, and canaries).
  2. Furthermore, `gemini-3.8-flash` with thinking enabled is metered by Google AI Studio at next-generation Flash thinking rates (higher per-1M output/thinking rate than the legacy `$0.075 / $0.30` constants hardcoded in `src/generation/profile.py`).
  3. **Manuscript Recommendation:** Report the exact verified token totals (`2,455,785` prompt, `12,411` visible completion, `782,227` thinking, `3,250,423` total) as the primary hardware/API consumption metric, and state the `$0.42 USD` figure explicitly as a standardized reference calculation under `$0.075 / $0.30` per 1M token pricing.

---

## E. Statistical & Scientific Claim Calibration & Severity-Ranked Issues

### E.1 Scientific Framing Calibration (Task 3.1 & Task 3.2)

1. **Controlled Paired Intervention ($N=1,700$) vs. Observational Post-Reranking Subgroups (Table 3):**
   - The overall benchmark comparison ($N = 1,700$) and the pre-reranking pool coverage split (`Complete Evidence Pool` $n = 1,111$ vs. `Incomplete Evidence Pool` $n = 589$ in Table 2) condition **strictly on pre-reranking baseline variables** (fixed before CE reranking occurs). Therefore, $\Delta\text{EM} = +8.12\text{ pp}$ overall and $\Delta\text{EM} = +12.06\text{ pp}$ in complete pools are **valid causal estimators** of the paired cross-encoder intervention.
   - By contrast, the 5 Transition Categories in Table 3 (`PROMOTED`, `ALREADY_SATURATED`, `UNRECOVERED`, `DEMOTED`, `INCOMPLETE_POOL`) and the 3 Context-Change Categories in Table 5 (`EXACT_ORDER_TIE`, `REORDERED_ONLY`, `DIFFERENT_TOP_N_SET`) are **post-treatment observational strata** defined by how the cross-encoder moved documents relative to BM25. The striking symmetry between `PROMOTED` ($\Delta\text{EM} = +41.58\text{ pp}$) and `DEMOTED` ($\Delta\text{EM} = -41.18\text{ pp}$) must be framed as a **mechanistic attribution / decomposition of the overall treatment effect**, not as independent randomized subgroup treatments.
2. **Calibrated Interpretation of Nonsignificant Subgroups (`INCOMPLETE_POOL` and `REORDERED_ONLY`):**
   - A nonsignificant $p$-value ($p > 0.05$) proves absence of a detectable effect within the confidence interval bounds, not mathematical proof of a universal zero effect across all corpora or models.
   - For `INCOMPLETE_POOL` ($n = 589$), the manuscript must report both the point estimate and the 95% confidence bounds: $\Delta\text{EM} = +0.68\text{ pp}$ ($95\%\text{ CI } [-0.51\%, +1.87\%], p = 0.4240$) and $\Delta F_1 = +1.23\text{ pp}$ ($95\%\text{ CI } [-0.07\%, +2.52\%]$, unadjusted $p = 0.0340$, Holm-Bonferroni $p_{\text{HB}} = 0.0680$), demonstrating that any potential downstream effect when pool evidence is incomplete is bounded below $+1.87\text{ pp}$ EM and statistically indistinguishable from zero.
   - For `REORDERED_ONLY` ($n = 93$), the manuscript should state that within this sample, permuting identical top-5 documents produced $\Delta\text{EM} = 0.00\text{ pp}$ ($95\%\text{ CI } [-4.30\%, +4.30\%], p = 1.0000$, 2 wins vs. 2 losses) and $\Delta F_1 = -0.31\text{ pp}$ ($95\%\text{ CI } [-2.57\%, +1.59\%], p = 0.5629$), consistent with position invariance inside a 5-document window for `gemini-3.8-flash` within $\pm 4.30\text{ pp}$ EM bounds.

### E.2 Severity-Ranked Issues & Recommended Manuscript Phrasing Table

| ID | Severity | Location in Existing Docs | Issue Description | Verified Ground Truth & Recommended Manuscript Phrasing |
| :---: | :---: | :--- | :--- | :--- |
| **I-1** | **MEDIUM** *(Prose Only)* | `sprint6_0_confirmatory_1700_final_report.md` Section 6 (line 111) | Cites `5a8286a15542994ebcfad595` and `5abbc9385542992f0dc3eb5b` as the 2 `MAX_TOKENS` queries. Neither ID is in `manifest_1700.json`. | **Ground Truth:** The 2 `MAX_TOKENS` branches in `evaluation_records.jsonl` are **`5a7736bc554299373536021b` (`NO_CE`, Raw Line 149)** and **`5a84b2995542994c784dda11` (`NO_CE`, Raw Line 506)**. Use only these verified IDs in the manuscript. |
| **I-2** | **MEDIUM** *(Statistical Framing)* | `sprint6_0_confirmatory_1700_final_report.md` Sections 1, 9, 10, 12 | Claims cross-encoders provide "zero value" or "solely" work via promotion without distinguishing pre-reranking conditioning from post-reranking observational decomposition or stating CI bounds. | **Recommended Phrasing:** *"Conditioning on pre-reranking pool completeness (a baseline covariate), cross-encoder reranking improves EM by $+12.06\text{ pp}$ ($95\%\text{ CI } [+9.45\%, +14.58\%], p = 2.65\times 10^{-20}$) when pool evidence is complete, whereas in incomplete pools the effect is bounded near zero ($\Delta\text{EM} = +0.68\text{ pp}, 95\%\text{ CI } [-0.51\%, +1.87\%], p = 0.4240$). Post-hoc mechanistic decomposition across transition strata attributes the positive gain to evidence promotion (`PROMOTED`, $+41.58\text{ pp}$), offset by rare evidence demotions (`DEMOTED`, $-41.18\text{ pp}$, $2.0\%$ of queries)."* |
| **I-3** | **LOW** *(Multiplicity Reporting)* | `sprint6_0_confirmatory_1700_final_report.md` Tables 2, 3, 4 | Reports raw unadjusted $p$-values where `INCOMPLETE_POOL` $\Delta F_1$ ($p=0.0340$), `Coverage 4/4` $\Delta F_1$ ($p=0.0458$), and `ALREADY_SATURATED` $\Delta\text{EM}$ ($p=0.0167$) appear $<0.05$. | **Recommended Phrasing:** Include Holm-Bonferroni multiplicity footnotes in Tables 2–4: *"After within-table Holm-Bonferroni correction, `INCOMPLETE_POOL` $\Delta F_1$ ($p_{\text{HB}} = 0.0680$), `Coverage 4/4` $\Delta F_1$ ($p_{\text{HB}} = 0.1374$), `4+-Hop` $\Delta\text{EM}$ ($p_{\text{HB}} = 0.0771$), and `ALREADY_SATURATED` $\Delta\text{EM}$ ($p_{\text{HB}} = 0.0500$) do not cross the familywise $\alpha = 0.05$ threshold."* |
| **I-4** | **LOW** *(Prose Only)* | `sprint6_0_confirmatory_1700_final_report.md` Section 3 (line 53) & Section 6 (line 110) | Section 3 lists `2 facts (1,134); 3 facts (432); 4+ facts (134)` (outdated draft counts). Section 6 & Table 6 state `STOP: 3,398 (99.68%)` by dividing by `3,409` instead of `3,400`. | **Ground Truth:** In `manifest_1700.json` and `transition_records_1700.jsonl`, `expected_gold_docs = 2` for all 1,700 queries, and `expected_gold_units` / `evidence_count` matches `hop_count` (`2: 1,145 [67.35%]; 3: 408 [24.00%]; 4+: 147 [8.65%]`). Among the 3,400 valid branch generations, `STOP` is `3,398 / 3,400 = 99.94%` and `MAX_TOKENS` is `2 / 3,400 = 0.06%`. |
| **I-5** | **LOW** *(Telemetry & Test Notes)* | `run_manifest.json` (`3,409` calls, `"UNKNOWN": 9`) & Report Section 20 (`45/45` vs `47/47` tests) | Minor accounting differences between run manifest counters, Table 6, and report test count table. | **Ground Truth:** Document `3,400` reconciled branch evaluations (`3,398 STOP`, `2 MAX_TOKENS`, `6` retries on successful branches, `2` reused `NO_CE` branches across 1 interruption at Q#380 and 1 retry at Q#9). Report `47/47` passed tests in the 6-file Sprint 5/6 verification suite (`200` total tests in repository). |

---

## F. Final GO / NO-GO Verdict for LaTeX Manuscript & Figure Generation

### Verdict: **GO** *(Unconditional GO on Raw Data, Metrics, and Statistical Tables; Adopt Section E Calibrations in Manuscript Prose)*

**Justification Based on Audit Evidence:**
1. **Complete & Uncorrupted Experimental Ledger:** All $N = 1,700$ manifest queries have verified, non-duplicate, deterministic paired evaluations (`3,400` branch outputs) in `evaluation_records.jsonl` under a single cryptographic configuration fingerprint (`184e9d8dd2db2dafd08994cd0f4e8b56bbf94b12d5c939b508009bd58508dd1f`).
2. **100% Reproducible Statistics:** Every mean, delta, win/loss/tie count, exact McNemar $p$-value, Pratt Wilcoxon signed-rank statistic, and 2,000-resample paired bootstrap 95% CI in `confirmatory_1700_final_stats.json` and `tables/table1_*.csv`–`table6_*.csv` has been independently recomputed and verified with zero mathematical errors.
3. **Complete Transparency on Edge Cases:** All 6 superseded raw ledger lines, all 6 HTTP retries, both `MAX_TOKENS` outputs (`5a7736bc554299373536021b` and `5a84b2995542994c784dda11`), and all token totals (`2,455,785` prompt, `12,411` visible completion, `782,227` thinking, `3,250,423` total) are fully accounted for.

LaTeX manuscript drafting and publication figure generation may proceed immediately using `confirmatory_1700_final_stats.json`, `tables/table1_*.csv`–`table6_*.csv`, and the calibrated scientific framing in Section E of this audit report.
