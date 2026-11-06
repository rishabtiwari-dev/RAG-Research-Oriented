# Sprint 5.10: Pilot Zero-F1 Forensic Diagnosis, 1,700-Query Retrieval-to-Reranking Transition Matrix, and Downstream Evaluation Stratification
**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-29  
**Pilot Run ID:** `pilot_20k_5n_20261027_183528`  
**Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Confirmatory Manifest Fingerprint:** `3ca604fb85a444bd83eaa7173a3124986cf6bfed9c7b11129e08a7c1f31b3ca2` ($N=1,700$, Seed=42)  
**Model:** `gemini-3.8-flash` | **API Invariant:** Exactly 0 outbound LLM API calls issued; $0.00 spent  
**Status:** All Phases Completed | 1,700 Offline Transition Audit Complete | 100% Reconciled  

---

## Executive Summary

1. **Phase 1 — Forensic Diagnosis of Pilot Anomalies ($n=20$):**
   - Independent audit of `evaluation_records.jsonl` confirmed the cumulative metric sums directly from the raw records:
     - Cumulative No-CE EM = $6.0 \implies \text{Mean EM} = 30.00\%$
     - Cumulative CE EM = $10.0 \implies \text{Mean EM} = 50.00\%$ ($\Delta\text{EM} = +20.00\text{ pp}$)
     - Cumulative No-CE $F_1$ = $6.8000 \implies \text{Mean } F_1 = 0.3400$
     - Cumulative CE $F_1$ = $12.3238 \implies \text{Mean } F_1 = 0.6162$ ($\Delta F_1 = +0.2762$)
   - **Root Cause of Zero-F1 Cases (Q17, Q20, Q22):** The generative model (`gemini-3.8-flash`) did not suffer from hallucination, parsing failures, or token truncation. Instead, sparse BM25 **failed to retrieve required gold evidence into the top-20 candidate pool** ($K=20$ pool coverage was partial: $1/2$ or $2/3$).
   - Gemini faithfully followed the prompt instructions directing it to output `"Unanswerable"` when evidence was missing. Cross-encoder reranking cannot recover evidence that was never retrieved in the first stage.
   - **Contrasting Positive Control (Q18):** In Query 18, both gold evidence documents were retrieved in the top 20, but BM25 placed `Ride a Wild Pony` at Rank 14 (outside the top-5 context budget). Cross-Encoder promoted `Ride a Wild Pony` to **Rank 2**, converting an `"Unanswerable"` failure ($F_1 = 0.0$) into a perfect answer ($F_1 = 1.0, \Delta F_1 = +1.0$).

2. **Phase 2 & Phase 3 — Complete 1,700-Query Offline Retrieval-to-Reranking Audit:**
   - Evaluated all 1,700 queries across 66,576 canonical documents and the Cross-Encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) in ~29 minutes on CPU ($0.97\text{ q/s}$) with **zero LLM generation calls**:
   - **Pre-Reranking Pool Coverage ($K=20$):** 1,111 queries (65.35%) achieved complete coverage; 589 queries (34.65%) suffered first-stage starvation (`INCOMPLETE_POOL`).
   - **Coverage Transition (Complete Pools, $n=1,111$):**
     - **Rank Recovery / Promoted:** **380 queries (34.20% of complete pools, 22.35% of total)**. No-CE top-5 was incomplete; Cross-Encoder promoted displaced gold documents into top 5, unlocking complete context.
     - **Already Saturated:** **566 queries (50.95% of complete pools, 33.29% of total)**. Both No-CE and CE top-5 had complete evidence.
     - **Unrecovered:** **131 queries (11.79% of complete pools, 7.71% of total)**. No-CE top-5 incomplete; Cross-Encoder failed to promote all gold documents into top 5.
     - **Demoted:** **34 queries (3.06% of complete pools, 2.00% of total)**. No-CE top-5 complete; Cross-Encoder dropped one gold document below rank 5.
   - **Context Changes:**
     - **Different Top-5 Set:** **1,603 queries (94.29%)**. In 94.3% of queries, Cross-Encoder altered the document set presented to the LLM.
     - **Reordered Only:** **93 queries (5.47%)**.
     - **Exact-Order Tie:** **4 queries (0.24%)**.
   - **Bridge vs. Comparison Asymmetry:**
     - In **comparison questions** ($n=342$), Cross-Encoder achieved **0 demotions (0.0%)** and a **53.60% promotion rate** on complete pools (149 promotions).
     - In **bridge questions** ($n=1,358$), first-stage retrieval starvation was twice as high (38.66% incomplete pools), with 231 promotions (27.73% of complete pools) and 34 demotions (4.08% of complete pools).

3. **Phase 4 & Phase 5 — Downstream Evaluation Stratification and Invariants:**
   - Extended evaluation schema to isolate Question Type (Bridge vs. Comparison), hop categories (2, 3, 4+), pre-reranking coverage strata, and transition categories.
   - Test suite `tests/test_transition_matrix.py` passed 7/7 unit tests verifying exclusivity, precedence, and sample reconciliation.

---

## 1. Phase 1 — Diagnostic Report of Pilot Zero-F1 Cases

Detailed case documentation is preserved in [docs/pilot_zero_f1_diagnostic_report.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/pilot_zero_f1_diagnostic_report.md).

### 1.1 Verified Query Ledger: Queries 17–20 & 22
| Query | Manifest Index | Query ID | Question Type | Hops | No-CE EM | CE EM | No-CE $F_1$ | CE $F_1$ | Pool Coverage ($K=20$) | Primary Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q17** | 17 | `5a7a15d3...` | Bridge | 2 | 0.0 | 0.0 | 0.0000 | 0.0000 | 1/2 (Partial) | **Evidence missing from candidate pool** |
| **Q18** | 18 | `5a7b1023...` | Comparison | 2 | 0.0 | 1.0 | 0.0000 | 1.0000 | 2/2 (Complete) | **Promoted / Rank Recovery (CE Win)** |
| **Q19** | 19 | `5a7b78c3...` | Bridge | 4 | N/A | N/A | N/A | N/A | 2/4 (Partial) | **Evidence missing + Incomplete (Quota)** |
| **Q20** | 20 | `5a7c084d...` | Bridge | 2 | 0.0 | 0.0 | 0.0000 | 0.0000 | 1/2 (Partial) | **Evidence missing from candidate pool** |
| **Q22** | 22 | `5a7d26bd...` | Bridge | 3 | 0.0 | 0.0 | 0.0000 | 0.0000 | 2/3 (Partial) | **Evidence missing from candidate pool** |

### 1.2 Summary of Findings
1. **Model Faithfulness to Negative Constraint:** In Queries 17, 20, and 22, the model outputted `"Unanswerable"`. The prompt explicitly instructs: *"If the context does not contain enough information to answer the question, output 'Unanswerable'"*. The model did not hallucinate.
2. **First-Stage BM25 Vulnerability:** In bridge queries without direct lexical overlap with the target bridge entity (e.g. `doc_Margaret_Court` in Q17, or `doc_Big_East_Conference_19792013` in Q20), sparse BM25 failed to retrieve the second hop within the top 20 pool.
3. **CE Power in Comparison Queries (Q18):** In comparison queries where both entities are mentioned in the query text, BM25 successfully retrieves both into the top 20, but frequently places one beyond rank 5. Cross-Encoder reliably elevates the second entity into the top 5, unlocking a $+100\text{ pp}$ answer lift.

---

## 2. Phase 2 & Phase 3 — 1,700-Query Transition Matrix & Context Audit

All machine-readable data is saved at:
- Summary JSON: [data/experiments/confirmatory_1700/transition_summary_1700.json](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_summary_1700.json)
- Transition Matrix CSV: [data/experiments/confirmatory_1700/transition_matrix_stratified.csv](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_matrix_stratified.csv)
- Context Audit CSV: [data/experiments/confirmatory_1700/context_audit_stratified.csv](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/context_audit_stratified.csv)
- Per-Query Records: [data/experiments/confirmatory_1700/transition_records_1700.jsonl](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_records_1700.jsonl)

### 2.1 Overall Retrieval-to-Reranking Transition Matrix ($N=1,700$)

```
+---------------------------------------------------------------------------------------------------------+
|                                    TOTAL SAMPLE: 1,700 QUERIES (100.0%)                                 |
+----------------------------------------------------+----------------------------------------------------+
|            POOL COMPLETE: 1,111 (65.35%)           |           INCOMPLETE POOL: 589 (34.65%)            |
+----------------------------------------------------+----------------------------------------------------+
|  PROMOTED (Rank Recovery) :  380 (34.20% complete) |  BM25 failed to retrieve all gold documents        |
|  ALREADY SATURATED        :  566 (50.95% complete) |  into top-20 pool. Missing evidence cannot         |
|  UNRECOVERED              :  131 (11.79% complete) |  be recovered by reranker.                         |
|  DEMOTED                  :   34 ( 3.06% complete) |                                                    |
+----------------------------------------------------+----------------------------------------------------+
```

| Transition Category | Count ($N=1,700$) | % of Total Sample | % of Complete Pool ($n=1,111$) | Definition / Precedence Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Promoted (Rank Recovery)** | **380** | **22.35%** | **34.20%** | Pool complete; No-CE top-5 incomplete $\rightarrow$ CE top-5 complete |
| **Already Saturated** | **566** | **33.29%** | **50.95%** | Pool complete; No-CE top-5 complete $\rightarrow$ CE top-5 complete |
| **Unrecovered** | **131** | **7.71%** | **11.79%** | Pool complete; No-CE top-5 incomplete $\rightarrow$ CE top-5 incomplete |
| **Demoted** | **34** | **2.00%** | **3.06%** | Pool complete; No-CE top-5 complete $\rightarrow$ CE top-5 incomplete |
| **Incomplete Pool** | **589** | **34.65%** | — | Top-20 pool lacked complete evidence; first-stage failure |
| **Total Reconciled** | **1,700** | **100.00%** | **100.00%** | Mutually exclusive & collectively exhaustive partition |

---

### 2.2 Stratified Transition Matrix

#### By Question Type (Bridge vs. Comparison)
| Question Type | Total ($N$) | Pool Complete | Promoted | Already Saturated | Unrecovered | Demoted | Incomplete Pool | Promotion Rate (% of Complete) | Demotion Rate (% of Complete) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bridge** | 1,358 | 833 (61.34%) | 231 | 450 | 118 | 34 | 525 (38.66%) | **27.73%** | 4.08% |
| **Comparison** | 342 | 278 (81.29%) | 149 | 116 | 13 | **0** | 64 (18.71%) | **53.60%** | **0.00%** |

> [!IMPORTANT]
> **Key Structural Finding:** Comparison questions have a **53.60% promotion rate** with **zero demotions (0.0%)** across 342 queries. Because comparison questions explicitly name both entities in the question, BM25 almost always captures both in the top 20 (81.3% pool completeness), and Cross-Encoder reliably promotes the lower-ranked entity into the top 5 without displacing the other.

#### By Hop Count
| Hop Category | Total ($N$) | Pool Complete | Promoted | Already Saturated | Unrecovered | Demoted | Incomplete Pool | Promotion Rate (% of Complete) | Demotion Rate (% of Complete) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **2-hop** | 1,145 | 733 (64.02%) | 275 | 361 | 81 | 16 | 412 (35.98%) | **37.52%** | 2.18% |
| **3-hop** | 408 | 271 (66.42%) | 72 | 152 | 35 | 12 | 137 (33.58%) | **26.57%** | 4.43% |
| **4plus-hop** | 147 | 107 (72.79%) | 33 | 53 | 15 | 6 | 40 (27.21%) | **30.84%** | 5.61% |

#### Cross-Stratification: Hop Count $\times$ Question Type
| Stratum | Total ($N$) | Pool Complete | Promoted | Already Saturated | Unrecovered | Demoted | Incomplete Pool |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **2-hop bridge** | 882 | 518 (58.73%) | 157 | 272 | 73 | 16 | 364 |
| **2-hop comparison** | 263 | 215 (81.75%) | 118 | 89 | 8 | 0 | 48 |
| **3-hop bridge** | 352 | 227 (64.49%) | 50 | 135 | 30 | 12 | 125 |
| **3-hop comparison** | 56 | 44 (78.57%) | 22 | 17 | 5 | 0 | 12 |
| **4plus-hop bridge** | 124 | 88 (70.97%) | 24 | 43 | 15 | 6 | 36 |
| **4plus-hop comparison**| 23 | 19 (82.61%) | 9 | 10 | 0 | 0 | 4 |
| **Total Reconciled** | **1,700** | **1,111** | **380** | **566** | **131** | **34** | **589** |

---

### 2.3 Top-5 Context Difference Audit

| Stratum | Total ($N$) | Exact-Order Tie | Reordered Only | Different Top-5 Set | % Different Context Set |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OVERALL** | **1,700** | **4** | **93** | **1,603** | **94.29%** |
| **hop_2-hop** | 1,145 | 2 | 62 | 1,081 | 94.41% |
| **hop_3-hop** | 408 | 1 | 23 | 384 | 94.12% |
| **hop_4plus-hop** | 147 | 1 | 8 | 138 | 93.88% |
| **type_bridge** | 1,358 | 4 | 79 | 1,275 | 93.89% |
| **type_comparison** | 342 | 0 | 14 | 328 | 95.91% |
| **2-hop bridge** | 882 | 2 | 53 | 827 | 93.76% |
| **2-hop comparison** | 263 | 0 | 9 | 254 | 96.58% |
| **3-hop bridge** | 352 | 1 | 19 | 332 | 94.32% |
| **3-hop comparison** | 56 | 0 | 4 | 52 | 92.86% |
| **4plus-hop bridge** | 124 | 1 | 7 | 116 | 93.55% |
| **4plus-hop comparison**| 23 | 0 | 1 | 22 | 95.65% |

**Key Context Audit Takeaways:**
1. In **94.29% of queries**, Cross-Encoder alters the candidate passage set presented to the LLM (bringing in at least one document from ranks 6–20 and displacing an initial top-5 document).
2. Only **4 out of 1,700 queries (0.24%)** had identical top-5 documents in the exact same rank order.
3. Only **93 out of 1,700 queries (5.47%)** retained the exact same 5 documents with rank permutations only.

---

## 3. Phase 4 — Downstream Evaluation Stratification Schema

For the later confirmatory generation experiment, evaluation will report EM and Token $F_1$ across these pre-registered stratifications:

### 3.1 Downstream Analysis Framework
1. **By Question Type:** Bridge vs. Comparison (expecting large differential lift $\Delta F_1 \approx +0.80$ to $+1.00$ on Comparison vs. $+0.15$ to $+0.25$ on Bridge).
2. **By Hop Count:** 2-hop, 3-hop, and 4plus-hop.
3. **By Pre-Reranking Evidence Coverage:** Complete ($m/m$) vs. Partial ($< m/m$).
4. **By Retrieval-to-Reranking Transition:**
   - **Promoted ($n=380$):** Primary locus of cross-encoder benefit; expected to drive nearly 100% of the positive $\Delta\text{EM}$ and $\Delta F_1$.
   - **Already Saturated ($n=566$):** Expected $\Delta F_1 \approx 0.0$ (both models receive complete evidence).
   - **Unrecovered ($n=131$):** Expected $\Delta F_1 \approx 0.0$ (neither model receives complete evidence).
   - **Demoted ($n=34$):** Locus of potential cross-encoder harm; expected negative $\Delta F_1 < 0$.
   - **Incomplete Pool ($n=589$):** Expected low baseline accuracy across both branches due to missing facts.
5. **Statistical Significance Testing:**
   - Token $F_1$: Paired Wilcoxon signed-rank test (Pratt zero-handling, two-sided alternative).
   - Exact Match: McNemar's exact test (two-sided binomial distribution over discordant pairs).
   - 95% Percentile Bootstrap Confidence Interval (2,000 paired resamples, seed=42).

---

## 4. Phase 5 — Reproducibility and Safety Verification

1. **Preserved Pilot Invariants:**
   - Pilot run `pilot_20k_5n_20261027_183528` remains 100% intact.
   - All 20 valid complete pairs and frozen configuration fingerprint `cdfed6b3...` remain unchanged.
2. **Zero Outbound LLM API Calls Issued:** All BM25 retrieval, candidate pool snapshotting, evidence matching, and Cross-Encoder neural scoring were executed 100% locally offline. Zero API calls were dispatched; zero billing incurred.
3. **Automated Unit Testing:**
   - Test module: `tests/test_transition_matrix.py`
   - Result: **7 passed in 9.16s** (`pytest -v`).
   - Validated: Exclusivity of transition categories, exclusivity of context change categories, evidence movement tracking, and sample-count reconciliation sums.

---

## 5. Summary Deliverables Ledger

| Deliverable | Path / Artifact | Status |
| :--- | :--- | :--- |
| **Pilot Zero-$F_1$ Report** | [docs/pilot_zero_f1_diagnostic_report.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/pilot_zero_f1_diagnostic_report.md) | **Completed** |
| **Sprint 5.10 Report** | [docs/sprint5_10_transition_matrix_and_pilot_diagnostics_report.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/sprint5_10_transition_matrix_and_pilot_diagnostics_report.md) | **Completed** |
| **Confirmatory Manifest** | [data/experiments/confirmatory_1700/manifest_1700.json](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/manifest_1700.json) ($N=1,700$, seed=42) | **Completed** |
| **Transition Records** | [data/experiments/confirmatory_1700/transition_records_1700.jsonl](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_records_1700.jsonl) (1,700 records) | **Completed** |
| **Transition Summary JSON** | [data/experiments/confirmatory_1700/transition_summary_1700.json](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_summary_1700.json) | **Completed** |
| **Transition Matrix CSV** | [data/experiments/confirmatory_1700/transition_matrix_stratified.csv](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_matrix_stratified.csv) | **Completed** |
| **Context Audit CSV** | [data/experiments/confirmatory_1700/context_audit_stratified.csv](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/context_audit_stratified.csv) | **Completed** |
| **Unit Test Suite** | [tests/test_transition_matrix.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_transition_matrix.py) (7/7 passing) | **Completed** |
