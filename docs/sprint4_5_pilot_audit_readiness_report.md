# Sprint 4.5 — Pilot Results Audit & Experiment Execution Readiness Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Auditor:** Senior ML Research Engineer, Experimental-Methodology Auditor & Reproducibility Specialist  
**Date:** 2026-10-14  
**Status:** AUDIT COMPLETE — DECISION: **NO-GO FOR FULL EXPERIMENT (BLOCKED ON GENERATION BACKEND QUOTA & RESUMPTION CHECKPOINTING)**  

---

## 1. Executive Summary

This forensic audit evaluates the experimental readiness of the RAG research pipeline following Sprints 4.1–4.4. The investigation audited repository implementation, execution logs, frozen dataset substrates, model artifacts, and saved pilot outputs across both live API and offline execution modes.

### 1.1 Core Audit Findings
1. **Pipeline Architecture & Invariant Enforcement (`VERIFIED`):** The core pipeline logic—first-stage retrieval, exact sentence-containment evidence matching, candidate pool snapshotting ($K=20$), neural Cross-Encoder scoring, and paired context selection ($N=5$)—strictly adheres to research contracts. Source-pool immutability, SHA-256 fingerprint preservation, and Class A anti-leakage sanitization are 100% verified.
2. **Cross-Encoder Neural Reranking Feasibility (`VERIFIED`):** Real-model inference using `cross-encoder/ms-marco-MiniLM-L-6-v2` runs stably on CPU (0.199s – 0.294s per 20-candidate pool). Scores are strictly finite numeric floats in $[-11.24, +8.76]$. Tie-breaking is deterministic.
3. **Observational Selection Shifting & Evidence Rescue (`VERIFIED`):** Independent recomputation on the 100-question pilot confirmed that the Cross-Encoder altered final context selection in **96.0%** of queries (mean Jaccard overlap = 0.461). It promoted an average of **1.99 candidates per query** from initial retrieval ranks 6–20 into the top 5, increasing mean selected gold evidence units from **1.630 to 1.980** (+21.5% evidence enrichment; 31 queries improved, 66 tied, 3 degraded).
4. **Live Generation Quota Blocker (`CRITICAL DEFECT / BLOCKED`):** While initial live smoke tests with `gemini-2.5-flash` succeeded (3/3 valid pairs, EM=0.3333, F1=0.3333), expanding the workload triggered HTTP 429 `RESOURCE_EXHAUSTED` due to the Google Cloud project's free-tier limit (**20 requests per day per project**). At this rate, the full 7,404-question experiment (requiring 14,808 calls) would take **740 days** and cannot run.
5. **Execution Separation Audit (`VERIFIED`):** The reported 100 valid pairs in `pilot_run_100q_offline` were confirmed to be produced by an offline mock generator (`lambda prompt, cfg: "Yes"`) paired with **real retrieval and real neural cross-encoder scoring**. The resulting answer accuracy metrics (EM=0.0700, F1=0.0700) are purely synthetic matching artifacts and **do not** reflect live model reasoning.
6. **Execution Readiness Verdict (`NO-GO`):** Although the retrieval, reranking, and selection layers are experiment-ready, the generation backend and execution harness are **not ready** for the full 7,404-question evaluation until the quota blocker is resolved and robust query-level checkpoint/resumption is implemented.

---

## 2. Phase A: Repository & Artifact Inventory

Every artifact generated during Sprints 4.1–4.4 was inventoried and verified on disk:

| Artifact Path | Existence | Type / Provenance | Size | SHA-256 Checksum (Truncated) | Verification Status |
|---|---|---|---|---|---|
| `data/pilot/pilot_manifest.json` | Present | Sampled from `population.jsonl` (seed 42) | 39.5 KB | `086f5ce4d99ef7fd...` | `VERIFIED` |
| `data/pilot/runs/smoke_test_3q/evaluation_records.jsonl` | Present | Live Gemini 2.5 Flash execution (3 queries) | 54.6 KB | `cb4d09215126cc03...` | `VERIFIED` |
| `data/pilot/runs/smoke_test_3q/aggregate_summary.json` | Present | Aggregation of 3 live queries | 2.19 KB | `f6acf5d396363495...` | `VERIFIED` |
| `data/pilot/runs/smoke_test_3q/distribution_audit.json` | Present | Track A/B distribution on 3 live queries | 521 B | `7f26c2f6cf3c8d42...` | `VERIFIED` |
| `data/pilot/runs/pilot_run_100q/evaluation_records.jsonl` | Present | Live run aborted on quota limit (3 records) | 27.4 KB | `0d1ec8ba4f50965e...` | `VERIFIED` |
| `data/pilot/runs/pilot_run_100q_offline/evaluation_records.jsonl` | Present | Offline generator run (100 records) | 1.81 MB | `d6086f691653ff94...` | `VERIFIED` |
| `data/pilot/runs/pilot_run_100q_offline/aggregate_summary.json` | Present | Summary of 100-query run | 2.59 KB | `82b43b35520e1762...` | `VERIFIED` |
| `data/pilot/runs/pilot_run_100q_offline/distribution_audit.json` | Present | Track A/B distribution on 100 queries | 595 B | `11dcf2a82fa7e56b...` | `VERIFIED` |
| `data/pilot/runs/pilot_run_100q_offline/pools/` | Present | 100 CandidatePool snapshot files | ~2.4 MB | 100 distinct hashes | `VERIFIED` |
| `scripts/create_pilot_manifest.py` | Present | Deterministic stratified sampler | 4.3 KB | `71b782c5a2988185...` | `VERIFIED` |
| `scripts/run_paired_pilot.py` | Present | End-to-end paired pipeline runner | 14.8 KB | `ce3b680c6552bb4a...` | `VERIFIED` |
| `docs/sprint4_4_feasibility_pilot_report.md` | Present | Feasibility pilot report | 14.2 KB | `a9dc910ee2a90fb3...` | `VERIFIED` |

---

## 3. Phase B: Separation of Live and Offline Evidence

A central requirement of this audit is disentangling live model inference from offline synthetic testing.

### 3.1 Execution Matrix by Run

| Run Identifier | Queries Attempted | Valid Pairs | Failed Pairs | First-Stage Retriever | Cross-Encoder Scorer | Generation Backend | Evaluated Answers | Evidence Status |
|---|---|---|---|---|---|---|---|---|
| `unit_tests` | 77 | 77 | 0 | Mock / Injected | Mock / Scorer | Injected Mock Callable | Synthetic strings | `VERIFIED (Offline Unit Test)` |
| `test_real_model` | 1 pool | 1 | 0 | Fixture Pool | **Real MiniLM Weights** | None (Reranker only) | None | `VERIFIED (Real Model Scoring)` |
| `single_smoke` | 1 query | 1 | 0 | Fixture Pool | None (Selection only) | **Live Gemini 2.5 Flash** | Live API text ("Yes") | `VERIFIED (Live Generation)` |
| `smoke_test_3q` | 3 queries | 3 | 0 | Real BM25 (66k docs) | **Real MiniLM Weights** | **Live Gemini 2.5 Flash** | Live API completions | `VERIFIED (Live End-to-End)` |
| `pilot_run_100q` | 3 queries | 1 | 2 | Real BM25 (66k docs) | **Real MiniLM Weights** | **Live Gemini 2.5 Flash** | 1 live success, 2 HTTP 429 fails | `VERIFIED (Aborted on Quota)` |
| `pilot_run_100q_offline`| 100 queries | 100 | 0 | Real BM25 (66k docs) | **Real MiniLM Weights** | **Offline Mock ("Yes")** | Synthetic fixed string | `VERIFIED (Real Rerank / Mock Gen)` |

### 3.2 Forensic Distinction Analysis
- **What was REAL in `pilot_run_100q_offline`:**
  - Candidate retrieval: Real BM25 ranking across the 66,576 canonical HotpotQA corpus documents.
  - Candidate pool formation: Real $K=20$ pool construction with real document IDs, texts, and retrieval ranks.
  - Pre-reranking evidence coverage: Exact containment matching against frozen `required_evidence.jsonl`.
  - Distribution metrics: Real calculation of Track A tertiles and Track B spans from actual BM25 ranks.
  - Cross-Encoder reranking: Real inference scoring of 2,000 candidate-query pairs using PyTorch with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  - Context selection: Real execution of `NoCESelectionPolicy` and `CESelectionPolicy` ($N=5$).
- **What was MOCK in `pilot_run_100q_offline`:**
  - Downstream generation: The LLM was bypassed using an injected `fake_generator` (`lambda prompt, cfg: "Yes"`).
  - Downstream answer accuracy: Evaluated EM (0.0700) and F1 (0.0700) reflect only whether the gold answer happened to be `"yes"` (matching comparison queries).
- **Audit Mandate:** Research documentation must **never** cite the 100-query offline run as evidence of downstream answer accuracy or LLM generation quality. It validates retrieval, reranking, and selection dynamics only.

---

## 4. Phase C: Reproduction of Reported Pilot Findings

All numerical claims reported in Sprint 4.4 were recalculated directly from the raw artifact records on disk (`data/pilot/runs/pilot_run_100q_offline/evaluation_records.jsonl` and candidate pool files):

### 4.1 Population, Stratification, and Pool Integrity

| Claimed Attribute | Stated in Report | Independently Recomputed | Match Status |
|---|---|---|---|
| Manifest Question Count | 100 | 100 | `VERIFIED` |
| Distinct Eligible Questions | 100 | 100 (100% distinct, 100% eligible) | `VERIFIED` |
| Records Match Manifest QIDs | True | True (`record_qids == manifest_qids`) | `VERIFIED` |
| Requested Candidate Depth $K$ | 20 | 20 (100/100 records) | `VERIFIED` |
| Achieved Candidate Depth $K$ | 20 | 20 (100/100 records, 0 starved pools) | `VERIFIED` |
| Selected Context Budget $N$ | 5 | 5 (100/100 records) | `VERIFIED` |
| Source Pool Files on Disk | 100 | 100 (100% present, valid headers) | `VERIFIED` |
| Source Pool ID Match | True | True (`header.pool_id == record.source_pool_id`) | `VERIFIED` |
| Source Pool Hash Match | True | True (`header.content_hash == record.source_pool_hash`) | `VERIFIED` |

### 4.2 Cross-Encoder Selection & Evidence Enrichment Dynamics

| Metric | Stated in Report | Independently Recomputed | Formula / Denominator | Match Status |
|---|---|---|---|---|
| Queries with Altered Context | 96 / 100 (96.0%) | **96 / 100 (96.0%)** | $\sum [C_{\text{NoCE}} \neq C_{\text{CE}}] / 100$ | `VERIFIED` |
| Mean Jaccard Context Overlap | 0.461 | **0.4610** | $\frac{1}{100} \sum \frac{\|C_{\text{NoCE}} \cap C_{\text{CE}}\|}{\|C_{\text{NoCE}} \cup C_{\text{CE}}\|}$ | `VERIFIED` |
| Candidates Promoted from Ranks 6–20 | 199 | **199** | Total ranks $r > 5$ in CE selections | `VERIFIED` |
| Mean Promoted Candidates per Query | 1.99 | **1.9900** | $199 / 100$ context slots | `VERIFIED` |
| Mean No-CE Selected Evidence Units | 1.630 | **1.6300** | $\frac{1}{100} \sum \text{MatchedEvidence}_{\text{NoCE}}$ | `VERIFIED` |
| Mean CE Selected Evidence Units | 1.980 | **1.9800** | $\frac{1}{100} \sum \text{MatchedEvidence}_{\text{CE}}$ | `VERIFIED` |
| Evidence Coverage: Improved | 31 / 100 (31.0%) | **31 / 100 (31.0%)** | $\text{Matched}_{\text{CE}} > \text{Matched}_{\text{NoCE}}$ | `VERIFIED` |
| Evidence Coverage: Tied | 66 / 100 (66.0%) | **66 / 100 (66.0%)** | $\text{Matched}_{\text{CE}} = \text{Matched}_{\text{NoCE}}$ | `VERIFIED` |
| Evidence Coverage: Degraded | 3 / 100 (3.0%) | **3 / 100 (3.0%)** | $\text{Matched}_{\text{CE}} < \text{Matched}_{\text{NoCE}}$ | `VERIFIED` |

### 4.3 Distribution Feasibility Reproduction

| Distribution Metric | Stated in Report | Independently Recomputed | Denominator / Basis | Match Status |
|---|---|---|---|---|
| Track A: Head Tertile (Ranks 1–7) | 144 | **144 (82.3%)** | 175 tertile-placed units | `VERIFIED` |
| Track A: Mid Tertile (Ranks 8–14) | 26 | **26 (14.9%)** | 175 tertile-placed units | `VERIFIED` |
| Track A: Tail Tertile (Ranks 15–20) | 5 | **5 (2.9%)** | 175 tertile-placed units | `VERIFIED` |
| Track A Total Matched Units | 175 | **175** | $144 + 26 + 5$ | `VERIFIED` |
| Track B: Defined Count / Rate | 73 (73.0%) | **73 (73.0%)** | 100 queries | `VERIFIED` |
| Track B: Undefined Count / Rate | 27 (27.0%) | **27 (27.0%)** | 100 queries | `VERIFIED` |
| Track B Undefined Reason Breakdown | 100% `SINGLE_EVIDENCE` | **27 / 27 (100%)** | Queries with $k=1$ matched unit | `VERIFIED` |
| Track B Mean Span (Defined only) | 4.93 | **4.9315** | 73 defined queries | `VERIFIED` |
| Track B Min / Max Span | 1 / 17 | **1 / 17** | Ranks in defined queries | `VERIFIED` |

**Verification Outcome:** Every reported statistic in the Sprint 4.4 report is mathematically reproduced from the raw data files with zero discrepancy.

---

## 5. Phase D: Generation Provider & Quota Audit

### 5.1 Root-Cause Analysis of Provider Failure
Inspection of `task-2029.log` and the records in `data/pilot/runs/pilot_run_100q/evaluation_records.jsonl` establishes the exact failure sequence:
1. **Query 0 (`5a714b645542994082a3e78b`):** Both No-CE and CE generation calls completed successfully via Google GenAI SDK (2 successful completions, answer `"Unanswerable"`, latency 7.07s).
2. **Query 1 (`5a731a635542994cef4bc458`):** No-CE generation call failed with HTTP 429:
   ```json
   {
     "error": {
       "code": 429,
       "message": "Resource has been exhausted (e.g. check quota).",
       "status": "RESOURCE_EXHAUSTED",
       "details": [
         {
           "@type": "type.googleapis.com/google.rpc.QuotaFailure",
           "violations": [
             {
               "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
               "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
               "quotaDimensions": {"location": "global", "model": "gemini-2.5-flash"},
               "quotaValue": "20"
             }
           ]
         },
         {
           "@type": "type.googleapis.com/google.rpc.RetryInfo",
           "retryDelay": "14172s"
         }
       ]
     }
   }
   ```
3. **Retry Behavior:** `GeminiGenerator._call_api` executed 3 retries (1s, 2s, 4s). Each retry failed identically with `RESOURCE_EXHAUSTED`.
4. **Failure Accounting:** `PairedEvaluator` caught the exception and correctly marked Query 1 as `is_valid_pair=False`, `status="GENERATION_ERROR"`.
5. **Query 2 (`5a732aa055429901807daf9f`):** Failed identically after 3 retries.
6. **Task Cancellation:** The operator killed the background task at Query 3 to prevent wasting calls against a 4-hour quota lock.

### 5.2 Technical & Operational Assessment

| Dimension | Current Implementation | Audit Finding & Risk |
|---|---|---|
| **Project Tier** | Free Tier (`gemini-2.5-flash`) | Hard cap of **20 requests per day per project**. Completely inadequate for research scale. |
| **Retry Strategy** | Fixed exponential backoff (1s, 2s, 4s) | **Defect:** Retries on `RESOURCE_EXHAUSTED` with 4-hour delay are futile and generate useless error traffic. |
| **Resumption Capability** | Manual `--offset` flag | **Defect:** Runner lacks automatic checkpointing. It does not inspect existing records to resume from uncompleted queries. |
| **Pair Invariant on Failure** | `is_valid_pair = False` | **Verified Safe:** When No-CE fails, CE is either aborted or pair is marked invalid. Incomplete pairs never enter metrics. |
| **Duplicate Billing Risk** | Low (Google does not bill 429s) | Safe under 429; however, un-idempotent retries on timeouts could cause duplicate billing on paid tiers. |

### 5.3 Workload Feasibility Comparison

| Workload Scope | Query Count | Generation Calls Required | Free Tier (20 RPD) | Standard Tier (1,000 RPM) | Local Model (vLLM / Ollama) |
|---|---|---|---|---|---|
| Small Pilot | 100 | 200 | **INFEASIBLE** (10 days) | **FEASIBLE** (~$0.02, ~7.5 mins) | **FEASIBLE** ($0.00, ~5 mins GPU) |
| Full Experiment | 7,404 | 14,808 | **INFEASIBLE** (740 days) | **FEASIBLE** (~$1.48, ~2.5 hrs) | **FEASIBLE** ($0.00, ~4 hrs GPU) |

---

## 6. Phase E: Experimental Validity & Statistical Readiness

### 6.1 Pairing Structure & Primary Estimand
The research design evaluates the paired treatment effect of Cross-Encoder reranking versus first-stage No-CE retrieval over identical candidate pools:
$$\tau_{\text{EM}} = \mathbb{E}[\Delta \text{EM}_q] = \mathbb{E}[\text{EM}_{q, \text{CE}} - \text{EM}_{q, \text{NoCE}}]$$
$$\tau_{\text{F1}} = \mathbb{E}[\Delta \text{F1}_q] = \mathbb{E}[\text{F1}_{q, \text{CE}} - \text{F1}_{q, \text{NoCE}}]$$

### 6.2 Methodological Risks & Statistical Requirements
1. **Treatment of Paired Binary Data (Exact Match):**
   - Exact Match is binary $\{0, 1\}$. Independent two-sample t-tests or z-tests of proportions are **statistically invalid** because the samples are paired on the same query and candidate pool.
   - **Required Method:** **McNemar's test** on the $2 \times 2$ contingency table of discordant pairs:
     - $b$: queries where $\text{NoCE} = 0$ and $\text{CE} = 1$ (CE wins)
     - $c$: queries where $\text{NoCE} = 1$ and $\text{CE} = 0$ (No-CE wins)
     - Test statistic: $\chi^2 = \frac{(b - c)^2}{b + c}$ (or exact binomial test when $b + c < 25$).
2. **Treatment of Paired Continuous Data (Token F1):**
   - Token F1 is bounded in $[0.0, 1.0]$. The difference distribution $\Delta \text{F1}$ is non-normal and heavily peaked at 0.
   - **Required Method:** **Wilcoxon signed-rank test** on non-zero paired differences, accompanied by **BCa (bias-corrected and accelerated) bootstrap 95% confidence intervals** for the mean paired difference.
3. **Statistical Analysis Plan (SAP) Missing:**
   - Currently, `src/evaluation/paired_evaluator.py` computes means and differences, but does not implement McNemar's test, Wilcoxon signed-rank tests, or bootstrap confidence intervals.
   - **Recommendation:** A formal Statistical Analysis Plan must be specified and implemented before executing the full 7,404-question experiment.

---

## 7. Phase F: Regression & Integrity Verification

All verification commands were executed directly on the repository:

### 7.1 Regression Test Suite
- **Command:** `pytest tests/ -v`
- **Result:** **`76 passed, 1 skipped in 19.12s`** (Exit code: 0)
- **Breakdown:**
  - `test_controller.py`: 12 passed
  - `test_reranker.py`: 16 passed, 1 skipped (offline default)
  - `test_selection.py`: 16 passed
  - `test_generation_eval.py`: 14 passed
  - `test_hybrid.py`: 5 passed
  - `test_chunking.py`, `test_embeddings.py`, `test_retrieval.py`, `test_vector_store.py`: 13 passed

### 7.2 Real Model Inference Test
- **Command:** `$env:RUN_REAL_RERANKER_TEST="1"; pytest tests/test_reranker.py -k test_real_model_smoke_test -v`
- **Result:** **`1 passed, 16 deselected in 23.24s`** (Exit code: 0)
- **Status:** Verified with real `cross-encoder/ms-marco-MiniLM-L-6-v2` PyTorch weights from local cache.

### 7.3 Dataset Substrate Validator
- **Command:** `python -m src.dataset.validator`
- **Result:** **`PASS WITH WARNINGS`** (Exit code: 0; report saved to `validation_reports/preparation_report.json`)
- **Status:** All 18 checks passed. Frozen Sprint 2 substrate is completely intact.

### 7.4 Whitespace & Git Check
- **Command:** `git diff --check src/`
- **Result:** **0 whitespace errors** (Exit code: 0).

---

## 8. Defect & Risk Register

| ID | Issue Description | Severity | Impact | Concrete Remediation |
|---|---|---|---|---|
| **DEF-01** | Gemini free-tier daily quota limit (20 RPD) prevents multi-query live generation. | **CRITICAL** | Blocks full live experiment execution. | Either attach a billing account to the Google Cloud Project (Pay-As-You-Go standard tier) OR implement a local LLM backend via Ollama / vLLM. |
| **DEF-02** | Runner retries futilely on `RESOURCE_EXHAUSTED` with multi-hour delay. | **MEDIUM** | Wastes time and hangs runs when quota is exhausted. | Inspect API exception for `RESOURCE_EXHAUSTED` and abort immediately with clean status rather than executing retries. |
| **DEF-03** | Runner lacks automatic checkpoint/resumption on existing run directory. | **HIGH** | Interrupted runs cannot be resumed without manual offset calculation. | Implement query-level checkpointing: inspect existing `evaluation_records.jsonl` on startup and skip already completed query IDs. |
| **DEF-04** | Statistical hypothesis tests (McNemar, Wilcoxon, Bootstrap CI) not implemented. | **MEDIUM** | Evaluator only reports sample means without formal inference testing. | Implement paired inferential statistics in `src/evaluation/paired_evaluator.py`. |
| **DEF-05** | Track B spacing is undefined on 27% of queries ($k=1$). | **LOW** | Potential user confusion if undefined values are not explicitly documented. | Formalize Track A as primary distribution metric; document Track B as conditional secondary metric. |

---

## 9. Go / No-Go Decision

### **VERDICT: NO-GO FOR FULL EXPERIMENT EXECUTION**

### Rationales:
1. **Generation Backend Infeasible on Current Quota:** The configured generation backend cannot execute more than 20 queries per day. The full experiment requires 14,808 calls. Proceeding without resolving the provider quota will result in immediate execution failure.
2. **Lack of Checkpointed Resumption:** Launching a large-scale evaluation run without query-level resumption poses an unacceptable operational risk of data loss or redundant execution if interrupted.
3. **Statistical Analysis Plan Incomplete:** The evaluation harness lacks pre-registered paired significance tests (McNemar and Wilcoxon signed-rank).

### What IS Ready:
- First-stage retrieval across 66,576 documents is fast, deterministic, and accurate.
- Exact evidence coverage matching and candidate pool snapshotting are 100% verified.
- Real neural Cross-Encoder inference is verified, fast (0.2s/pool), and achieves substantial evidence enrichment (+21.5%).
- Anti-leakage safeguards are verified with zero data leakage.

---

## 10. Prioritized Remediation Checklist & Recommended Next Sprint

### Remediation Checklist (Sprint 5 Scope):
- [ ] **Task 1: Resolve Generation Backend Strategy:**
  - *Option A:* Configure paid Google Cloud Project billing for `gemini-2.5-flash` with rate limiting at 500 RPM.
  - *Option B (Recommended for reproducible offline science):* Implement a local generation backend (`LocalVLLMGenerator` or `OllamaGenerator`) subclassing `BasePairedGenerator`.
- [ ] **Task 2: Upgrade Error Handling for Quota Exhaustion:**
  - Catch `RESOURCE_EXHAUSTED` immediately in `GeminiGenerator._call_api` and abort run with actionable error code.
- [ ] **Task 3: Implement Query-Level Checkpointing & Resumption:**
  - Update `scripts/run_paired_pilot.py` to automatically detect completed `query_id`s in `evaluation_records.jsonl` and resume execution seamlessly.
- [ ] **Task 4: Implement Paired Inferential Statistics:**
  - Add McNemar's test for EM, Wilcoxon signed-rank test for F1, and bootstrap 95% confidence intervals to `aggregate_paired_records`.
- [ ] **Task 5: Pre-Flight 50-Question Live Pilot Validation:**
  - Verify complete live generation execution on a 50-question subset under the upgraded backend before full-dataset launch.

### Recommended Next Action:
Proceed to **Sprint 5: Generation Backend Resolution & Execution Hardening**.
