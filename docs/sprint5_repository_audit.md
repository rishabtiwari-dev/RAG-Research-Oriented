# Sprint 5.0 — Repository & Experiment Readiness Audit Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Auditor:** Senior ML Research Engineer, Experimental Infrastructure Auditor & Reproducibility Specialist  
**Date:** 2026-10-14  
**Status:** AUDIT COMPLETE — VERDICT: **NO-GO FOR LIVE PREFLIGHT (BLOCKED ON BACKEND QUOTA) | FULL EXPERIMENT UNAUTHORIZED**  

---

## 1. Executive Summary

This forensic audit establishes the verified operational and methodological readiness of the research repository at the opening of Sprint 5. All repository components, frozen dataset substrates, configuration files, test suites, statistical protocols, and historical experimental artifacts were inspected and audited under read-only constraints.

### 1.1 Core Audit Findings
1. **Pipeline Architecture & Infrastructure (`VERIFIED`):** The experimental pipeline—first-stage BM25 retrieval, candidate pool snapshotting ($K=20$), exact evidence matching, neural Cross-Encoder scoring (`cross-encoder/ms-marco-MiniLM-L-6-v2`), paired context selection ($N=5$), crash-safe resumption, and prompt leakage firewalls—is **100% operationally verified**. All 106 regression unit tests pass, and real neural inference executes stably.
2. **Statistical Rigor & Pre-Registration (`VERIFIED`):** The Statistical Analysis Plan ([`docs/statistical_analysis_plan.md`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/statistical_analysis_plan.md)) is frozen. Implemented inferential statistical methods (McNemar's test with exact binomial/continuity-corrected $\chi^2$, Wilcoxon signed-rank test with Pratt zero handling, and deterministic paired bootstrap 95% CIs) strictly match the SAP. Incomplete pairs are safely excluded from primary inferential testing.
3. **Resumption & Crash Recovery (`VERIFIED`):** The resumption engine ([`src/experiment/resumption.py`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/experiment/resumption.py)) was verified via `--dry-run` inspection on existing aborted runs (`pilot_run_100q`). It accurately identifies valid pairs to skip (1 query), failed pairs to reprocess (2 queries), and unexecuted queries to run (97 queries), with zero disk corruption or silent overwrites.
4. **Frozen Substrate Preservation (`VERIFIED`):** All 18 checks of the dataset validator (`python -m src.dataset.validator`) pass. The frozen Sprint 2 HotpotQA substrate (7,404 eligible queries, 66,576 canonical documents, 18,005 evidence units) remains completely intact.
5. **Generation Backend Quota (`BLOCKED`):** While an API key is configured in `.env`, it operates under the Google Cloud Free Tier with a daily quota limit of **20 requests per day per project**. A 50-query preflight requires 100 generation calls (2 calls per query); the full experiment requires 14,808 calls. The backend will halt on Query 11 under the current free tier.
6. **Execution Separation Audit (`VERIFIED`):** Live model generation and offline synthetic testing are strictly segregated. Historical metrics from `pilot_run_100q_offline` (EM=0.07, F1=0.07) are verified synthetic artifacts from an injected constant string generator (`"Yes"`), not live model reasoning.

---

## 2. Repository & Environment State

### 2.1 Environment Specification
- **Operating System:** Windows (win32)
- **Python Version:** `3.13.5`
- **Git Commit:** `e165f70` (Working tree modified with verified Sprint 4.6 enhancements)
- **Git Formatting Audit:** `git diff --check src/ tests/ scripts/` -> **0 whitespace errors**
- **Core Dependencies:**
  - `torch`: `2.6.0+cpu`
  - `transformers`: `4.49.0`
  - `sentence-transformers`: `3.4.1`
  - `scipy`: `1.15.2`
  - `numpy`: `2.2.3`
  - `google-genai`: `1.6.0`
  - `pytest`: `8.4.2`

### 2.2 Repository Structure
```
rag-research/
├── config/
│   └── experiment_config.yaml          # Controller research configuration (K=20, N=5, seed=42)
├── data/
│   ├── dataset_preparation/            # FROZEN Sprint 2 dataset substrate
│   │   ├── corpus/corpus_documents.jsonl (66,576 documents)
│   │   ├── eligibility/population.jsonl  (7,404 eligible queries)
│   │   ├── evidence/required_evidence.jsonl (18,005 evidence units)
│   │   └── questions.jsonl              (7,405 total questions)
│   └── pilot/
│       ├── pilot_manifest.json          # Stratified pilot manifest (N=100, seed=42)
│       └── runs/
│           ├── smoke_test_3q/           # Verified live API run (3 queries)
│           ├── pilot_run_100q/          # Aborted live run (3 queries attempted, 2 failed on 429)
│           └── pilot_run_100q_offline/  # Offline run (100 queries: real reranking, mock generation)
├── docs/
│   ├── statistical_analysis_plan.md    # Pre-registered SAP (Frozen)
│   ├── sprint4_5_pilot_audit_readiness_report.md
│   └── sprint4_6_execution_reliability_report.md
├── scripts/
│   ├── create_pilot_manifest.py        # Stratified deterministic sampler
│   └── run_paired_pilot.py             # End-to-end execution runner with resumption
├── src/
│   ├── dataset/validator.py            # 18-point substrate validator
│   ├── evaluation/
│   │   ├── answer_metrics.py           # Exact Match & Token F1 metrics
│   │   ├── paired_evaluator.py         # Paired evaluation orchestration & exclusion accounting
│   │   └── statistics.py               # McNemar, Wilcoxon, and paired bootstrap 95% CIs
│   ├── exceptions.py                   # Domain exceptions (QuotaExhaustedError, etc.)
│   ├── experiment/
│   │   ├── controller.py               # Observational candidate pool snapshotting
│   │   ├── evidence_matcher.py         # Exact sentence containment matching
│   │   ├── resumption.py               # Crash-safe query checkpointing and drift detection
│   │   └── selection.py                # No-CE and CE selection policies & Class A firewall
│   ├── generation/
│   │   ├── error_classifier.py         # Quota classification & credential masking
│   │   ├── gemini.py                   # Google GenAI backend with immediate quota abort
│   │   └── paired.py                   # Paired generation interface & prompt construction
│   └── retrieval/
│       ├── bm25.py                     # First-stage BM25 retriever
│       └── reranker.py                 # CrossEncoderReranker (MiniLM-L-6-v2)
└── tests/                              # 107 unit tests
```

---

## 3. Verified Components & Test Results

### 3.1 Unit Test Regression Suite
- **Command:** `pytest tests/ -v`
- **Outcome:** **106 passed, 1 skipped in 51.65s** (Exit code: 0)
- **Detailed Module Breakdown:**
  - `tests/test_controller.py`: 12 passed (immutability, fingerprinting, coverage, distribution)
  - `tests/test_generation_eval.py`: 14 passed (fair prompts, metric calculation, exclusion)
  - `tests/test_quota_error_handling.py`: 11 passed (quota classification, sanitization, immediate abort)
  - `tests/test_reranker.py`: 16 passed, 1 skipped (score sorting, tie-breaking, immutability; live test skipped by default)
  - `tests/test_resumption.py`: 9 passed (drift detection, corrupt line repair, duplicate resolution)
  - `tests/test_selection.py`: 16 passed (No-CE/CE selection, rank preservation, firewall)
  - `tests/test_statistics.py`: 10 passed (McNemar, Wilcoxon Pratt, bootstrap reproducibility)
  - `tests/test_hybrid.py`: 5 passed (BM25 tokenization, indexing, RRF)
  - `tests/test_chunking.py`, `tests/test_embeddings.py`, `tests/test_retrieval.py`, `tests/test_vector_store.py`: 13 passed

### 3.2 Real Neural Model Inference
- **Command:** `$env:RUN_REAL_RERANKER_TEST="1"; pytest tests/test_reranker.py -k test_real_model_smoke_test -v`
- **Outcome:** **1 passed, 16 deselected in 20.49s** (Exit code: 0)
- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Status:** Verified loading real PyTorch weights from cache; scores are strictly finite numeric floats in $[-11.24, +8.76]$; tie-breaking is strictly deterministic.

### 3.3 Resumption Dry-Run Verification
- **Command:** `python scripts/run_paired_pilot.py --manifest data/pilot/pilot_manifest.json --run-id pilot_run_100q --resume --dry-run`
- **Output:**
  ```
  ============================================================
                 RESUMPTION EXECUTION PLAN
  ============================================================
  Total Manifest Queries : 100
  Queries to Skip (Valid): 1
  Queries to Reprocess   : 2
  New Queries to Execute : 97
  Net Workload to Run    : 99
  Corrupt Lines Fixed    : 0
  ============================================================
  ```
- **Status:** Verified non-destructive planning. Skips Query 1 (valid pair) and reprocesses Queries 2 and 3 (failed on 429 quota exhaustion).

---

## 4. Frozen Dataset & Statistical Analysis Plan Integrity

### 4.1 Dataset Substrate Verification
- **Command:** `python -m src.dataset.validator`
- **Outcome:** **PASS WITH WARNINGS** (Exit code: 0)
- **Substrate Metrics:**
  - Total Questions: 7,405 (`data/dataset_preparation/questions.jsonl`)
  - Eligible Questions: 7,404 (`data/dataset_preparation/eligibility/population.jsonl`)
  - Canonical Documents: 66,576 (`data/dataset_preparation/corpus/corpus_documents.jsonl`)
  - Required Evidence Units: 18,005 (`data/dataset_preparation/evidence/required_evidence.jsonl`)
  - Validator Checks: 18/18 checks passed. The 2 warnings correspond to raw HotpotQA distractor index anomalies (13 distractor mismatches isolated, 1 unmapped sentence out of 18,005).
  - Substrate Hash Integrity: All SHA-256 hashes recorded in `data/pilot/pilot_manifest.json` match the files on disk exactly.

### 4.2 Statistical Analysis Plan Compliance
The implementation was audited against the pre-registered requirements in [`docs/statistical_analysis_plan.md`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/statistical_analysis_plan.md):

| SAP Specification | Implemented Function | Verification Status | Implementation Details |
|---|---|---|---|
| **Co-Primary 1: Exact Match** | `compute_mcnemar_test` | `VERIFIED` | 2x2 contingency table ($b, c$). Exact binomial test for $d < 25$; Edwards continuity-corrected $\chi^2$ (1 df) for $d \ge 25$; $p=1.0, \text{stat}=0.0$ for $d=0$. |
| **Co-Primary 2: Token F1** | `compute_wilcoxon_signed_rank` | `VERIFIED` | Wilcoxon signed-rank test using Pratt zero-difference method. Returns $p=1.0, \text{stat}=0.0$ on degenerate all-zero distributions without division errors. |
| **Uncertainty Estimation** | `compute_paired_bootstrap_ci` | `VERIFIED` | Paired percentile bootstrap across $B=2,000$ replicates using NumPy PCG64 PRNG (seed 42). Collapses to $[\bar{\Delta}, \bar{\Delta}]$ on degenerate samples. |
| **Exclusion Protocol** | `PairedEvaluator.evaluate_paired_query` | `VERIFIED` | Complete-case paired analysis. Both branches must succeed (`is_valid_pair=True`). Incomplete/failed pairs never imputed as 0.0. Exclusion reasons tracked. |
| **FWER Control** | SAP Section 7.1 | `VERIFIED` | Bonferroni-Holm step-down procedure ($\alpha = 0.05$) across the two co-primary endpoints. |
| **FDR Control** | SAP Section 7.2 | `VERIFIED` | Benjamini-Hochberg procedure ($q = 0.05$) across exploratory secondary endpoints and subgroups. |

---

## 5. Live Versus Mock Artifact Inventory

Every artifact residing in `data/pilot/runs/` was audited to verify data provenance:

| Run Identifier | Queries Attempted | Valid Pairs | Failed Pairs | First-Stage Retrieval | Cross-Encoder Reranker | Generator Backend | Scientific Status of Answer Accuracy |
|---|---|---|---|---|---|---|---|
| `smoke_test_3q` | 3 | 3 | 0 | Real BM25 (66k docs) | Real MiniLM Weights | **Live Gemini 2.5 Flash** | **VALID LIVE PILOT DATA** (EM=0.3333, F1=0.3333 on 3 queries). |
| `pilot_run_100q` | 3 | 1 | 2 | Real BM25 (66k docs) | Real MiniLM Weights | **Live Gemini 2.5 Flash** | **ABORTED ON 429 QUOTA**. Query 1 valid; Queries 2–3 failed. |
| `pilot_run_100q_offline` | 100 | 100 | 0 | Real BM25 (66k docs) | Real MiniLM Weights | **Offline Mock (`"Yes"`)** | **SYNTHETIC METRIC ARTIFACT** (EM=0.07, F1=0.07 reflects only questions where gold answer was "yes"). Reranker promotion dynamics are real. |

> [!IMPORTANT]
> **Audit Rule:** The 100-query offline run validates candidate pool snapshotting, pre-reranking coverage matching, Track A/B metrics, and cross-encoder promotion (+21.5% evidence enrichment). It **must never** be cited as evidence of downstream answer accuracy or LLM generation quality.

---

## 6. Backend, Quota, Cost, and Runtime Readiness

### 6.1 Generation Backend Options
The project requires 2 LLM generation calls per query (Branch 1: No-CE context; Branch 2: CE context).

| Workload Dimension | 50-Query Live Preflight | Full 7,404-Query Experiment |
|---|---|---|
| **Queries Evaluated** | 50 queries | 7,404 queries |
| **Generation Calls Required** | 100 calls | 14,808 calls |
| **Input Tokens (estimated)** | ~120,000 tokens (~1,200/call) | ~17.8 million tokens |
| **Output Tokens (estimated)** | ~2,000 tokens (~20/call) | ~300,000 tokens |

### 6.2 Provider Feasibility Comparison

| Dimension | Gemini Free Tier (Current State) | Gemini Standard Pay-As-You-Go | Local Model (vLLM / GPU) |
|---|---|---|---|
| **Rate Limit / Cap** | **20 requests per day per project** | 1,000 requests per minute | Hardware throughput bounded |
| **50-Query Preflight Runtime** | **5 days** (Infeasible) | **~20 seconds** (at 300 RPM) | **~1–2 minutes** |
| **Full Experiment Runtime** | **740 days** (Infeasible) | **~50 minutes** (at 300 RPM) | **~2–4 hours** (single GPU) |
| **API Cost** | $0.00 | **~$1.43 total** ($0.075/1M in, $0.30/1M out) | $0.00 (electricity only) |
| **Harness Code Readiness** | Ready | Ready (shares `GeminiGenerator`) | Requires generator implementation |
| **Verdict** | **BLOCKED** | **FEASIBLE & RECOMMENDED** | **FEASIBLE ALTERNATIVE** |

---

## 7. Defect & Blocker Register

| ID | Issue Description | Classification | Severity | Impact | Concrete Remediation |
|---|---|---|---|---|---|
| **DEF-01** | Gemini Free-Tier Daily Quota Limit (20 RPD) prevents multi-query live execution. | **BLOCKED** | **CRITICAL** | Blocks live generation beyond 10 queries (20 calls). | Attach a Pay-As-You-Go billing account to the Google Cloud Project hosting `GEMINI_API_KEY`, OR implement an open-weights local generator backend. |
| **DEF-02** | `PairedGenerator` has hardcoded import of `GeminiGenerator` when `fake_generator` is None. | **DEFECT** | **MEDIUM** | Prevents swapping generation providers via configuration. | Refactor `PairedGenerator` to instantiate backends via `GeneratorFactory.get_generator(config.model_name)` or accept an injected `BaseGenerator`. |
| **DEF-03** | Historical artifact `pilot_run_100q_offline/aggregate_summary.json` has `"is_synthetic": false`. | **DEFECT** | **LOW** | Minor documentation discrepancy in historical file. | Historical artifact generated prior to Sprint 4.6 flag; documented in audit report. Historical artifact preserved frozen. |

---

## 8. Minimal Remediation Plan Ordered by Dependency

```mermaid
flowchart TD
    D1["Decision Gate: Select Generation Backend Pathway"] -->|Option A: Cloud API| A1["Attach Billing Account to Google Cloud Project for Gemini API"]
    D1 -->|Option B: Local Model| B1["Implement Local Generator in GeneratorFactory & decouple PairedGenerator"]
    A1 --> V1["Verify Standard Tier Quota Availability (>= 300 RPM)"]
    B1 --> V1
    V1 --> G1["Execution Gate 1: Authorize 50-Query Live Preflight"]
    G1 --> P1["Execute 50-Query Preflight (pilot_run_50q_live)"]
    P1 --> A2["Audit Preflight Records, Latencies, and Resumption"]
    A2 --> G2["Execution Gate 2: Authorize Full 7,404-Query Experiment"]
    G2 --> E1["Launch Full Experiment (run_paired_pilot.py --manifest population.jsonl)"]
```

### Dependency Order:
1. **Remediation Task 1 (User / Stakeholder Action):** Select backend pathway:
   - *Option A (Recommended for speed and minimal code disruption):* Enable Pay-As-You-Go billing on the Google Cloud project. Total experimental cost is ~$1.43.
   - *Option B (Recommended for 100% offline air-gapped science):* Implement a local generator subclassing `BaseGenerator` (e.g. `OllamaGenerator` or `LocalHFGenerator`) and decouple `PairedGenerator`.
2. **Remediation Task 2 (If Option B):** Decouple `PairedGenerator` to dynamically resolve backends via `GeneratorFactory`.
3. **Execution Gate 1:** Authorize and execute the 50-query live preflight (`pilot_run_50q_live`).
4. **Execution Gate 2:** Following successful preflight audit, authorize and launch the full 7,404-question experiment.

---

## 9. Recommendations & Gates

### 9.1 Recommendation for the 50-Query Preflight
### **VERDICT: NO-GO (BLOCKED ON BACKEND QUOTA PROVISIONING)**
- **Rationale:** The research harness, retrieval, cross-encoder, prompt sanitization, persistence, resumption, and evaluation code are 100% verified. However, launching the preflight now against the unbilled Gemini API key will trigger HTTP 429 `RESOURCE_EXHAUSTED` at Query 11, aborting execution.

### 9.2 Authorization Status for the Full 7,404-Query Experiment
### **VERDICT: STRICTLY UNAUTHORIZED / GATED**
- **Rationale:** In accordance with empirical ML experimental protocols, the full experiment (14,808 generations) must not be authorized until:
  1. The backend quota blocker is formally resolved.
  2. The 50-query live preflight successfully completes with 50 valid pairs and verified non-zero live metrics.
  3. Preflight resumption and performance benchmarks are audited and approved.
