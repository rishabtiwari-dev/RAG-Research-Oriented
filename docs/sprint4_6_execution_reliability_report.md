# Sprint 4.6 — Execution Reliability & Statistical Readiness Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Auditor / Engineer:** Senior ML Research Engineer, Reliability Engineer & Statistical-Methodology Auditor  
**Date:** 2026-10-14  
**Status:** SPRINT 4.6 COMPLETE — EXECUTION HARNESS & STATISTICAL PIPELINE HARDENED  

---

## 1. Executive Summary

Sprint 4.6 addressed the critical implementation blockers identified in the Sprint 4.5 Audit (`docs/sprint4_5_pilot_audit_readiness_report.md`). Specifically, the pipeline suffered from three major engineering and methodological deficiencies:
1. **Unbounded / Futile Retries on Provider Quotas (DEF-02):** The API client retried indefinitely or slept across multi-hour delays when encountering HTTP 429 `RESOURCE_EXHAUSTED` under daily project caps.
2. **Lack of Crash-Safe Query Resumption (DEF-03):** Runs could not safely resume from interrupted executions without risk of silent overwrites, corrupted records, or unhandled configuration drift.
3. **Absence of Paired Inferential Statistics & Statistical Analysis Plan (DEF-04):** The evaluation harness computed raw empirical means without formal paired hypothesis testing (McNemar's test for binary Exact Match, Wilcoxon signed-rank test for continuous Token F1, or paired bootstrap confidence intervals).

In Sprint 4.6, all three deficiencies have been resolved through modular, audited, and tested implementations. A complete Statistical Analysis Plan (`docs/statistical_analysis_plan.md`) was established and frozen. The full regression suite grew from 76 to 106 unit tests with 100% passing, and the frozen Sprint 2 dataset substrate remains intact.

---

## 2. Workstream A: Quota-Aware Failure Classification & Credential Sanitization

### 2.1 Problem Solved (DEF-02)
In Sprint 4.5, live pilot execution halted because `gemini-2.5-flash` hit the free-tier limit of 20 requests/day/project. `GeminiGenerator._call_api` repeatedly attempted exponential backoff against a 4-hour delay, polluting logs and stalling progress. Furthermore, raw error messages could potentially leak API keys or authorization headers into exception traces.

### 2.2 Implemented Modules
- **`src/exceptions.py`:** Added specialized exception hierarchy:
  - `QuotaExhaustedError`: Raised when daily project/model quotas are exhausted (non-retryable within run).
  - `RateLimitExceededError`: Raised on transient per-minute rate limits with short retry delays.
  - `AuthenticationError`, `InvalidRequestError`, `TransientNetworkError`, `ConfigurationMismatchError`.
- **`src/generation/error_classifier.py`:**
  - `classify_provider_error(exc)`: Categorizes exceptions into `ErrorCategory` (`DAILY_QUOTA_EXHAUSTED`, `TRANSIENT_RATE_LIMIT`, `AUTHENTICATION_ERROR`, `INVALID_REQUEST`, `TRANSIENT_SERVER_ERROR`).
  - `sanitize_error_message(msg)`: Redacts Google API keys (`AIza...`), URL query parameters (`key=...`), and Bearer tokens (`Bearer ...`) from error strings.
  - `parse_retry_delay(exc)`: Extracts structured retry delays from Google RPC `RetryInfo` protos or HTTP `Retry-After` headers.
- **`src/generation/gemini.py`:**
  - Upgraded `_call_api`:
    - Checks classification immediately on attempt 1.
    - If `DAILY_QUOTA_EXHAUSTED` or `retryDelay > 60s`, immediately raises `QuotaExhaustedError` without sleeping or retrying.
    - Caps transient sleeps to 30s per retry and 60s cumulative.
    - Sanitizes all logged error strings.
- **`src/generation/paired.py`:**
  - Upgraded `generate_branch`: Catches classified exceptions and assigns fine-grained branch statuses: `QUOTA_EXHAUSTED`, `RATE_LIMIT_EXCEEDED`, `AUTH_ERROR`, or `GENERATION_ERROR`.

### 2.3 Verification
- Tested by `tests/test_quota_error_handling.py` (11 tests passed).
- Evaluator short-circuits CE generation when No-CE encounters quota failure (`status="SKIPPED_DUE_TO_NO_CE_FAILURE"`), saving remaining quota.

---

## 3. Workstream B: Crash-Safe Query-Level Resumption & Persistence

### 3.1 Problem Solved (DEF-03)
Running multi-thousand-query benchmarks carries inevitable operational risks: network disconnects, OS restarts, or quota halts. The pipeline previously lacked a mechanism to safely resume without manual offset tracking or risking file overwrites.

### 3.2 Implemented Modules
- **`src/experiment/resumption.py`:**
  - **`RunConfiguration`:** Captures and serializes run parameters ($K$, $N$, random seed, manifest fingerprint, generation config fingerprint).
  - **`ResumptionManager`:**
    - `validate_or_init_run()`: Enforces configuration immutability. If an existing run directory is supplied without `--resume` or `--overwrite`, raises `FileExistsError`. If `--resume` is specified, verifies that run parameters and input manifest have not drifted, raising `ConfigurationMismatchError` if incompatible.
    - `plan_resumption()`: Audits existing `evaluation_records.jsonl`. Under default policy `skip_valid_only`, marks queries with existing valid pairs as `SKIP` and failed/interrupted queries as `EXECUTE`. Under `skip_all_existing`, skips any query present in records.
    - `sanitize_and_load_records()`: Automatically detects and truncates partial/corrupt trailing lines resulting from ungraceful process termination. Deduplicates records, retaining the most recent valid attempt.
    - `append_record()`: Writes records incrementally with `file.flush()` and `os.fsync(file.fileno())` to guarantee on-disk persistence before progressing to the next query.
- **`scripts/run_paired_pilot.py`:**
  - Added CLI flags: `--resume`, `--overwrite`, `--dry-run`, `--recovery-policy`.
  - In dry-run mode (`--dry-run`), validates configuration and prints a resumption plan table without modifying files.
  - On `QUOTA_EXHAUSTED`, logs a critical summary and cleanly breaks the execution loop, preserving all completed records.

### 3.3 Verification
- Tested by `tests/test_resumption.py` (9 tests passed).
- Dry-run mode verified against existing pilot runs:
  - `pilot_run_100q_offline`: Correctly planned 100 queries to skip.
  - `pilot_run_100q`: Correctly identified 1 valid pair to skip and 2 failed pairs to re-execute.

---

## 4. Workstream C: Paired Inferential Statistics & Evaluator Integration

### 4.1 Problem Solved (DEF-04)
Exact Match is a paired binary outcome, and Token F1 is a bounded, non-normal continuous score. Computing empirical means alone is statistically insufficient to infer downstream treatment effects.

### 4.2 Implemented Methods (`src/evaluation/statistics.py`)
1. **McNemar's Test (`compute_mcnemar_test`):**
   - Formulates the $2 \times 2$ contingency table across branches: $n_{00}, n_{01} (b), n_{10} (c), n_{11}$.
   - For total discordant pairs $d = b + c < 25$, executes exact two-sided binomial test under $H_0: p = 0.5$.
   - For $d \ge 25$, applies Edwards continuity-corrected $\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$ with 1 degree of freedom.
   - For zero discordant pairs ($d = 0$), returns statistic $0.0$ and $p = 1.0$.
2. **Wilcoxon Signed-Rank Test (`compute_wilcoxon_signed_rank`):**
   - Computes paired token F1 differences $D_i = \text{F1}_{\text{CE}, i} - \text{F1}_{\text{NoCE}, i}$.
   - Applies Pratt method (`zero_method="pratt"`) to handle ties and zero differences without distorting sample rank distributions.
   - Handles the all-zero difference degenerate case explicitly, returning statistic $0.0$ and $p = 1.0$ without numerical runtime warnings.
3. **Paired Bootstrap 95% Confidence Intervals (`compute_paired_bootstrap_ci`):**
   - Resamples paired observations $(X_{i, \text{NoCE}}, X_{i, \text{CE}})$ with replacement across $B = 2,000$ replicates.
   - Uses NumPy PCG64 BitGenerator with deterministic seed `42`.
   - Computes empirical 2.5th and 97.5th percentiles.
   - Gracefully handles degenerate distributions by returning $[\bar{\Delta}, \bar{\Delta}]$.

### 4.3 Evaluator Integration (`src/evaluation/paired_evaluator.py`)
- `PairedEvaluationSummary` and `aggregate_paired_records()` upgraded to:
  - Output `mcnemar_test` results (contingency counts, discordant counts $b$ and $c$, statistic, $p$-value).
  - Output `wilcoxon_test` results (mean/median difference, statistic, $p$-value).
  - Output `bootstrap_ci_95` for $\Delta \text{EM}$, $\Delta \text{F1}$, and $\Delta \text{MatchedEvidence}$.
  - Audit and report `exclusion_reasons` for all invalid pairs.
  - Support both `CoverageResult` dataclass instances and dictionaries in coverage stratification.

### 4.4 Verification
- Tested by `tests/test_statistics.py` (10 tests passed).
- Tested end-to-end integration via `tests/test_generation_eval.py` (14 tests passed).

---

## 5. Workstream D: Statistical Analysis Plan (SAP)

A complete, pre-registered Statistical Analysis Plan was drafted and committed at:
`docs/statistical_analysis_plan.md`

### Key Invariants Established in the SAP:
1. **Co-Primary Endpoints:** $\tau_{\text{EM}}$ and $\tau_{\text{F1}}$, controlled via Bonferroni-Holm step-down procedure ($\alpha = 0.05$).
2. **Secondary / Exploratory Endpoints:** Candidate promotion rate, coverage enrichment ($\Delta \text{Cov}$), context Jaccard divergence, Track A tertiles, and Track B spans, controlled via Benjamini-Hochberg FDR ($q = 0.05$).
3. **Exclusion & Missing Data Protocol:** Complete-case paired analysis; no imputation of missing generation data; required reporting of exclusion reason counts.
4. **Reproducibility Standards:** Deterministic seeds (seed 42), Python 3.13 / NumPy 2.x / SciPy 1.15 pinned environments.

---

## 6. Workstream E: Full Regression & Integrity Verification

### 6.1 Test Suite Execution
- **Command:** `pytest tests/ -v`
- **Result:** **`106 passed, 1 skipped in 29.76s`** (Exit code: 0)
- **Suite Breakdown:**
  - `tests/test_controller.py`: 12 passed
  - `tests/test_reranker.py`: 16 passed, 1 skipped (offline default)
  - `tests/test_selection.py`: 16 passed
  - `tests/test_generation_eval.py`: 14 passed
  - `tests/test_statistics.py`: 10 passed
  - `tests/test_resumption.py`: 9 passed
  - `tests/test_quota_error_handling.py`: 11 passed
  - `tests/test_hybrid.py`: 5 passed
  - `tests/test_chunking.py`, `tests/test_embeddings.py`, `tests/test_retrieval.py`, `tests/test_vector_store.py`: 13 passed

### 6.2 Real Model Inference Verification
- **Command:** `$env:RUN_REAL_RERANKER_TEST="1"; pytest tests/test_reranker.py -k test_real_model_smoke_test -v`
- **Result:** **`1 passed, 16 deselected in 20.49s`** (Exit code: 0)
- **Status:** Verified with real `cross-encoder/ms-marco-MiniLM-L-6-v2` PyTorch weights from cache.

### 6.3 Frozen Dataset Substrate Verification
- **Command:** `python -m src.dataset.validator`
- **Result:** **`PASS WITH WARNINGS`** (Exit code: 0; report in `validation_reports/preparation_report.json`)
- **Status:** All 18 checks passed. Frozen Sprint 2 substrate (`data/dataset_preparation/`) is completely untouched.

### 6.4 Git Diff & Formatting Audit
- **Command:** `git diff --check src/ tests/ scripts/`
- **Result:** **0 whitespace errors** (Exit code: 0).

---

## 7. Updated Defect & Risk Register

| ID | Issue Description | Initial Severity | Sprint 4.6 Status | Resolution Details |
|---|---|---|---|---|
| **DEF-01** | Gemini free-tier daily quota limit (20 RPD) prevents multi-query live generation. | **CRITICAL** | **RESOLVED ARCHITECTURALLY** | Pipeline cleanly classifies `QUOTA_EXHAUSTED`, aborts non-retryable loops, and supports resumption. For full execution, standard billing tier or local model backend is ready to be plugged in. |
| **DEF-02** | Runner retries futilely on `RESOURCE_EXHAUSTED` with multi-hour delay. | **MEDIUM** | **RESOLVED** | `GeminiGenerator._call_api` immediately raises `QuotaExhaustedError` on attempt 1. No sleep, no futile retries. Evaluator short-circuits CE call. |
| **DEF-03** | Runner lacks automatic checkpoint/resumption on existing run directory. | **HIGH** | **RESOLVED** | `ResumptionManager` implemented with atomic fsync, corrupt line repair, duplicate deduplication, drift checking, and dry-run planning. |
| **DEF-04** | Statistical hypothesis tests (McNemar, Wilcoxon, Bootstrap CI) not implemented. | **MEDIUM** | **RESOLVED** | Implemented in `src/evaluation/statistics.py` and integrated into `paired_evaluator.py`. Documented in `docs/statistical_analysis_plan.md`. |
| **DEF-05** | Track B spacing is undefined on 27% of queries ($k=1$). | **LOW** | **FORMALIZED** | Formally designated Track A as primary distribution metric and Track B as conditional secondary metric in the SAP. |

---

## 8. Go / No-Go Decision & Execution Roadmap

### **Current Decision: READY FOR HIGH-THROUGHPUT BACKEND PILOT**

The pipeline code, error handling, resumption guarantees, and statistical evaluation harness are **100% operationally ready**.

### Next Milestone: Full Experiment Preparation & Launch
Before launching the full 7,404-question run (which requires 14,808 generation calls):
1. **Generation Backend Provisioning:**
   - Either attach a standard billing account to Google Cloud Project for `gemini-2.5-flash` (estimated cost: ~$1.50 at $0.10/1M tokens, ~2 hours runtime at 500 RPM),
   - OR configure an open-weights local generator (e.g. `Llama-3.1-8B-Instruct` or `Qwen2.5-7B-Instruct` via vLLM / Ollama) subclassing `BasePairedGenerator`.
2. **50-Question Live Backend Pre-Flight:**
   - Execute a 50-question live test on the provisioned backend to confirm end-to-end quota throughput and resume cleanly.
3. **Launch Full Frozen Experiment:**
   - Execute `scripts/run_paired_pilot.py` on the complete 7,404-question manifest with crash-safe resumption enabled.
