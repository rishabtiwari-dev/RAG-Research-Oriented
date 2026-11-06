# Sprint 5.8.2: Final Preflight Audit Report — Batch 11 Hardening & Scientific Invariants

**Research Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Model:** `gemini-3.8-flash`  
**API Profile:** `free_tier` (`[KEY:sha256:0ff5f1c1]`)  
**Frozen Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Cumulative Verified Complete Pairs:** 19 / 50 (100% preserved)  
**Batch Allocation:** Batch 11 (5 queries: Q19, Q20, Q21, Q23, Q24)  
**Enforced Batch Attempt Ceiling:** Strict Maximum of 20 Outbound HTTP Requests  
**Audit Timestamp:** 2026-10-29T02:22:00+05:30  
**Executive Verdict:** **PASS — ALL PREFLIGHT AUDITS VERIFIED; SYSTEM IS TECHNICALLY READY FOR BATCH 11**

---

## 1. Executive Summary & Audit Verdict

This audit conducted an independent, read-only preflight verification of the HTTP-attempt ceiling hardening implemented in Sprint 5.8.1. Every claim was subjected to source inspection, isolated unit/integration tests, and non-mutating runtime observation.

### Key Audit Findings:
1. **Pre-Dispatch Chokepoint Active:** Every outbound Gemini API request calls `self.attempt_budget.acquire()` immediately prior to invoking `client.models.generate_content(...)`. When the configured ceiling (20 attempts) is reached, any 21st outbound request is blocked before the SDK can transmit data over the network.
2. **Zero Hidden SDK Retries:** Inspection of the installed `google-genai` SDK source confirmed that `BaseApiClient._retry` defaults to `stop_after_attempt(1)`. All retries are exclusively application-level and share the single batch-level budget.
3. **Data Integrity Verified:** The evaluation records file (`evaluation_records.jsonl`) contains exactly 19 unique valid complete pairs, with matching SHA-256 before and after dry-run (`7cad75d8c480344d2f114ca5c904769fe5e7dcc88d5d407e2e6d70a1c1378f20`). Zero bytes modified.
4. **Resumption & Allocation Verified:** Resumption plan prioritizes the three unresolved recovery queries (Q19, Q20, Q21) followed by two fresh queries from the manifest (Q23, Q24). Query 21's cached No-CE branch and frozen candidate-pool snapshot remain 100% compatible and will consume 0 generation attempts for No-CE.
5. **Zero Live API Requests Dispatched:** Confirmed $0.00 spend and zero live HTTP traffic during this audit.

---

## 2. Source-Level Implementation Verification

| Property | Audit Finding | Method | Status |
| :--- | :--- | :--- | :---: |
| **1. Pre-dispatch budget acquisition** | In `GeminiGenerator._call_api` (`src/generation/gemini.py:259-269`), `self.attempt_budget.acquire()` is checked right before line 274 (`client.models.generate_content`). If budget is exhausted, `AttemptCeilingExceededError` is raised immediately. | `VERIFIED BY SOURCE INSPECTION` & `VERIFIED BY TEST` | **PASS** |
| **2. 21st outbound request blocked** | Verified that when `max_attempts=20`, the 21st request raises `AttemptCeilingExceededError` and `generate_content` is never called. Total dispatched calls = 20. | `VERIFIED BY TEST` (`test_strict_20_attempt_ceiling_under_worst_case_failures`) | **PASS** |
| **3. Shared budget across retries & branches** | A single `AttemptBudget` instance is instantiated in `scripts/run_paired_pilot.py:325` and passed to `PairedGenerator`, which injects it into `GeminiGenerator`. Both No-CE and CE branches and all retry loops share this instance. | `VERIFIED BY SOURCE INSPECTION` & `VERIFIED BY TEST` | **PASS** |
| **4. No silent SDK retries** | Runtime inspection of installed `google-genai` SDK (`BaseApiClient`) revealed `self._retry.stop.max_attempt_number == 1` (`stop_after_attempt(1)`). Retrying is disabled at the SDK layer. | `VERIFIED BY RUNTIME OBSERVATION` | **PASS** |
| **5. Cached branch consumes 0 attempts** | In `PairedEvaluator.evaluate_paired_query` (`src/evaluation/paired_evaluator.py:296-301`), `existing_no_ce_generation` bypasses `generate_branch` completely. `acquire()` is never called. | `VERIFIED BY SOURCE INSPECTION` & `VERIFIED BY TEST` (`test_cached_branch_consumes_zero_attempts`) | **PASS** |
| **6. Budget exhaustion halts batch** | In `scripts/run_paired_pilot.py:516-520`, detecting `record.status == "ATTEMPT_CEILING_EXCEEDED"` or `not attempt_budget.can_attempt()` halts the batch cleanly with `stop_reason = "MAX_HTTP_ATTEMPTS_REACHED"`. | `VERIFIED BY SOURCE INSPECTION` & `VERIFIED BY TEST` | **PASS** |
| **7. Failure metrics cannot leak as valid** | In `src/evaluation/paired_evaluator.py:382-423`, any failed generation forces `is_valid_pair = False`, `no_ce_em = None`, `no_ce_f1 = None`, `ce_em = None`, `ce_f1 = None`. | `VERIFIED BY SOURCE INSPECTION` & `VERIFIED BY TEST` | **PASS** |
| **8. No-CE failure skips CE branch** | `src/evaluation/paired_evaluator.py:302-315` sets `ce_gen.status = "SKIPPED_DUE_TO_NO_CE_FAILURE"` without calling `generate_branch` when No-CE is not successful. | `VERIFIED BY SOURCE INSPECTION` & `VERIFIED BY TEST` | **PASS** |
| **9. Metrics reconciliation** | `attempt_budget.attempts_count` is the authoritative source for `http_attempts_count`, which is serialized to `batch_manifest["batch_metrics"]` and `operational_metrics`. | `VERIFIED BY SOURCE INSPECTION` | **PASS** |

---

## 3. Offline Test Execution & Scenario Coverage

The complete offline regression test suite was executed against mocked and isolated harnesses:

```powershell
pytest tests/test_attempt_ceiling.py tests/test_timeout_hardening.py tests/test_quota_error_handling.py tests/test_resumption.py tests/test_profile_and_batching.py -q
```
**Outcome:** `57 passed, 1 warning in 45.42s` (100% passing, 0 failures).

### Detailed Scenario Audits:
1. **Strict 20-attempt ceiling under worst-case 503 failures:**
   - *Test:* `test_strict_20_attempt_ceiling_under_worst_case_failures` in `tests/test_attempt_ceiling.py`.
   - *Behavior:* 10 queries attempting 3 retries each (30 possible attempts). Exactly 20 calls were dispatched; the 21st attempt was intercepted and blocked before dispatch.
   - *Result:* `VERIFIED BY TEST`
2. **Repeated 503 responses and retries:**
   - *Test:* `test_gemini_generator_retries_share_budget_and_stop_at_ceiling`.
   - *Behavior:* Attempt 1 dispatches and fails (503); budget is exhausted; Attempt 2 is intercepted before dispatch.
   - *Result:* `VERIFIED BY TEST`
3. **ReadTimeout and ConnectTimeout:**
   - *Test:* `test_read_timeout_classified_as_transient_server`, `test_connect_timeout_classified_as_transient_server` in `tests/test_timeout_hardening.py`.
   - *Behavior:* Correctly classified as `TRANSIENT_SERVER` (HTTP 504), retryable up to backoff bounds.
   - *Result:* `VERIFIED BY TEST`
4. **Daily quota 429 vs. RPM quota 429:**
   - *Test:* `test_daily_quota_exhausted_immediate_abort_no_retry`, `test_rpm_rate_limit_bounded_retry` in `tests/test_quota_error_handling.py`.
   - *Behavior:* Daily quota aborts immediately with 0 retries; RPM quota retries up to configured bounds.
   - *Result:* `VERIFIED BY TEST`
5. **No-CE failure short-circuiting CE:**
   - *Test:* `test_paired_evaluator_skips_ce_and_marks_attempt_ceiling` in `tests/test_attempt_ceiling.py`.
   - *Behavior:* When No-CE fails due to attempt ceiling, CE branch is assigned status `SKIPPED_DUE_TO_NO_CE_FAILURE` with 0 attempts made.
   - *Result:* `VERIFIED BY TEST`
6. **Cached No-CE reuse with 1 remaining CE request:**
   - *Test:* `test_cached_branch_consumes_zero_attempts` in `tests/test_attempt_ceiling.py`.
   - *Behavior:* Existing No-CE cached answer is loaded; exactly 1 attempt is used for CE; resulting pair is valid with status `SUCCESS`.
   - *Result:* `VERIFIED BY TEST`
7. **Concurrent calls competing for attempt budget:**
   - *Test:* `test_attempt_budget_thread_safety` in `tests/test_attempt_ceiling.py`.
   - *Behavior:* 100 concurrent worker threads attempted atomic acquisition on a budget of 20; exactly 20 succeeded; counter was 20; remaining was 0.
   - *Result:* `VERIFIED BY TEST`
8. **Crash-safe resumption after partial generation:**
   - *Test:* `test_crash_safe_resumption_after_partial_query` in `tests/test_resumption.py`.
   - *Behavior:* Evaluator loads surviving valid branches from JSONL without duplicate evaluation.
   - *Result:* `VERIFIED BY TEST`
9. **Zero outbound calls during dry-run:**
   - *Test:* `test_dry_run_dispatches_no_calls` in `tests/test_profile_and_batching.py`.
   - *Behavior:* Dry-run returns execution plan without client initialization or network dispatch.
   - *Result:* `VERIFIED BY TEST`

---

## 4. Research Data Integrity Audit

A comprehensive read-only audit was conducted on:  
`data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`

### File Integrity Hashes:
- **Pre-Audit Bytes:** `335,446`
- **Pre-Audit SHA-256:** `7cad75d8c480344d2f114ca5c904769fe5e7dcc88d5d407e2e6d70a1c1378f20`
- **Post-Dry-Run Bytes:** `335,446`
- **Post-Dry-Run SHA-256:** `7cad75d8c480344d2f114ca5c904769fe5e7dcc88d5d407e2e6d70a1c1378f20`
- **Post-Dry-Run Mtime:** `1793217223.172768` (Identical; non-mutating)
- **Status:** `VERIFIED BY RUNTIME OBSERVATION`

### Record Ledger Breakdown ($n=48$ raw records across 22 attempted queries):
- **Valid Complete Pairs:** Exactly 19 records (`is_valid_pair == True`).
- **Unique Valid Query IDs:** Exactly 19 distinct queries (Queries 1–18, 22). Zero duplicate valid pairs.
- **Malformed Lines:** 0 (all 48 lines parsed as valid JSON).
- **Synthetic/Mocked Records:** 0 (all 19 valid pairs have `mode == "live_provider"`).
- **Configuration Fingerprint:** All 19 valid pairs match `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`.
- **Query 21 Status Check:**
  - Persisted record has `no_ce_generation.status = "SUCCESS"` (`"Unanswerable"`).
  - Persisted record has `ce_generation.status = "PROVIDER_ERROR"`.
  - Candidate pool snapshot exists at `data/pilot/runs/pilot_20k_5n_20261027_183528/pools/pilot_20k_5n_20261027_183528/5a7d109855429909bec7692f.jsonl`.
  - Pool `content_hash` (`0ee5518b7b97d29b3908b5c679879842f0ecd8eb3b64ab23c9ca688d2f1a75ad`) perfectly matches `source_pool_hash` in the record.
  - Cached No-CE branch will be reused, consuming 0 No-CE attempts.

---

## 5. Batch 11 Allocation & Dry-Run Verification

### Command Executed:
```powershell
python scripts/run_paired_pilot.py --run-id pilot_20k_5n_20261027_183528 --resume --dry-run --batch-size 5 --batch-number 11 --profile free_tier
```

### Dry-Run Output:
```
============================================================
               RESUMPTION EXECUTION PLAN
============================================================
Total Manifest Queries : 100
Queries to Skip (Valid): 19
Queries to Reprocess   : 3
New Queries to Execute : 78
Net Workload to Run    : 81
Corrupt Lines Fixed    : 0
============================================================

Allocated Queries for Batch 11 (Total: 5):
  [ 1] 5a7b78c35542997c3ec971a9  [REPROCESS (Retry from earlier failure)]
  [ 2] 5a7c084d5542997c3ec972c8  [REPROCESS (Retry from earlier failure)]
  [ 3] 5a7d109855429909bec7692f  [REPROCESS (Retry from earlier failure)]
  [ 4] 5a7d68e25542995f4f402270  [FRESH (New from manifest)]
  [ 5] 5a7da0de5542990b8f5039d7  [FRESH (New from manifest)]
```

### Allocation Verification:
1. **Query 19 (`5a7b78c35542997c3ec971a9`):** Reprocess query (previously encountered transient 503s).
2. **Query 20 (`5a7c084d5542997c3ec972c8`):** Reprocess query (previously encountered transient 503 / RPM rate limit).
3. **Query 21 (`5a7d109855429909bec7692f`):** Reprocess query (No-CE cached answer reused; CE branch attempted).
4. **Query 23 (`5a7d68e25542995f4f402270`):** Fresh query from manifest.
5. **Query 24 (`5a7da0de5542990b8f5039d7`):** Fresh query from manifest.

Total planned queries: 5.  
Maximum possible attempts needed under optimal conditions: $2 + 2 + 1 + 2 + 2 = 9$ attempts.  
Hard limit: 20 attempts.

---

## 6. Scientific Invariants & Configuration Drift Audit

| Scientific Parameter | Target Value | Audited Value | Status |
| :--- | :--- | :--- | :---: |
| Run ID | `pilot_20k_5n_20261027_183528` | `pilot_20k_5n_20261027_183528` | **MATCH** |
| Model | `gemini-3.8-flash` | `gemini-3.8-flash` | **MATCH** |
| Temperature | `0.0` | `0.0` | **MATCH** |
| Max Output Tokens | `128` | `128` | **MATCH** |
| Candidate Pool K | `20` | `20` | **MATCH** |
| Context Size N | `5` | `5` | **MATCH** |
| First-Stage Retriever | BM25 (66,576 corpus) | BM25 (66,576 corpus) | **MATCH** |
| Reranker Model | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | **MATCH** |
| Prompt Template | Research Prompt Template (sanitized Class A) | Research Prompt Template (sanitized Class A) | **MATCH** |
| Configuration Fingerprint | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | **MATCH** |

---

## 7. Gaps & Risk Assessment

1. **In-Memory Budget Scope:**  
   *Observation:* `AttemptBudget` is an in-memory transport safeguard instantiated per batch run.  
   *Assessment:* This matches the research specification for Batch 11 (`--max-http-attempts 20`). It prevents runaway retries or overshooting within the 5-query allocation.
2. **Provider Upstream Instability:**  
   *Observation:* Recent batches encountered transient Google GenAI 503 ("Service Unavailable") and 429 RPM limits.  
   *Mitigation:* The 60-second client timeout (`types.HttpOptions(timeout=60000)`), bounded exponential backoff (max single sleep 30s, max total retry elapsed 60s), and the strict 20-attempt pre-dispatch ceiling guarantee the process will neither hang indefinitely nor exceed the free tier attempt budget.

---

## 8. Final Recommendation & Readiness Confirmation

**Recommendation:** Batch 11 is **TECHNICALLY READY FOR EXECUTION**. All defensive safeguards, retry bounds, timeout configurations, and data integrity checks have passed without reservation.

### Final Execution Status Confirmation:
- **Live API requests dispatched during audit:** **0**
- **Batch 11 launched:** **No**
- **Existing 19 valid complete pairs preserved:** **Yes**
- **Frozen configuration preserved:** **Yes**
- **Further user authorization required before Batch 11:** **Yes**
