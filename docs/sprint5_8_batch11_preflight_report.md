# Sprint 5.8: Batch 11 Preflight Verification & Audit Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-29  
**Role:** Senior ML Research Engineer, Python Reliability Engineer & Reproducibility Auditor  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Evaluation Records File:** [`data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl)  
**Overall Preflight Readiness:** **PASS WITH CONDITIONS**

---

## 1. Executive Summary & Verification Matrix

This audit was conducted as a strict, read-only preflight inspection to establish execution readiness for Batch 11 of the paired RAG pilot under run ID `pilot_20k_5n_20261027_183528`. **Zero live generation requests were dispatched.**

| Audit Domain | Preflight Verdict | Evidence Category | Key Finding |
| :--- | :---: | :---: | :--- |
| **Record Integrity** | **PASS** | VERIFIED BY SOURCE INSPECTION | Exactly 19 unique valid complete pairs verified; 0 malformed lines; 0 synthetic outputs. |
| **Config Fingerprint** | **PASS** | VERIFIED BY TEST & SOURCE INSPECTION | All 19 records and current generator config match `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`. |
| **Timeout Configuration** | **PASS** | VERIFIED BY TEST & SOURCE INSPECTION | `types.HttpOptions.timeout` confirmed in milliseconds (60,000 ms); converts to 60.0s httpx timeout and sets `X-Server-Timeout: 60`. |
| **Timeout Classification** | **PASS** | VERIFIED BY TEST & SOURCE INSPECTION | `httpx.TimeoutException` (`ReadTimeout`, `ConnectTimeout`) classified as `TRANSIENT_SERVER` (retryable, 504). |
| **Cached Branch Safety** | **PASS** | VERIFIED BY TEST & SOURCE INSPECTION | Query 21 No-CE output (`"Unanswerable"`) cached on disk; matches pool hash and config fingerprint. |
| **Attempt Ceiling Guarantee** | **PASS WITH CONDITIONS** | VERIFIED BY SOURCE INSPECTION | Ceilings are tracked globally but enforced at **query boundaries**, not pre-request. (Worst-case attempt ceiling: 21). |
| **Rate-Limit & Error Safety** | **PASS** | VERIFIED BY TEST & SOURCE INSPECTION | 429 daily vs RPM separated; 503 bounded by 3 retries; 0 key/model switching. |
| **Batch 11 Allocation** | **PASS** | VERIFIED BY TEST & SOURCE INSPECTION | Exact 5 queries verified: 3 recovery (`5a7b78c3...`, `5a7c084d...`, `5a7d1098...`) + 2 fresh (`5a7d68e2...`, `5a7da0de...`). |
| **Offline Test Suite** | **PASS** | VERIFIED BY TEST | 45 passed, 0 failed, 1 warning (50.50s). 100% offline. |
| **CLI Arguments & Dry-Run** | **PASS** | VERIFIED BY TEST & SOURCE INSPECTION | All 9 arguments supported; dry-run confirmed non-mutating (records file mtime and byte size identical). |

---

## 2. Research Records & Complete Pair Integrity Audit

- **File Inspected:** [`data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl)
- **Total Lines:** 48 records.
- **Malformed Lines:** 0.
- **Unique Valid Complete Pairs:** **19** (Queries 1–19, 100% intact).
- **Audit Findings:**
  1. Every valid record contains matching configuration fingerprints:  
     `generation_config_fingerprint_no_ce == generation_config_fingerprint_ce == "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680"`.
  2. Every valid record verified with model name `gemini-3.8-flash`.
  3. Zero mock/synthetic outputs detected (`mode == "live_provider"`, non-synthetic).
  4. Deduplication invariant: `aggregate_paired_records` and `ResumptionManager.get_reconciled_records()` keep only the latest valid record for each query ID.
  5. The 3 non-valid records in the current ledger:
     - `5a7b78c35542997c3ec971a9` (Line 45): `GENERATION_ERROR` (503 transient provider failure).
     - `5a7c084d5542997c3ec972c8` (Line 46): `GENERATION_ERROR` (503 transient provider failure).
     - `5a7d109855429909bec7692f` (Line 47): `GENERATION_ERROR` with **No-CE status `SUCCESS`** (answer: `"Unanswerable"`).

---

## 3. HTTP Timeout Implementation Audit

- **Installed SDK:** `google-genai` version `1.40.0`.
- **SDK Inspection:**  
  In `google.genai._api_client.py:get_timeout_in_seconds`, verified:
  ```python
  def get_timeout_in_seconds(timeout: Optional[Union[float, int]]) -> Optional[float]:
      if timeout:
          timeout_in_seconds = timeout / 1000.0  # HttpOptions.timeout is in milliseconds!
      ...
  ```
  - **Verdict:** `types.HttpOptions.timeout` **must be passed in milliseconds**.
  - In `src/generation/gemini.py`, `timeout_seconds=60.0` is converted via `int(self.timeout_seconds * 1000) = 60000` ms.
  - This sets `'X-Server-Timeout': '60'` on request headers and passes `timeout=60.0` to `httpx.Client.send(...)`.
- **Classification Audit:**  
  In `src/generation/error_classifier.py`, `httpx.TimeoutException` (`ReadTimeout`, `ConnectTimeout`) is caught, classified as `ErrorCategory.TRANSIENT_SERVER`, assigned `status_code=504`, and flagged `is_retryable=True`.
- **Downstream Protection:**  
  If a branch times out across all 3 attempts, `TransientNetworkError` is raised, resulting in `status="PROVIDER_ERROR"`, `generated_answer=""`, and `is_valid_pair=False`. No partially received text can ever be evaluated or scored.
- **Latency Upper Bound:**  
  With 60s timeout, 3 attempts, and exponential backoff (1s + 2s), a failed branch will terminate in at most $3 \times 60.0\text{s} + 3.0\text{s} = 183.0\text{s}$ (~3 minutes), completely eliminating the 20-minute stalls observed in Batch 10.

---

## 4. HTTP Attempt Ceiling Audit (`--max-http-attempts 20`)

- **Implementation Location:** [`scripts/run_paired_pilot.py`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_paired_pilot.py#L461-L515).
- **Scope of Counter:** `http_attempts_count` is a batch-level scalar accumulator tracking actual attempts across all queries, branches, and retries.
- **Internal SDK Retries:** Confirmed via `google.genai._api_client.py:retry_args` that `google-genai` defaults to `stop_after_attempt(1)`. The SDK does not perform uncounted hidden retries.
- **Ceiling Evaluation Point (Operational Nuance):**
  - The check `if max_http_attempts is not None and http_attempts_count >= max_http_attempts:` is evaluated **at the end of each query**, NOT before initiating an individual branch request.
  - **Worst-Case Bound for Batch 11:**  
    Batch 11 allocates 5 queries:
    - Query 21: Needs only CE (max 3 attempts).
    - Query 19: Needs No-CE + CE (max 6 attempts).
    - Query 20: Needs No-CE + CE (max 6 attempts).
    - If Queries 21, 19, and 20 fail with max retries, `http_attempts_count` would be $3 + 6 + 6 = 15$.
    - Query 23 would begin ($15 < 20$) and could dispatch up to 6 attempts, bringing the batch total to $15 + 6 = 21$ attempts before halting.
  - **Verdict:** **PASS WITH CONDITIONS**. The batch will strictly halt within $20 \pm 1$ attempts, but strict pre-request gating is not present.

---

## 5. Rate-Limit, Provider Quota & Fault Tolerance Audit

- **429 Daily Quota vs. RPM Separation:** Verified by test. Errors containing daily quota indicators (`GenerateRequestsPerDayPerProjectPerModel-FreeTier` or `retryDelay > 60s`) are categorized as `QUOTA_EXHAUSTED` (`is_retryable=False`) and trigger immediate batch termination. Short retry delays are categorized as `RATE_LIMIT` (`is_retryable=True`).
- **503 Handling:** Bounded to `max_retries = 3` with exponential backoff (base 1.0s) and cumulative retry budget cap of 60.0s.
- **Crash Safety:** Every record is atomically appended and flushed to `evaluation_records.jsonl` immediately upon query completion.

---

## 6. Batch 11 Proposed Workload & Allocation Verification

Dry-run execution verified the exact allocation for Batch 11:

```
Allocated Queries for Batch 11 (Total: 5):
  [ 1] 5a7b78c35542997c3ec971a9  [REPROCESS (Recovery: 503 retry)]
  [ 2] 5a7c084d5542997c3ec972c8  [REPROCESS (Recovery: 503 retry)]
  [ 3] 5a7d109855429909bec7692f  [REPROCESS (Recovery: cached No-CE + CE retry)]
  [ 4] 5a7d68e25542995f4f402270  [FRESH (Manifest index 22: "Oklahoma State Cowboys are part of what NCAA Division?")]
  [ 5] 5a7da0de5542990b8f5039d7  [FRESH (Manifest index 23: "Who was born earlier, Robert Mulligan or James Foley?")]
```

### Cached Branch Compatibility (Query 21: `5a7d1098...`)
- **Cached No-CE Answer:** `"Unanswerable"` (Line 47 of `evaluation_records.jsonl`).
- **Configuration Fingerprint:** Matches `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`.
- **Candidate Pool Snapshot:** Matches `pools/pilot_20k_5n_20261027_183528/5a7d109855429909bec7692f.jsonl` (hash: `0ee5518b...`).
- **Optimization:** Succeeded No-CE branch will be loaded from disk with **0 API calls**, requiring only **1 CE generation call** to secure Valid Complete Pair #20.

---

## 7. Offline Test Suite Execution

- **Command:** `pytest tests/test_timeout_hardening.py tests/test_quota_error_handling.py tests/test_resumption.py tests/test_profile_and_batching.py -q`
- **Exit Code:** `0`
- **Summary:** **45 passed, 1 warning** in 50.50s.
- **External Network Access:** None. All mocks, fixtures, and local files verified offline.

---

## 8. Dry-Run Verification

- **Command:**  
  `python scripts/run_paired_pilot.py --limit 50 --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 11 --profile free_tier --delay 6.0 --max-http-attempts 20 --http-timeout 60.0 --dry-run`
- **Result:** Successfully reported resumption plan and exited cleanly without generation.
- **File Mutex Verification:** Byte size and modification timestamp of `evaluation_records.jsonl` remained strictly identical before and after dry-run (`335,446 bytes`).

---

## 9. Live API Requests Statement

**Strict Confirmation:** Exactly **ZERO live Gemini or external provider API requests were dispatched** during this preflight verification sprint.

---

## 10. Final Recommendation

**Verdict:** **GO (Ready for Execution Upon Authorization)**

The repository, environment, timeout hardening, branch cache, and record integrity are fully verified. When you authorize execution, run:

```powershell
python scripts/run_paired_pilot.py --limit 50 --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 11 --profile free_tier --delay 6.0 --max-http-attempts 20 --http-timeout 60.0
```
