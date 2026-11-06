# Sprint 5.8 Report: Gemini HTTP Timeout Hardening & Batch 11 Preflight Readiness

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-29  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` (Strictly Preserved)  
**Status:** TIMEOUT HARDENING COMPLETE — SDK UNIT VERIFIED — FINGERPRINT UNCHANGED — 45/45 UNIT TESTS PASSING — 0 LIVE REQUESTS DISPATCHED

---

## 1. Executive Summary & Root-Cause Findings

During Batch 10 execution, queries encountered severe upstream server delays:
- **Query 20 Attempt 2:** Remained blocked in an open HTTP connection for **1,199.4s (~20.0 minutes)** before failing with Google error:  
  `503 UNAVAILABLE: {'error': {'code': 503, 'message': 'Deadline expired before operation could complete.', 'status': 'UNAVAILABLE'}}`
- **Query 20 Attempt 3:** Remained blocked for **1,084.7s (~18.1 minutes)** before returning 503.
- **Query 21 Attempt 1:** Remained queued for **952.0s (~15.9 minutes)** before eventually succeeding.

### Root-Cause Analysis
1. **Unbounded Client Sockets:**  
   In `src/generation/gemini.py`, `google.genai.Client` was initialized with default options (`genai.Client(api_key=api_key)`), omitting client-side socket/HTTP timeout settings.
2. **Upstream Server Queuing Under Peak Demand:**  
   Under Google AI Studio Free Tier capacity saturation (`503 UNAVAILABLE`), upstream Google frontends hold incoming HTTP requests in server-side queues rather than dropping or failing fast. The socket remains open until the server's internal streaming deadline expires (~20 minutes), producing protracted stalls.
3. **Classification Gap on Client Timeouts:**  
   In `src/generation/error_classifier.py`, `httpx.TimeoutException` (and its subclasses `httpx.ReadTimeout`, `httpx.ConnectTimeout`) does not inherit from Python's standard `TimeoutError`. Consequently, standard `isinstance(exc, (ConnectionError, TimeoutError))` checks evaluated to `False`. Furthermore, `str(httpx.ReadTimeout("The read operation timed out"))` contains `"timed out"` rather than `"timeout"`. As a result, client-side HTTP timeouts were falling through to `ErrorCategory.UNKNOWN` and marked non-retryable.

---

## 2. Supported SDK Timeout Configuration & Unit Verification

A rigorous inspection of the installed `google-genai` SDK (`v1.40.0`) revealed the supported mechanism:

### Crucial SDK Implementation Finding: Millisecond Unit
In `google.genai._api_client.py`:
```python
def get_timeout_in_seconds(timeout: Optional[Union[float, int]]) -> Optional[float]:
    """Converts the timeout to seconds."""
    if timeout:
        # HttpOptions.timeout is in milliseconds. But httpx.Client.request() expects seconds.
        timeout_in_seconds = timeout / 1000.0
    else:
        timeout_in_seconds = None
    return timeout_in_seconds
```
- **Unit Requirement:** `types.HttpOptions.timeout` **must be specified in milliseconds**, NOT seconds.
- Passing `timeout=60` would result in `60 / 1000.0 = 0.06` seconds (60 ms), which would immediately fail all requests.
- For a 60-second timeout, `types.HttpOptions(timeout=60000)` (60,000 ms) must be passed.
- The SDK automatically converts this to `timeout=60.0s` for `httpx.Client.send(...)` and sets the server header `'X-Server-Timeout': '60'`.

---

## 3. Implementation Changes Made

### A. `src/generation/gemini.py`
1. Added `timeout_seconds: Optional[float] = 60.0` to `GeminiGenerator.__init__`.
2. Supported environment variable override via `GEMINI_HTTP_TIMEOUT_SECONDS`.
3. In `_get_client()`, configured `types.HttpOptions(timeout=int(self.timeout_seconds * 1000))` and passed `http_options` to `genai.Client`.
4. Logged configured timeout duration during client initialization.

### B. `src/generation/error_classifier.py`
1. Imported `httpx.TimeoutException` safely and integrated it into the exception type tuple.
2. Expanded transient detection to check `"timed out"`, `"deadline expired"`, and `"deadline_exceeded"`.
3. Ensured fallback to `type(exc).__name__` when `str(exc)` is empty (e.g. `httpx.ReadTimeout("")`).
4. Mapped client timeouts to `status_code=504` and `category=ErrorCategory.TRANSIENT_SERVER`, guaranteeing `is_retryable=True`.

### C. `src/generation/paired.py`
1. Hardened `raw_attempts` extraction in `PairedGenerator.generate_branch` to verify `isinstance(raw_attempts, int)`, preventing `TypeError` when mock backends are used in tests.

### D. `scripts/run_paired_pilot.py`
1. Added `--http-timeout` CLI option (defaulting to 60.0s via `GEMINI_HTTP_TIMEOUT_SECONDS`).
2. Forwarded `http_timeout` into `run_pipeline` execution context.

---

## 4. Experiment Fingerprint Decision & Preservation

### Decision: Transport-Only Parameter vs. Scientific Fingerprint
- **Decision:** Client-side HTTP socket timeout is strictly **execution-level transport metadata**, NOT a scientific generation hyperparameter.
- **Scientific Justification:** The model input prompt text, decoding parameters ($T=0.0$, greedy decoding, `max_tokens=128`, `top_p=1.0`), candidate pool ($K=20$), context window ($N=5$), BM25 retriever, and Cross-Encoder ranker are identical. A response returned at 10 seconds is mathematically identical whether the socket timeout was set to 60 seconds or 20 minutes. A socket timeout is an infrastructure failure mode (equivalent to a dropped TCP connection), not an algorithmic change.
- **Fingerprint Invariant:** `GenerationConfig.compute_fingerprint()` does NOT include transport parameters and remains:
  $$\mathbf{cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680}$$
- **Resumption Invariant:** Because the fingerprint is unchanged, `ResumptionManager` continues the existing run (`pilot_20k_5n_20261027_183528`) seamlessly without configuration drift errors.

---

## 5. Test Suite Verification & Results

A dedicated test suite was authored in [`tests/test_timeout_hardening.py`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_timeout_hardening.py) covering 12 test scenarios:

1. `test_classify_httpx_read_timeout_as_transient_server` — PASSED
2. `test_classify_httpx_connect_timeout_as_transient_server` — PASSED
3. `test_classify_empty_message_timeout_as_transient_server` — PASSED
4. `test_classify_deadline_expired_server_message_as_transient_server` — PASSED
5. `test_gemini_generator_configures_sdk_timeout_in_milliseconds` — PASSED (verified 45,000 ms)
6. `test_gemini_generator_defaults_to_60s_timeout` — PASSED (verified 60.0s)
7. `test_gemini_generator_respects_env_var_override` — PASSED (verified 90.0s)
8. `test_gemini_generator_retries_on_timeout_and_raises_transient_network_error` — PASSED (capped at 3 attempts)
9. `test_paired_generator_captures_timeout_as_provider_error_with_zero_answer` — PASSED (empty answer, zero token leakage)
10. `test_evaluator_skips_ce_branch_when_no_ce_times_out` — PASSED (short-circuited CE)
11. `test_generation_config_fingerprint_preservation` — PASSED (matches `cdfed6b3...`)
12. `test_no_duplicate_records_on_reconciliation` — PASSED (deduplicated by query ID)

### Comprehensive Test Suite Status
Executed full test suite:
`pytest tests/test_timeout_hardening.py tests/test_quota_error_handling.py tests/test_resumption.py tests/test_profile_and_batching.py -q`
**Result:** **45 passed, 1 warning in 43.42s** (100% green).

---

## 6. Zero Live Requests & Record Invariant Confirmation

- **Live Requests:** Strictly **0 live generation requests** were made during this sprint. All tests used unit mocks and offline fixtures.
- **Evaluation Records:** [`data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl) remains untouched with exactly **19 confirmed valid pairs** and 0 duplicate or overwritten entries.
- **Financial Cost:** Strictly **$0.00 USD** incurred.

---

## 7. Batch 11 Query Allocation & Preparation

A dry-run verification (`--dry-run`) was executed for Batch 11:
`python scripts/run_paired_pilot.py --limit 50 --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 11 --profile free_tier --dry-run`

### Resumption Plan
```
============================================================
               RESUMPTION EXECUTION PLAN
============================================================
Total Manifest Queries : 50
Queries to Skip (Valid): 19
Queries to Reprocess   : 3
New Queries to Execute : 28
Net Workload to Run    : 31
Corrupt Lines Fixed    : 0
============================================================

Allocated Queries for Batch 11 (Total: 5):
  [ 1] 5a7b78c35542997c3ec971a9  [REPROCESS (Recovery: 503 retry)]
  [ 2] 5a7c084d5542997c3ec972c8  [REPROCESS (Recovery: 503 retry)]
  [ 3] 5a7d109855429909bec7692f  [REPROCESS (Recovery: cached No-CE + CE retry)]
  [ 4] 5a7d68e25542995f4f402270  [FRESH (Manifest index 22)]
  [ 5] 5a7da0de5542990b8f5039d7  [FRESH (Manifest index 23)]
```

### Detailed Query Target Verification
1. **Query 21 (`5a7d109855429909bec7692f`):** Reuses the disk-persisted No-CE output (`"Unanswerable"`). Requires **only 1 CE generation request** to secure Valid Complete Pair #20.
2. **Query 19 (`5a7b78c35542997c3ec971a9`):** Failed with 503; reprocesses with 60s bounded timeout.
3. **Query 20 (`5a7c084d5542997c3ec972c8`):** Previously hung for 20 minutes; now protected by 60s bounded timeout.
4. **Query 23 (`5a7d68e25542995f4f402270`):** Fresh query (*"Oklahoma State Cowboys are part of what NCAA Division?"*).
5. **Query 24 (`5a7da0de5542990b8f5039d7`):** Fresh query (*"Who was born earlier, Robert Mulligan or James Foley?"*).

---

## 8. Remaining Operational Risks

1. **Provider 503 Spikes:** Google AI Studio may still return `503 UNAVAILABLE` during peak demand hours. However, with the 60s timeout, failed attempts will abort within 60s rather than hanging for 20 minutes.
2. **Free Tier RPM Limit:** Rate limit of 15 Requests Per Minute is mitigated by `--delay 6.0`.
3. **Free Tier Daily Quota:** 20 Requests Per Day limit per project profile is guarded by `--max-http-attempts 20`.

---

## 9. Proposed Batch 11 Command

When authorized, execute Batch 11 with the following command:

```powershell
python scripts/run_paired_pilot.py --limit 50 --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 11 --profile free_tier --delay 6.0 --max-http-attempts 20 --http-timeout 60.0
```

*Execution is completely frozen. No generation requests have been dispatched.*
