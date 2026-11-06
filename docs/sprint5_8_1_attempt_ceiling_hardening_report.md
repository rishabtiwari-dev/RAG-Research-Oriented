# Sprint 5.8.1: HTTP Attempt Ceiling Hardening & Verification Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Model:** `gemini-3.8-flash`  
**API Profile:** `free_tier` (`[KEY:sha256:0ff5f1c1]`)  
**Frozen Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Cumulative Verified Complete Pairs:** 19 / 50 (100% preserved)  
**Execution Ceiling:** Strict Maximum of 20 Outbound HTTP Attempts per Batch  
**Audit Timestamp:** 2026-10-29T02:11:45+05:30  
**Status:** **PASS — HARDENING COMPLETE & FULLY VERIFIED (OFFLINE)**

---

## 1. Executive Summary

During the Sprint 5.8 preflight verification for Batch 11, a boundary-checking vulnerability was identified: the `--max-http-attempts 20` safeguard was evaluated solely at query loop boundaries in `scripts/run_paired_pilot.py`. Under an adversarial worst-case provider outage (such as repeated HTTP 503 errors), if a batch entered a query when 19 attempts had already elapsed, that query could dispatch up to 6 additional calls (1 initial + 2 retries for No-CE, plus 1 initial + 2 retries for CE), resulting in up to 25 actual HTTP attempts and violating the strict 20-attempt ceiling.

In this Sprint 5.8.1 reliability intervention:
1. A thread-safe, atomic **`AttemptBudget`** was created and integrated into the core generation transport layer.
2. An **outbound dispatch chokepoint** was established in `GeminiGenerator._call_api`, enforcing that budget acquisition occurs immediately before `client.models.generate_content(...)`. Any 21st outbound request is blocked before network dispatch with an `AttemptCeilingExceededError`.
3. Application-level retries, No-CE branches, and CE branches across all queries in a batch now consume from the same shared budget.
4. Cached branches consume exactly 0 attempts.
5. All 19 valid complete pairs and candidate-pool snapshots remain 100% intact.
6. The canonical configuration fingerprint is strictly unchanged (`cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`).
7. 57 automated tests passed cleanly with **zero live API requests** dispatched.

---

## 2. Root Cause Analysis

### Prior Architecture Vulnerability
Prior to this hardening, attempt budgeting was tracked ex-post at the orchestrator query loop level:
```python
# scripts/run_paired_pilot.py (legacy line 511)
if max_http_attempts is not None and http_attempts_count >= max_http_attempts:
    stop_reason = "MAX_HTTP_ATTEMPTS_REACHED"
    break
```
Because this check executed only after `evaluator.evaluate_paired_query` had completed both the No-CE and CE branches (including up to `max_retries=3` for each branch), the attempt count could overshoot:
- Batch enters Query $i$ with `http_attempts_count = 19`.
- Query $i$ No-CE branch runs: Attempt 1 fails (503) $\rightarrow$ Retry 2 fails (503) $\rightarrow$ Retry 3 fails (503) [3 attempts].
- Prior code then skipped CE branch due to No-CE failure, but attempts had reached $19 + 3 = 22$.
- If CE branch had also attempted calls, attempts could have reached $19 + 6 = 25$.

This represented a breach of the strict 20-attempt budget invariant.

---

## 3. Hardening Architecture & Implementation

### 3.1 Custom Exception (`src/exceptions.py`)
Defined `AttemptCeilingExceededError` as a non-retryable subclass of `GenerationError`:
```python
class AttemptCeilingExceededError(GenerationError):
    """Raised when an attempt budget ceiling is reached, preventing further outbound requests.

    Non-retryable within the current batch. Blocks outbound generation calls before dispatch.
    """
    def __init__(
        self,
        message: str = "Attempt budget ceiling reached; further outbound requests blocked.",
        max_attempts: Optional[int] = None,
        attempts_count: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.max_attempts = max_attempts
        self.attempts_count = attempts_count
```

### 3.2 Thread-Safe `AttemptBudget` (`src/generation/attempt_budget.py`)
Constructed `AttemptBudget` with thread-safe atomic tracking:
- `acquire() -> bool`: Atomically checks if `attempts_count < max_attempts`. If so, increments counter and returns `True`. If not, leaves counter untouched and returns `False`.
- `can_attempt() -> bool`: Read-only check for ceiling status without acquisition.
- `remaining_budget`: Returns `max(0, max_attempts - attempts_count)`.
- `to_dict()`: Emits auditable budget snapshot metadata for manifest reporting.

### 3.3 Outbound Dispatch Chokepoint (`src/generation/gemini.py`)
Injected `attempt_budget` into `GeminiGenerator.__init__` and placed the enforcement point directly in front of `client.models.generate_content`:
```python
for attempt in range(1, self.max_retries + 1):
    if self.attempt_budget is not None and not self.attempt_budget.acquire():
        logger.warning(
            "[GeminiGenerator] Outbound HTTP attempt blocked: attempt budget exhausted (%d/%s).",
            self.attempt_budget.attempts_count,
            self.attempt_budget.max_attempts,
        )
        raise AttemptCeilingExceededError(
            f"Attempt budget exhausted ({self.attempt_budget.attempts_count}/{self.attempt_budget.max_attempts}). Outbound HTTP request blocked.",
            max_attempts=self.attempt_budget.max_attempts,
            attempts_count=self.attempt_budget.attempts_count,
        )

    self.total_http_attempts += 1
    self.last_attempts = attempt
    try:
        response = client.models.generate_content(...)
```
**Key guarantees:**
1. If `acquire()` fails, `client.models.generate_content` is **never called**; zero network packets leave the process.
2. `self.total_http_attempts` is not incremented.
3. If an initial attempt fails and the budget is exhausted before a retry, the retry is blocked before dispatch.

### 3.4 Branch & Evaluation Coordination (`src/generation/paired.py`, `src/evaluation/paired_evaluator.py`)
- `PairedGenerator` accepts `attempt_budget` and passes it through to backend instances during resolution.
- `generate_branch` catches `AttemptCeilingExceededError` and returns `GenerationResult(status="ATTEMPT_CEILING_EXCEEDED")` with `http_attempts` reflecting only attempts actually dispatched (0 if blocked before dispatch).
- `PairedEvaluator` sets `record.status = "ATTEMPT_CEILING_EXCEEDED"`, skips the CE branch if No-CE failed, and marks `is_valid_pair = False`.

### 3.5 Orchestrator & Batch Manifest (`scripts/run_paired_pilot.py`)
- Instantiates `attempt_budget = AttemptBudget(max_attempts=max_http_attempts)`.
- Synchronizes `http_attempts_count = attempt_budget.attempts_count`.
- Immediately breaks the batch loop upon detecting `record.status == "ATTEMPT_CEILING_EXCEEDED"` or `not attempt_budget.can_attempt()`.
- Records `max_http_attempts` in `batch_manifest["batch_metrics"]`.

---

## 4. Test Suite & Empirical Verification

A comprehensive test suite was implemented in `tests/test_attempt_ceiling.py` and executed alongside all existing regression suites:

```powershell
pytest tests/test_attempt_ceiling.py tests/test_timeout_hardening.py tests/test_quota_error_handling.py tests/test_resumption.py tests/test_profile_and_batching.py -q
```
**Results:** `57 passed, 1 warning in 35.89s` (100% passing).

### Summary of Targeted Verifications:
| Test Name | Verification Focus | Result |
| :--- | :--- | :---: |
| `test_attempt_budget_basic_accounting` | Atomic acquisition, counter increments, rejection at ceiling | **PASSED** |
| `test_attempt_budget_unlimited` | Unbounded operation when `max_attempts=None` | **PASSED** |
| `test_attempt_budget_reset` | Counter reset and ceiling reconfiguration | **PASSED** |
| `test_attempt_budget_invalid_input` | Rejection of negative `max_attempts` | **PASSED** |
| `test_attempt_budget_thread_safety` | 100 concurrent threads acquiring budget for ceiling=20 $\rightarrow$ exactly 20 acquire | **PASSED** |
| `test_gemini_generator_blocks_before_dispatch` | Zero SDK calls when budget exhausted; `generate_content.call_count == 1` for limit=1 | **PASSED** |
| `test_gemini_generator_retries_share_budget` | Retry 2 blocked before dispatch when budget exhausted on attempt 1 | **PASSED** |
| `test_paired_generator_handles_attempt_ceiling` | Status `"ATTEMPT_CEILING_EXCEEDED"` and diagnostics recorded | **PASSED** |
| `test_paired_evaluator_skips_ce_and_marks_attempt_ceiling` | No-CE failure skips CE branch; zero attempts consumed | **PASSED** |
| `test_cached_branch_consumes_zero_attempts` | Cached No-CE answer consumes 0 attempts; only CE consumes 1 attempt | **PASSED** |
| `test_strict_20_attempt_ceiling_under_worst_case` | 10 failing queries with 3 retries each $\rightarrow$ **exactly 20 calls dispatched, 21st blocked** | **PASSED** |
| `test_configuration_fingerprint_unaffected` | Configuration fingerprint remains exactly `cdfed6b3...` | **PASSED** |

---

## 5. Resumption & Preflight Verification (Batch 11 Dry Run)

Dry-run execution of `scripts/run_paired_pilot.py` was executed to verify compatibility:
```powershell
python scripts/run_paired_pilot.py --run-id pilot_20k_5n_20261027_183528 --resume --dry-run --batch-size 5 --batch-number 11 --profile free_tier
```

### Dry Run Ledger:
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

### Invariants Verified:
1. **Existing Valid Complete Pairs:** 19 (Queries 1–18, 22) skipped and 100% preserved.
2. **Reprocess Workload:** Queries 19, 20, and 21 cleanly prioritized.
3. **Fresh Workload:** Query 23 (`5a7d68e2...`) and Query 24 (`5a7da0de...`) correctly scheduled.
4. **Configuration Fingerprint:** Verified `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`.
5. **Live API Calls:** Zero dispatched ($0.00 cost incurred).

---

## 6. Audit Verdict

| Requirement | Specification | Audited Status |
| :--- | :--- | :---: |
| Shared Attempt Budget | Thread-safe, atomic `AttemptBudget` across all queries | **ENFORCED** |
| Pre-Dispatch Blocking | Outbound request blocked before `generate_content` call | **ENFORCED** |
| Strict 20-Attempt Cap | 21st outbound request blocked under all failure modes | **ENFORCED** |
| Retry Budget Sharing | Application retries share identical batch budget | **ENFORCED** |
| Branch Budget Sharing | No-CE and CE branches share identical batch budget | **ENFORCED** |
| Cached Branch Exemption | Cached branches consume exactly 0 attempts | **ENFORCED** |
| Configuration Immutability | Fingerprint matches `cdfed6b3...` | **ENFORCED** |
| Data Integrity | 19 existing valid pairs preserved | **ENFORCED** |
| Live API Calls | Exactly zero live calls made during Sprint 5.8.1 | **ENFORCED** |

**VERDICT: READY FOR BATCH 11 EXECUTION (AWAITING USER AUTHORIZATION).**
