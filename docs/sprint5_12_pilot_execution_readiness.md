# Sprint 5.12: Pilot Execution Readiness and Staged Progression Plan

**Research Title:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** October 29, 2026  
**Status:** Audit Completed (100% Offline, Read-Only, Zero API Calls, $0.00 Spent)  
**Frozen Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Run ID:** `pilot_20k_5n_20261027_183528`

---

## 1. Executive Summary

Sprint 5.12 establishes an auditable execution roadmap for progressing the pilot experiment from the current **20 valid complete pairs** toward the **50-pair milestone** (Milestone 50). All analyses in this sprint are strictly read-only and offline: zero API calls were dispatched, no credentials or billing settings were modified, and $0.00 was spent.

### Core Audit Outcomes
1. **Pilot State Reconciled:**  
   The manifest contains exactly 100 questions. Currently, 20 valid complete pairs exist. Exactly 4 queries are incomplete (Q19, Q21, Q23, Q24). Reusable cached No-CE branches exist for Q19 and Q21.
2. **Workload Budget Confirmed:**  
   Recovering the 4 incomplete queries requires **6 initial HTTP attempts**. Processing the remaining 26 unattempted queries in Milestone 50 (Q25–Q50) requires **52 initial HTTP attempts**. The total initial workload to reach 50 valid pairs is exactly **58 initial HTTP attempts** (conservative planning budget: **73 attempts** with a 25% retry margin).
3. **Profile Routing and Resumption Compatibility:**  
   The runner embeds the CLI profile name into `GenerationConfig.extra_params`, which directly enters the configuration fingerprint hash. Changing the CLI argument to `--profile paid` alters the fingerprint and causes `ResumptionManager` to abort execution with `ConfigurationMismatchError`. To preserve the frozen fingerprint (`cdfed6b3...`) and reuse all 20 valid pairs and cached branches, the runner must retain `--profile free_tier`, with the paid-tier API key loaded via `GEMINI_API_KEY_FREE`.
4. **Credential Limitation:**  
   Local code can verify the presence and syntax of API keys, but cannot verify provider-side billing identity (whether the key belongs to an active, paid Google Cloud project). Provider billing status remains unverified offline.
5. **Cost Projections Grounded in Telemetry:**  
   Provider-reported usage across all 40 completed pilot generations yields a mean prompt token count of $753.25$ and completion count of $3.17$, corresponding to an empirical cost of **$0.0000574 USD** per generation request. Completing Milestone 50 will cost **$0.0033 USD** base, or **$0.0042 USD** with retries.
6. **Spending Controls Evaluated:**  
   The runner enforces a hard outbound HTTP attempt ceiling (`AttemptBudget`), bounded retries, per-request delays, and network timeouts. However, **no pre-request dollar spending cap exists in the codebase**. A request-count ceiling is not a guaranteed dollar ceiling; financial protection is achieved by executing in small, capped batches.

---

## 2. Task 1: Reconcile Pilot State

We inspected `data/pilot/pilot_manifest.json`, `run_manifest.json`, `batch_manifest_b1.json` through `batch_manifest_b12.json`, `evaluation_records.jsonl`, and `src/experiment/resumption.py`.

### Authoritative Query Status Accounting

| Manifest Index | Query ID | Overall Status | No-CE Branch Status | CE Branch Status | Reusable Cache | Initial HTTP Requests | Rationale / Failure Details |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Q1–Q18** | *(18 queries)* | `SUCCESS` | `SUCCESS` | `SUCCESS` | Both | 0 | Valid complete pair; skipped upon resumption. |
| **Q19** | `5a7b78c3...` | `QUOTA_EXHAUSTED` | `SUCCESS` | `QUOTA_EXHAUSTED` | No-CE | **1** | Cached No-CE answer (`"Unanswerable"`). Only CE branch needs generation. |
| **Q20** | `5a7c084d...` | `SUCCESS` | `SUCCESS` | `SUCCESS` | Both | 0 | Valid complete pair; skipped upon resumption. |
| **Q21** | `5a7d1098...` | `GENERATION_ERROR` | `SUCCESS` | `PROVIDER_ERROR` | No-CE | **1** | Cached No-CE answer (`"Unanswerable"`). Only CE branch needs generation. |
| **Q22** | `5a7d26bd...` | `SUCCESS` | `SUCCESS` | `SUCCESS` | Both | 0 | Valid complete pair; skipped upon resumption. |
| **Q23** | `5a7d68e2...` | `GENERATION_ERROR` | `PROVIDER_ERROR` | `SKIPPED` | None | **2** | No-CE failed (504 DEADLINE_EXCEEDED). Both branches must be generated. |
| **Q24** | `5a7da0de...` | `GENERATION_ERROR` | `PROVIDER_ERROR` | `SKIPPED` | None | **2** | No-CE failed (504 DEADLINE_EXCEEDED). Both branches must be generated. |
| **Q25–Q50** | *(26 queries)* | `UNATTEMPTED` | *None* | *None* | None | **52** | 26 new queries $\times$ 2 branches = 52 initial requests. |
| **Q51–Q100**| *(50 queries)* | `UNATTEMPTED` | *None* | *None* | None | **100** | Post-Milestone 50 workload: 50 queries $\times$ 2 branches = 100 requests. |

### Technical Discrepancy & Operational Definitions

To prevent operational ambiguity, we distinguish five distinct accounting concepts:
1. **Initial HTTP Attempts:** The first outbound HTTP call dispatched for an uncompleted branch. Exactly **6** for recovery (Q19 CE, Q21 CE, Q23 No-CE, Q23 CE, Q24 No-CE, Q24 CE) and **52** for Q25–Q50. Total: **58 initial HTTP attempts**.
2. **Retry Attempts:** Subsequent outbound HTTP attempts triggered by transient 5xx/429 errors within `GeminiGenerator._call_api`. Under normal operations with a healthy connection, retries should be 0; under a 25% retry allowance, retries add $\approx 15$ attempts.
3. **Cache Hits:** Successful branch results retrieved directly from historical evaluation records without making any network call. Exactly **2 cache hits** occur during recovery: Q19 No-CE and Q21 No-CE.
4. **Successful Generations:** Individual branch executions that complete with HTTP 200 and return a valid text answer.
5. **Valid Complete Pairs:** Queries where *both* No-CE and CE branches have completed with status `SUCCESS` under identical configuration fingerprints. Currently **20**; reaching Milestone 50 requires adding **30** new valid complete pairs (4 recovered + 26 new).

---

## 3. Task 2: Verify Credential and Profile Routing

We traced credential resolution in `src/generation/profile.py`, configuration fingerprinting in `src/generation/paired.py`, and resumption checks in `src/experiment/resumption.py`.

### 1. Environment Variable Lookup
In `src/generation/profile.py`:
```python
"free_tier": ProjectProfile(
    profile_name="free_tier",
    api_key_env_var="GEMINI_API_KEY_FREE",
    project_id="free-tier-project",
    model_name="gemini-3.8-flash",
    description="Free-tier restricted project profile without prepayment billing.",
)
```
The `free_tier` profile strictly reads `os.getenv("GEMINI_API_KEY_FREE")` (with a fallback to `GEMINI_API_KEY` if the primary variable is unset).

### 2. Paid-Tier Key Routing
A paid-tier Gemini API key can be populated into `GEMINI_API_KEY_FREE`. The Google GenAI SDK client is initialized as:
```python
self._client = genai.Client(api_key=api_key, http_options=http_options)
```
The variable name `GEMINI_API_KEY_FREE` is purely local to the host operating system. The Google GenAI SDK transmits only the raw credential to Google endpoints; it does not transmit the local environment variable name or the string `"free_tier"`. Google's backend identifies the Google Cloud Project and billing tier based on the credential itself.

### 3. Fingerprint Invariance and CLI Profile Switching
In `scripts/run_paired_pilot.py` (lines 211–217):
```python
gen_config = GenerationConfig(
    provider=provider,
    model_name=target_model,
    temperature=0.0,
    max_tokens=128,
    extra_params={"profile": resolved_profile.profile_name} if provider == "gemini" else {},
)
```
Because `resolved_profile.profile_name` is stored in `extra_params`, and `GenerationConfig.compute_fingerprint()` hashes `extra_params`, changing the command-line argument changes the configuration fingerprint:
- Running `--profile free_tier` $\implies \text{extra\_params}=\text{{"profile": "free_tier"}} \implies \text{Fingerprint: } \mathbf{cdfed6b3...}$ (**MATCH**)
- Running `--profile paid` $\implies \text{extra\_params}=\text{{"profile": "paid"}} \implies \text{Fingerprint: } \mathbf{7f625cc7...}$ (**MISMATCH**)

If `--profile paid` is passed, `ResumptionManager.validate_or_init_run()` rejects resumption with:
```
ConfigurationMismatchError: Unsafe resumption rejected! Configuration drift detected in ...:
  - Generation config fingerprint mismatch: existing='cdfed6b3...', current='7f625cc7...'
```
Consequently, **the CLI argument must remain `--profile free_tier`**.

### 4. Cache Reusability
Existing cached responses in `evaluation_records.jsonl` are keyed by query ID, pool hash, and generation configuration fingerprint (`cdfed6b3...`). As long as `--profile free_tier` is maintained, all 20 valid complete pairs and the 2 cached No-CE responses remain 100% reusable.

### 5. Local Credential Verification Limitations
Local code executes:
```python
ProfileManager.verify_profile_readiness(profile, expected_model="gemini-3.8-flash")
```
This check verifies only:
1. That the environment variable is populated and non-empty.
2. That the credential produces a valid masked SHA-256 prefix (e.g. `[KEY:sha256:2c21964a]`).
3. That the configured model name matches `"gemini-3.8-flash"`.

**Limitation:** It is impossible to determine locally whether the configured key belongs to an active paid billing account, what spending limits or quota tiers are active, or whether daily quotas are currently exhausted. **Provider-side billing identity cannot be verified locally and remains unverified offline.**

---

## 4. Task 3: Pricing and Cost Assumptions

### 1. Empirical Token Usage Telemetry
Across all 40 completed generation records in `evaluation_records.jsonl` (20 valid pairs $\times$ 2 branches):

| Metric | Prompt Tokens | Completion Tokens | Total Tokens |
| :--- | :---: | :---: | :---: |
| **Mean** | **753.25** | **3.17** | **871.70** |
| **Median** | 711.00 | 3.00 | 828.00 |
| **Minimum** | 476 | 1 | 579 |
| **Maximum** | 1,310 | 12 | 1,434 |
| **Standard Deviation** | 181.10 | 2.27 | 183.68 |

*Source of truth:* These counts are **provider-reported usage** extracted directly from `response.usage_metadata` (`prompt_token_count`, `candidates_token_count`, `total_token_count`) returned by the Google GenAI SDK. They are not application-side estimates.

### 2. Pricing Parameters
From `src/generation/profile.py` (`PRICING_GEMINI_FLASH`):
- Prompt tokens: $\$0.075\text{ per }1,000,000\text{ tokens}$ ($\$0.000000075\text{ / token}$)
- Completion tokens: $\$0.300\text{ per }1,000,000\text{ tokens}$ ($\$0.000000300\text{ / token}$)

$$\text{Cost}_{\text{call}} = (753.25 \times 0.000000075) + (3.17 \times 0.000000300) = \mathbf{\$0.00005744\text{ USD}}$$

### 3. Recalculated Cost Projections

| Workload Component | Initial HTTP Requests | Expected Prompt Tokens | Expected Completion Tokens | Base Estimated Cost (USD) | 25% Retry Allowance Requests | Conservative Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recovery Workload (Q19, Q21, Q23, Q24)** | 6 | 4,520 | 19 | $\$0.00035$ | 8 | **$\$0.00046$** |
| **Ten New Questions (20 branches)** | 20 | 15,065 | 63 | $\$0.00115$ | 25 | **$\$0.00144$** |
| **Remaining Milestone 50 Workload (Q19–Q50)** | 58 | 43,689 | 184 | $\$0.00333$ | 73 | **$\$0.00419$** |
| **Full Manifest Remaining (Q19–Q100)** | 158 | 119,014 | 502 | $\$0.00908$ | 200 | **$\$0.01149$** |

*Pricing Uncertainty Warning:* While the rate of $\$0.075 / \$0.30\text{ per 1M tokens}$ is documented in `src/generation/profile.py`, Google Cloud pricing schedules can change. This pricing model must be cross-checked against official Google Cloud pricing before enabling high-volume commercial billing.

---

## 5. Task 4: Proposed Batch Execution Plan

Execution toward Milestone 50 should be structured in four discrete, gated stages. **No stage may proceed automatically without human inspection and checkpoint review.**

```
+----------------------------------------------------------------------------------------------------+
| STAGE 1: Recovery Batch 13 (Q19, Q21, Q23, Q24)                                                    |
| Initial Requests: 6 | Attempt Ceiling: 12 | Expected Valid: 4 -> Cumulative: 24                    |
+----------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+----------------------------------------------------------------------------------------------------+
| STAGE 2: Checkpoint Review 1 (Offline Audit)                                                       |
| Verify exactly 24 valid pairs in evaluation_records.jsonl | Verify $0.0004 spend                   |
+----------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+----------------------------------------------------------------------------------------------------+
| STAGE 3: Pilot Batch 14 (Q25 to Q34 - 10 New Questions)                                            |
| Initial Requests: 20 | Attempt Ceiling: 25 | Expected Valid: 10 -> Cumulative: 34                  |
+----------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+----------------------------------------------------------------------------------------------------+
| STAGE 4: Checkpoint Review 2 (Offline Audit & Review)                                              |
| Verify exactly 34 valid pairs | Verify token distribution and error logs                           |
+----------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+----------------------------------------------------------------------------------------------------+
| STAGE 5: Pilot Batches 15 & 16 to Milestone 50                                                     |
| Batch 15 (Q35-Q44, 20 reqs) -> 44 valid pairs | Batch 16 (Q45-Q50, 12 reqs) -> 50 valid pairs      |
+----------------------------------------------------------------------------------------------------+
```

### Detailed Stage Specifications

#### Stage 1 — Recovery Batch 13 (Incomplete Queries Q19, Q21, Q23, Q24)
- **Target Workload:** Recover incomplete queries Q19, Q21, Q23, and Q24.
- **Maximum Initial Requests:** 6.
- **Cache Hits:** 2 (Q19 No-CE, Q21 No-CE).
- **HTTP Attempt Budget (`--max-http-attempts`):** 12 (permits up to 6 retries across the 6 initial calls).
- **Batch Size:** 5 queries.
- **Delay:** 6.0 seconds.
- **Expected Completed Pairs:** 4 newly completed pairs ($\text{Cumulative} = 24$).
- **Stop Conditions:**
  - All 4 incomplete queries processed.
  - Hard attempt budget exhausted (12 attempts).
  - Quota exhaustion (HTTP 429 RESOURCE_EXHAUSTED) or Authentication failure (HTTP 401/403) $\implies$ Immediate abort.
- **Validation Criteria:** Check `batch_manifest_b13.json` and ensure valid pairs count reaches 24 with 0 corrupt lines.

#### Stage 2 — Checkpoint Review 1
- **Activity:** Read-only inspection of `data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`.
- **Validation:** Confirm all 4 recovery queries have `status == "SUCCESS"`, `is_valid_pair == True`, and valid answers. Verify batch cost $\le \$0.0005\text{ USD}$.
- **Gate:** If any recovery query fails, halt and diagnose before dispatching new queries.

#### Stage 3 — Pilot Batch 14 (New Questions Q25 through Q34)
- **Target Workload:** 10 new questions from `pilot_manifest.json` (Indices 25–34).
- **Maximum Initial Requests:** 20 ($10 \times 2$).
- **HTTP Attempt Budget (`--max-http-attempts`):** 25 (permits up to 5 retries across 20 calls).
- **Batch Size:** 10 queries.
- **Delay:** 6.0 seconds.
- **Expected Completed Pairs:** 10 newly completed pairs ($\text{Cumulative} = 34$).
- **Stop Conditions:**
  - 10 queries completed.
  - Attempt budget exhausted (25 attempts).
  - Fatal provider error or quota exhaustion.
- **Validation Criteria:** Confirm cumulative valid complete pairs reaches 34. Verify batch cost $\le \$0.0015\text{ USD}$.

#### Stage 4 — Checkpoint Review 2
- **Activity:** Recompute downstream metrics on the 34 valid pairs using `src/experiment/pilot_transition_join.py`.
- **Validation:** Confirm prompt and completion token counts match expected distributions ($750 \pm 200$ prompt tokens). Inspect for any short-output truncations.

#### Stage 5 — Progression to Milestone 50 (Batches 15 & 16)
- **Batch 15 (Q35 through Q44):** 10 questions, 20 initial requests, `--max-http-attempts 25`. Target: 44 valid pairs.
- **Checkpoint Review 3:** Verify 44 valid pairs.
- **Batch 16 (Q45 through Q50):** 6 questions, 12 initial requests, `--max-http-attempts 16`. Target: 50 valid complete pairs.
- **Final Milestone 50 Audit:** Complete statistical evaluation report.

---

## 6. Task 5: Evaluation of Spending Controls

We inspected `scripts/run_paired_pilot.py`, `src/generation/attempt_budget.py`, and `src/generation/gemini.py` to evaluate implemented vs. missing spending controls.

### Control Implementation Matrix

| Control Dimension | Implementation Status | Mechanism / Code Location | Test Coverage | Operational Guarantee |
| :--- | :---: | :--- | :---: | :--- |
| **Hard HTTP-Attempt Ceiling** | **IMPLEMENTED** | `AttemptBudget` in `src/generation/attempt_budget.py`; checked in `GeminiGenerator._call_api` before each outbound request. | `tests/test_attempt_ceiling.py` | **GUARANTEED.** Outbound HTTP calls strictly blocked when budget is exhausted. |
| **Retry Limit** | **IMPLEMENTED** | `max_retries = 3` in `GeminiGenerator._call_api` and `GenerationConfig`. Bounded exponential backoff. | `tests/test_attempt_ceiling.py` | **GUARANTEED.** No single call can exceed 3 retries; shared attempt budget bounds total. |
| **Request Delay** | **IMPLEMENTED** | `time.sleep(delay_between_queries)` in `scripts/run_paired_pilot.py` (default 6.0s). | `tests/test_profile_and_batching.py` | **GUARANTEED.** Enforces $\le 10\text{ queries/min}$, avoiding burst rate-limit spikes. |
| **Timeout Protection** | **IMPLEMENTED** | `google.genai.types.HttpOptions(timeout=timeout_ms)` via `--http-timeout 60.0`. | `tests/test_timeout_hardening.py` | **GUARANTEED.** Socket operations abort after 60s, preventing indefinite process hangs. |
| **Pre-Request Dollar Spending Budget** | **NOT IMPLEMENTED** | Cost is computed *post hoc* at batch completion (`compute_cost_usd`). No pre-request dollar cap exists. | **NONE** | **NOT GUARANTEED.** The application cannot halt execution based on dollar thresholds. |

### Critical Distinction: Attempt Ceiling vs. Dollar Ceiling
A hard attempt ceiling of 20 requests is **not** an algorithmic guarantee against exceeding $1.00 USD. If prompt token lengths were unbounded, an individual request could theoretically incur higher costs.  
However, in this experimental protocol:
- Context is strictly bounded to $K=20$ passages ($\approx 500\text{ to }1,300\text{ tokens}$).
- Max completion tokens is strictly clamped to $128$ tokens.
- At official rates, 20 requests cost at most $\approx \$0.0015\text{ USD}$.
- Exceeding $\$1.00\text{ USD}$ would require over **17,000 requests**, which is impossible under `--max-http-attempts 20` or `--max-http-attempts 25`.

**Conclusion:** Although an algorithmic pre-request dollar cap is not implemented, the combination of small batch sizes, strict `AttemptBudget` ceilings, and human checkpoint reviews provides airtight financial safety.

---

## 7. Automated Test Suite Results

We executed the local test suite validating all readiness, reconciliation, and control invariants:

```powershell
pytest tests/test_pilot_execution_readiness.py tests/test_pilot_transition_join.py tests/test_attempt_ceiling.py -v
```

### Execution Results
- `tests/test_pilot_execution_readiness.py`: **5 passed** (reconciliation counts, fingerprint compatibility, resumption drift detection, cost mathematics, attempt budget properties).
- `tests/test_pilot_transition_join.py`: **7 passed** (join integrity, empty subgroup handling, short-output detection, yes/no filtering, artifact export).
- `tests/test_attempt_ceiling.py`: **12 passed** (strict 20-attempt ceiling under worst-case failures, pre-dispatch blocking, thread safety, retry budget sharing).
- **Total:** **24 passed, 0 failed, 1 warning** (Pydantic model validator warning in external SDK).

---

## 8. Authoritative Readiness Verdict and Execution Status

### Verdict: **CONDITIONAL GO FOR STAGE 1 (RECOVERY BATCH 13)**

Live pilot execution is ready for authorization under the following binding constraints:
1. **Command Syntax:** Execute Recovery Batch 13 with `--profile free_tier` to preserve fingerprint `cdfed6b3...`:
   ```powershell
   python scripts/run_paired_pilot.py --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 13 --profile free_tier --delay 6.0 --max-http-attempts 12 --http-timeout 60.0
   ```
2. **Key Placement:** Ensure the active API key is set in `GEMINI_API_KEY_FREE`.
3. **Execution Gate:** Do not proceed to Batch 14 until Checkpoint Review 1 confirms 24 valid complete pairs.

### Sprint 5.12 Compliance Ledger
- **API calls made:** 0
- **Billing or credentials changed:** No
- **Actual spend during this sprint:** $0.00
- **Readiness for live execution:** Fully prepared and tested offline; requires separate user authorization before dispatching live requests.
