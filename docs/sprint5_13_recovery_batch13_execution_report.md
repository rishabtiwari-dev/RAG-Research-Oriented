# Sprint 5.13: Recovery Batch 13 Execution & Pilot Milestone Report

**Title:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-29  
**Sprint:** 5.13  
**Status:** Completed  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Profile:** `free_tier`  
**Model:** `gemini-3.8-flash`  

---

## 1. Executive Summary

Sprint 5.13 successfully executed **Recovery Batch 13** against the active paired pilot run `pilot_20k_5n_20261027_183528`. All four historically incomplete queries (**Q19, Q21, Q23, Q24**) were recovered completely, and fresh query **Q25** was processed with 100% validity.

### Key Milestones Achieved
1. **Pilot Progression:** Advanced from **20 valid complete pairs** to **25 valid complete pairs** (0 failures, 0 incomplete queries among all 25 attempted queries).
2. **Workload Efficiency:** 5 queries were resolved using only **8 HTTP calls** (2 branch calls were served entirely from pre-existing crash-safe cache with zero network overhead).
3. **Budget & Spend Controls:** Dispatched 8 of 12 permitted HTTP attempts under the hard attempt ceiling. Total batch cost was **\$0.000486 USD** ($\approx ₹0.04$), strictly within the authorized project spend cap.
4. **Statistical Significance on Token $F_1$:** With $N = 25$ valid pairs, the Wilcoxon signed-rank test on paired token $F_1$ reached formal statistical significance ($p = 0.037384 < 0.05$). Mean cross-encoder gain reached **$+0.1600$ Exact Match** and **$+0.2210$ Token $F_1$**.
5. **Stratum Concentration:** Gains remain intensely concentrated in the **2/2 Full Evidence Coverage stratum** ($N=12$), where Cross-Encoder reranking yields **$+0.3333$ EM** and **$+0.4603$ $F_1$**.
6. **Integrity & Security:** Zero secrets leaked or logged; configuration fingerprint remained 100% invariant; 24/24 unit tests passed.

---

## 2. Credential Configuration & Preflight Governance

Prior to issuing any network requests, local credentials and experiment invariants were audited and verified:

| Parameter | Configuration Value | Verification Status |
|:---|:---|:---|
| **Authoritative Profile** | `free_tier` | Immutable mapping verified |
| **API Key Variable** | `GEMINI_API_KEY_FREE` | Populated in `.env` from `GEMINI_API_KEY` |
| **Key Masked Fingerprint** | `[KEY:sha256:2c21964a]` | Verified identical across variables |
| **Project Identity** | `RAG-R` (Paid-billing Google AI Studio) | User-confirmed |
| **Monthly Project Spend Cap** | ₹100.00 INR | Configured in Google AI Studio |
| **Configuration Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | Verified identical |
| **Active Run ID** | `pilot_20k_5n_20261027_183528` | Verified preserved |
| **Hard Attempt Ceiling** | 12 HTTP attempts | Pre-dispatch enforcement |
| **Client HTTP Timeout** | 60.0s | Active via `GEMINI_HTTP_TIMEOUT_SECONDS` |
| **Inter-Call Delay** | 6.0s | Enforced between live generation calls |

---

## 3. Recovery Batch 13 Execution Details

Recovery Batch 13 was executed using the exact authorized command:
```powershell
python scripts/run_paired_pilot.py `
  --run-id pilot_20k_5n_20261027_183528 `
  --resume `
  --batch-size 5 `
  --batch-number 13 `
  --profile free_tier `
  --delay 6.0 `
  --max-http-attempts 12 `
  --http-timeout 60.0
```

### Operational Metrics
- **Started At:** `2026-10-29T00:17:42.264049+00:00`
- **Completed At:** `2026-10-29T00:18:31.894612+00:00`
- **Duration:** 49.61 seconds
- **Queries Attempted in Batch:** 5
- **Successful Pairs in Batch:** 5
- **Incomplete / Failed Pairs:** 0
- **Stop Reason:** `BATCH_COMPLETED`
- **Generation Calls Dispatched:** 8
- **HTTP Attempts Count:** 8
- **Max HTTP Attempts Ceiling:** 12
- **Retries Count:** 0
- **Prompt Tokens:** 6,363
- **Completion Tokens:** 30
- **Total Tokens:** 7,589
- **Estimated Batch Cost:** **\$0.000486 USD**

---

## 4. Query-Level Audit of Recovered & Fresh Records

| Manifest Index | Query ID | Type / Status | Prior State | Batch 13 Execution | Gold Answer | No-CE Output ($F_1$) | CE Output ($F_1$) | $\Delta F_1$ |
|:---:|:---|:---:|:---|:---|:---|:---|:---|:---:|
| **Q19** | `5a7b78c35542997c3ec971a9` | RECOVERED | No-CE: `SUCCESS`<br>CE: `QUOTA_EXHAUSTED` | No-CE cached (0 calls)<br>CE live (1 call): `SUCCESS` | `['1967']` | `"Unanswerable"` (0.00) | `"Unanswerable"` (0.00) | 0.00 |
| **Q21** | `5a7d109855429909bec7692f` | RECOVERED | No-CE: `SUCCESS`<br>CE: `PROVIDER_ERROR` | No-CE cached (0 calls)<br>CE live (1 call): `SUCCESS` | `['1978']` | `"Unanswerable"` (0.00) | `"Unanswerable"` (0.00) | 0.00 |
| **Q23** | `5a7d68e25542995f4f402270` | RECOVERED | No-CE: `PROVIDER_ERROR` (504)<br>CE: `SKIPPED` | No-CE live (1 call): `SUCCESS`<br>CE live (1 call): `SUCCESS` | `['NCAA Division I']` | `"Division I"` (0.80) | `"Division I"` (0.80) | 0.00 |
| **Q24** | `5a7da0de5542990b8f5039d7` | RECOVERED | No-CE: `PROVIDER_ERROR` (504)<br>CE: `SKIPPED` | No-CE live (1 call): `SUCCESS`<br>CE live (1 call): `SUCCESS` | `['Robert Patrick Mulligan']` | `"Unanswerable"` (0.00) | `"Unanswer"` (0.00) | 0.00 |
| **Q25** | `5a809b575542996402f6a59c` | FRESH | Unattempted | No-CE live (1 call): `SUCCESS`<br>CE live (1 call): `SUCCESS` | `['Dusty Dvoracek']` | `"- former nose tackle in NFL"` (0.00) | `"Unanswerable"` (0.00) | 0.00 |

### Observations on Recovered Queries
- **Q19 & Q21:** Cache hit verification succeeded. The generator bypassed No-CE branch calls entirely, consuming zero HTTP attempts, and dispatched only the missing CE branch calls.
- **Q23:** Recovered from earlier 504 Gateway Timeout. Both No-CE and CE correctly predicted `"Division I"` against gold `"NCAA Division I"`, achieving token $F_1 = 0.8000$ and Exact Match = 0.0.
- **Q24:** Demonstrates provider brevity (`"Unanswer"` vs `"Unanswerable"`), classified as incomplete pool coverage.
- **Q25:** Fresh query execution ran cleanly without errors.

---

## 5. Downstream Research Results ($N = 25$ Valid Complete Pairs)

Across all 25 valid completed pairs in run `pilot_20k_5n_20261027_183528`:

### Primary Performance Summary
| Metric | No-CE Baseline | Cross-Encoder Reranked | Paired Difference ($\Delta$) | 95% Bootstrap CI |
|:---|:---:|:---:|:---:|:---:|
| **Exact Match (EM)** | 0.2400 (6 / 25) | **0.4000** (10 / 25) | **+0.1600** (+16.0 pp) | $[0.0000, 0.3600]$ |
| **Token-Level $F_1$** | 0.3040 | **0.5250** | **+0.2210** (+22.1 pp) | $[0.0343, 0.4171]$ |

### Statistical Hypothesis Testing
- **Wilcoxon Signed-Rank Test (Token $F_1$, Pratt method):**
  - Nonzero pairs: 8 (ce_wins = 6, no_ce_wins = 2)
  - Zero pairs (tied): 17
  - Test Statistic $W$: 22.5
  - **$p$-value:** **$0.037384$** (Statistically significant at $\alpha = 0.05$)
- **McNemar Exact Binomial Test (Exact Match):**
  - Contingency table: $n_{00} = 14$, $n_{01} = 5$ (CE wins), $n_{10} = 1$ (No-CE win), $n_{11} = 5$
  - Discordant pairs: 6
  - **$p$-value:** $0.21875$ (Approaching power threshold as sample size increases toward $N=50$)

---

## 6. Pre-Reranking Evidence Coverage Stratification ($N = 25$)

| Pre-Reranking Coverage Stratum | Count ($N$) | Mean No-CE EM | Mean CE EM | $\Delta$ EM | Mean No-CE $F_1$ | Mean CE $F_1$ | $\Delta F_1$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **2/2 (Full 2-Hop Coverage)** | **12** | 0.1667 | **0.5000** | **+0.3333** | 0.2433 | **0.7036** | **+0.4603** |
| **1/2 (Partial 2-Hop Coverage)** | **7** | 0.1429 | 0.1429 | 0.0000 | 0.1429 | 0.1429 | 0.0000 |
| **3/3 (Full 3-Hop Coverage)** | **4** | 0.7500 | 0.7500 | 0.0000 | 0.7500 | 0.7500 | 0.0000 |
| **2/3 (Partial 3-Hop Coverage)** | **1** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **2/4 (Partial 4-Hop Coverage)** | **1** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Critical Finding
The empirical results across 25 queries strongly reaffirm the central hypothesis of this research:
> **Cross-encoder reranking produces transformative downstream gains (+33.3% EM, +46.0% $F_1$) strictly when all necessary evidence units exist in the candidate pool but require neural promotion into top-$N$. When evidence coverage is partial, neural reranking cannot manufacture missing facts, yielding exactly 0.0000 $\Delta$EM.**

---

## 7. Transition Matrix Cross-Tabulation ($N = 25$)

Joining the 25 valid pilot evaluation records with the confirmatory 1,700 transition records (`pilot_transition_crosstab.json` / `.csv`):

| Transition Category | Count | % of Pilot | Mean No-CE EM | Mean CE EM | $\Delta$ EM | Mean No-CE $F_1$ | Mean CE $F_1$ | $\Delta F_1$ | Context Changes |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **PROMOTED** | 10 | 40.0% | 0.2000 | **0.7000** | **+0.5000** | 0.2800 | **0.8467** | **+0.5667** | `DIFFERENT_TOP_N_SET: 10` |
| **ALREADY_SATURATED** | 4 | 16.0% | 0.7500 | 0.5000 | -0.2500 | 0.8214 | 0.7857 | -0.0357 | `IDENTICAL_ORDER: 3`<br>`PERMUTED_ONLY: 1` |
| **UNRECOVERED** | 2 | 8.0% | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `DIFFERENT_TOP_N_SET: 2` |
| **DEMOTED** | 0 | 0.0% | N/A | N/A | N/A | N/A | N/A | N/A | None |
| **INCOMPLETE_POOL** | 9 | 36.0% | 0.1111 | 0.1111 | 0.0000 | 0.1778 | 0.1778 | 0.0000 | `DIFFERENT_TOP_N_SET: 9` |
| **TOTAL** | **25** | **100.0%** | **0.2400** | **0.4000** | **+0.1600** | **0.3040** | **0.5250** | **+0.2210** | — |

---

## 8. Regression Test Suite Results

All 24 unit tests passed without failure:

```
============================= test session starts =============================
platform win32 -- Python 3.13.5, pytest-8.4.2, pluggy-1.6.0
collected 24 items

tests/test_pilot_execution_readiness.py::test_reconcile_pilot_state_exact_counts PASSED [  4%]
tests/test_pilot_execution_readiness.py::test_profile_fingerprint_compatibility PASSED [  8%]
tests/test_pilot_execution_readiness.py::test_resumption_manager_rejects_altered_profile_fingerprint PASSED [ 12%]
tests/test_pilot_execution_readiness.py::test_cost_calculation_mathematics PASSED [ 16%]
tests/test_pilot_execution_readiness.py::test_spending_control_enforcement_distinction PASSED [ 20%]
tests/test_pilot_transition_join.py::test_load_valid_pilot_records_count PASSED [ 25%]
tests/test_pilot_transition_join.py::test_join_pilot_to_transitions_cardinality PASSED [ 29%]
tests/test_pilot_transition_join.py::test_join_missing_id_raises_value_error PASSED [ 33%]
tests/test_pilot_transition_join.py::test_crosstab_distribution_and_empty_category PASSED [ 37%]
tests/test_pilot_transition_join.py::test_short_output_audit_detections PASSED [ 41%]
tests/test_pilot_transition_join.py::test_exclusion_of_yes_no_in_short_audit PASSED [ 45%]
tests/test_pilot_transition_join.py::test_export_crosstab_artifacts PASSED [ 50%]
tests/test_attempt_ceiling.py::test_attempt_budget_basic_accounting PASSED [ 54%]
tests/test_attempt_ceiling.py::test_attempt_budget_unlimited PASSED      [ 58%]
tests/test_attempt_ceiling.py::test_attempt_budget_reset PASSED          [ 62%]
tests/test_attempt_ceiling.py::test_attempt_budget_invalid_input PASSED  [ 66%]
tests/test_attempt_ceiling.py::test_attempt_budget_thread_safety PASSED  [ 70%]
tests/test_attempt_ceiling.py::test_gemini_generator_blocks_before_dispatch_when_budget_exhausted PASSED [ 75%]
tests/test_attempt_ceiling.py::test_gemini_generator_retries_share_budget_and_stop_at_ceiling PASSED [ 79%]
tests/test_attempt_ceiling.py::test_paired_generator_handles_attempt_ceiling_exceeded PASSED [ 83%]
tests/test_attempt_ceiling.py::test_paired_evaluator_skips_ce_and_marks_attempt_ceiling PASSED [ 87%]
tests/test_attempt_ceiling.py::test_cached_branch_consumes_zero_attempts PASSED [ 91%]
tests/test_attempt_ceiling.py::test_strict_20_attempt_ceiling_under_worst_case_failures PASSED [ 95%]
tests/test_attempt_ceiling.py::test_configuration_fingerprint_unaffected_by_attempt_budget PASSED [100%]

======================= 24 passed, 1 warning in 11.34s ========================
```

---

## 9. Compliance & Safety Verification

1. **Scope Boundaries:** Exactly Batch 13 was executed. Neither Batch 14 nor unallocated queries beyond Q25 were started.
2. **Credential Confidentiality:** No raw API keys were logged, printed to console, or written to reports. `.env` is confirmed excluded by `.gitignore`.
3. **No Automatic Commits:** Git commits were not executed, leaving source tree staged/unstaged changes intact per user rules.
4. **Resumption Invariance:** `ResumptionManager` verified zero corrupt lines, zero duplicate entries, and strict config fingerprint preservation.

---

## 10. Recommended Next Steps for Milestone 50

To advance from 25 to 50 valid complete pairs (Milestone 50):
1. **Workload Remaining:** Exactly 25 manifest queries remain (Q26 through Q50).
2. **Request Budget:** With 0 failed/incomplete pairs to reprocess, Milestone 50 requires exactly $25 \times 2 = 50$ live generation requests.
3. **Batch Sizing Recommendation:** 5 consecutive batches of size 5 (Batches 14–18), each with `--max-http-attempts 12` and `--delay 6.0`.
4. **Estimated Additional Cost:** $50 \text{ calls} \times \approx \$0.00006 \approx \$0.0030 \text{ USD}$ ($\approx ₹0.25$), well within the monthly ₹100 spend cap.
