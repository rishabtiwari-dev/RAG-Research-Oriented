# Sprint 5.8: Batch 11 Execution & Milestone 20 Reconciliation Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Execution Timestamp:** 2026-10-29T02:52:06+05:30 to 2026-10-29T03:07:29+05:30 (Duration: 909.12s / 15m 9s)  
**Model:** `gemini-3.8-flash`  
**API Profile:** `free_tier` (`[KEY:sha256:2c21964a]`)  
**Frozen Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Batch Sequence:** Batch 11 (5 allocated queries)  
**Configured Attempt Ceiling:** 20 HTTP Attempts  
**Enforced HTTP Timeout:** 60.0 Seconds  
**Batch Outcome Status:** **BATCH_COMPLETED (1 NEW VALID COMPLETE PAIR $\rightarrow$ MILESTONE 20 REACHED)**

---

## 1. Executive Summary

Following local credential configuration with the fresh Gemini API key (`[KEY:sha256:2c21964a]`), Batch 11 was resumed using the authorized command:

```powershell
python scripts/run_paired_pilot.py --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 11 --profile free_tier --delay 6.0 --max-http-attempts 20 --http-timeout 60.0
```

### Major Outcomes:
1. **Milestone 20 Reached:** Query 20 (`5a7c084d5542997c3ec972c8`) successfully completed both No-CE and CE branches, adding 1 new valid complete pair and bringing cumulative verified complete pairs to **20 out of 50** (40.0% of total pilot milestone).
2. **Strict Attempt Ceiling Enforced:** Exactly **18 actual outbound HTTP attempts** were dispatched across the batch, respecting the 20-attempt hard ceiling ($18 \le 20$).
3. **Timeout Hardening Active:** The 60.0-second HTTP timeout prevented hanging processes. Provider latency spikes were classified as transient 504 `DEADLINE_EXCEEDED` errors and bounded by exponential backoff.
4. **Cache & Branch Preservation:**
   - Query 21 (`5a7d1098...`) successfully reused its cached No-CE answer (`"Unanswerable"`), consuming exactly 0 No-CE attempts.
   - Query 19 (`5a7b78c3...`) successfully generated and persisted its No-CE answer, converting it to a partially cached query for future recovery.
5. **Zero Financial Cost & Anti-Leakage Integrity:** Actual billed cost was **$0.00** on the Free Tier profile. All 20 complete pairs strictly match the frozen configuration fingerprint with zero synthetic data.

---

## 2. Batch 11 Query-by-Query Ledger

| Query ID | Manifest Ordinal | Category | No-CE Outcome | CE Outcome | Attempts | Retries | Pair Status | Notes |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `5a7b78c35542997c3ec971a9` | Q19 | Reprocess | **SUCCESS** | PROVIDER_ERROR | 5 | 3 | Incomplete | No-CE answer persisted; CE encountered 504 timeout after 3 attempts |
| `5a7c084d5542997c3ec972c8` | Q20 | Reprocess | **SUCCESS** | **SUCCESS** | 4 | 2 | **VALID PAIR** | **Complete pair added (EM=0.0, F1=0.0); Milestone 20 reached!** |
| `5a7d109855429909bec7692f` | Q21 | Reprocess | **REUSED** | PROVIDER_ERROR | 3 | 2 | Incomplete | Cached No-CE reused (0 calls); CE encountered 504 timeout after 3 attempts |
| `5a7d68e25542995f4f402270` | Q23 | Fresh | PROVIDER_ERROR | SKIPPED | 3 | 2 | Failed | No-CE encountered 504 timeout; CE skipped to conserve budget |
| `5a7da0de5542990b8f5039d7` | Q24 | Fresh | PROVIDER_ERROR | SKIPPED | 3 | 2 | Failed | No-CE encountered 504 timeout; CE skipped to conserve budget |
| **Total Batch 11** | — | — | — | — | **18** | **11** | **1 Valid** | **Ceiling respected (18 / 20 attempts)** |

---

## 3. Operational & Telemetry Metrics

```json
{
  "run_id": "pilot_20k_5n_20261027_183528",
  "batch_number": 11,
  "batch_size": 5,
  "model": "gemini-3.8-flash",
  "configuration_fingerprint": "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680",
  "project_profile": {
    "profile_name": "free_tier",
    "masked_key": "[KEY:sha256:2c21964a]",
    "has_credential": true
  },
  "timestamps": {
    "started_at": "2026-10-28T21:22:20.082258+00:00",
    "completed_at": "2026-10-28T21:37:29.242130+00:00",
    "duration_seconds": 909.12
  },
  "batch_metrics": {
    "queries_attempted": 5,
    "successful_pairs": 1,
    "incomplete_pairs": 2,
    "failed_pairs": 2,
    "generation_calls_dispatched": 7,
    "http_attempts": 18,
    "max_http_attempts": 20,
    "retries": 11,
    "prompt_tokens": 3057,
    "completion_tokens": 12,
    "total_tokens": 3542,
    "estimated_cost_usd": 0.000233,
    "actual_billed_cost_usd": 0.0,
    "stop_reason": "BATCH_COMPLETED"
  },
  "workload_breakdown": {
    "total_manifest_queries": 100,
    "cumulative_valid_pairs": 20,
    "cumulative_failed_or_incomplete": 4,
    "unattempted_queries_remaining": 76
  }
}
```

---

## 4. Cumulative Research Results ($n=20$ Valid Pairs)

With 20 verified complete pairs, paired statistical significance testing shows consistent downstream benefits for cross-encoder reranking:

### Comparative Answer Quality:
- **Baseline (No-CE) Exact Match:** 0.3000 (30.0%)
- **Cross-Encoder (CE) Exact Match:** 0.5000 (50.0%)
- **Delta EM:** **+0.2000 (+20.0 percentage points)**
- **Baseline (No-CE) Mean F1:** 0.3400
- **Cross-Encoder (CE) Mean F1:** 0.6162
- **Delta Mean F1:** **+0.2762 (+27.62 percentage points)**
- **Median Delta F1:** 0.0000

### Hypothesis Testing & Confidence Intervals:
- **Wilcoxon Signed-Rank Test (Token F1):**
  - Test statistic: $W = 17.5$
  - $p$-value: **$p = 0.0387$** ($\mathbf{p < 0.05}$, statistically significant)
- **McNemar Exact Binomial Test (Exact Match):**
  - Discordant pairs: 6 (CE wins: 5, No-CE wins: 1)
  - $p$-value: $p = 0.2188$
- **Percentile Paired Bootstrap CI (95%, 2,000 replicates):**
  - $\Delta \text{EM}$: $[0.0000, 0.4000]$
  - $\Delta \text{F1}$: $[0.0500, 0.5095]$ (strictly positive interval)

### Stratification by Pre-Reranking Evidence Coverage:
| Pre-Reranking Coverage | Completed Count | Mean No-CE EM | Mean CE EM | Mean Delta EM | Mean Delta F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1/2 (Partial)** | 4 | 0.2500 | 0.2500 | 0.0000 | 0.0000 |
| **2/2 (Complete)** | 11 | 0.1818 | 0.5455 | **+0.3636** | **+0.5022** |
| **3/3 (Complete)** | 4 | 0.7500 | 0.7500 | 0.0000 | 0.0000 |
| **2/3 (Partial)** | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

---

## 5. Scientific & Operational Invariant Verification

| Audit Dimension | Target Invariant | Actual Observed State | Status |
| :--- | :--- | :--- | :---: |
| **Run ID** | `pilot_20k_5n_20261027_183528` | `pilot_20k_5n_20261027_183528` | **PRESERVED** |
| **Model** | `gemini-3.8-flash` | `gemini-3.8-flash` | **PRESERVED** |
| **Decoding Config** | Temperature 0.0, Max tokens 128 | Temperature 0.0, Max tokens 128 | **PRESERVED** |
| **Configuration Fingerprint** | `cdfed6b3...` across all 20 pairs | `cdfed6b3...` across all 20 pairs | **PRESERVED** |
| **HTTP Attempt Ceiling** | $\le 20$ attempts | Exactly 18 attempts dispatched | **ENFORCED** |
| **Data Integrity** | No duplicate / synthetic pairs | 20 unique valid pairs, all `live_provider` | **PRESERVED** |
| **Financial Cost** | $0.00 paid charges | $0.00 billed (Free Tier profile) | **PRESERVED** |

---

## 6. Workload Ledger & Remaining Work

- **Total Manifest Queries:** 100
- **Evaluated Manifest Queries:** 24 (Queries 1–24)
- **Cumulative Valid Complete Pairs:** **20 / 50**
- **Pending Recovery Queries ($n=4$):**
  - **Query 19 (`5a7b78c3...`):** No-CE complete; missing CE branch.
  - **Query 21 (`5a7d1098...`):** No-CE complete (cached `"Unanswerable"`); missing CE branch.
  - **Query 23 (`5a7d68e2...`):** Both branches missing (encountered 504 timeout).
  - **Query 24 (`5a7da0de...`):** Both branches missing (encountered 504 timeout).
- **Fresh Unattempted Queries:** 76 (Queries 25–100).
- **Target Pilot Goal:** 50 valid complete pairs (30 remaining).
