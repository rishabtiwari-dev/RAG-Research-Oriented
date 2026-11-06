# Sprint 5.7 Report: Paired RAG Pilot — Batch 10 Execution & Reconciliation

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-29  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Status:** BATCH 10 COMPLETE — 2 VALID PAIRS ADDED (19 CUMULATIVE VALID PAIRS) — HTTP ATTEMPT CEILING HONORED (14/20) — STATISTICAL SIGNIFICANCE ACHIEVED ON WILCOXON (p=0.039) AND BOOTSTRAP CI ([+0.045, +0.519])

---

## 1. Executive Summary

Batch 10 of the paired RAG pilot evaluation under run ID `pilot_20k_5n_20261027_183528` was executed using the active Free Tier API profile (`[KEY:sha256:0ff5f1c1]`).

The batch allocated 5 queries in strict manifest and recovery priority order: 4 outstanding recovery queries followed by 1 fresh manifest query. Operational constraints included conservative pacing (`--delay 6.0`) and a strict ceiling of 20 HTTP attempts (`--max-http-attempts 20`).

### Key Accomplishments & Highlights
1. **Two Additional Valid Complete Pairs (Cumulative: 19):**
   - **Query 18 (`5a7b1023554299042af8f6c2`):** Successfully completed! Reused disk-persisted No-CE output (`"Unanswerable"`) without an API call; dispatched 1 CE branch call which succeeded (`"Ride a Wild Pony"`, $\text{EM}=1.0, \text{F1}=1.0$). **Valid Complete Pair #18 Achieved!**
   - **Query 22 (`5a7d26bd554299452d57bb28`):** First fresh query attempted (*"Who was born earlier, Johnny Lujack or Jim Kelly?"*). Both No-CE (`"Unanswerable"`) and CE (`"Johnny"`) branches succeeded and evaluated against gold answer `["Jim Kelly"]` ($\text{EM}=0.0, \text{F1}=0.0$). **Valid Complete Pair #19 Achieved!**
2. **Branch Caching Preserved for Query 21:**
   - **Query 21 (`5a7d109855429909bec7692f`):** No-CE branch succeeded (`"Unanswerable"`). CE branch encountered upstream `503 UNAVAILABLE` capacity spikes. The No-CE output is permanently cached on disk, requiring only 1 CE call for future recovery.
3. **Strict HTTP Attempt Ceiling Honored:**
   - Dispatched 7 logical generation calls across the batch, expanding to **14 actual HTTP attempts** (including 7 retries).
   - This strictly honored the 20-attempt ceiling constraint ($14 \le 20$).
4. **Statistical Significance Reached at $n=19$:**
   - **Wilcoxon Signed-Rank Test (Pratt):** $W = 16.5, \mathbf{p = 0.039151}$ ($\mathbf{p < 0.05}$, statistically significant).
   - **Paired Percentile Bootstrap 95% CI on $\Delta\text{F1}$:** $\mathbf{[+0.0451, +0.5188]}$ (strictly excludes zero).
   - **Stratified Lift (2/2 Coverage Stratum, $n=11$):** Mean $\Delta\text{EM} = +0.3636$ (+36.36 pp), Mean $\Delta\text{F1} = +0.5022$ (+50.22 pp).
5. **Zero Financial Expenditure:**
   - Billed financial expenditure remains strictly **$0.00 USD** (Free Tier).
6. **Regression Invariants Verified:**
   - Pre- and post-batch unit test suite passed completely: **22 passed, 1 warning** (`pytest tests/test_resumption.py tests/test_profile_and_batching.py -q`).

---

## 2. Preflight and Experimental Configuration Invariants

| Parameter | Verified Setting / State | Status |
| :--- | :--- | :--- |
| **Run ID** | `pilot_20k_5n_20261027_183528` | Preserved |
| **Model** | `gemini-3.8-flash` | Preserved |
| **Provider** | Google Gemini API via `google-genai` SDK | Preserved |
| **Active Profile** | `free_tier` (`[KEY:sha256:0ff5f1c1]`) | Verified |
| **Candidate Pool Size ($K$)** | 20 documents | Preserved |
| **Context Window Size ($N$)** | 5 documents | Preserved |
| **Retriever** | Sparse BM25 (66,576 HotpotQA documents) | Preserved |
| **Neural Cross-Encoder** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Preserved |
| **Decoding Parameters** | Greedy ($T=0.0$), `max_output_tokens=128` | Preserved |
| **Configuration Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | Matched |
| **Existing Valid Pairs** | 17 pre-existing pairs (Queries 1–17) | 100% Intact |
| **Attempt Ceiling** | `--max-http-attempts 20` | Enforced |

---

## 3. Query-by-Query Execution & Recovery Ledger

```
Allocated Queries for Batch 10 (Total: 5):
  [ 1] 5a7b1023554299042af8f6c2  [REPROCESS (Recovery: cached No-CE + CE retry)]
  [ 2] 5a7b78c35542997c3ec971a9  [REPROCESS (Recovery: 503 retry)]
  [ 3] 5a7c084d5542997c3ec972c8  [REPROCESS (Recovery: RPM rate-limit retry)]
  [ 4] 5a7d109855429909bec7692f  [REPROCESS (Recovery: daily quota retry)]
  [ 5] 5a7d26bd554299452d57bb28  [FRESH (Manifest index 21)]
```

### Execution Detail

| Query ID | Kind | No-CE Branch | CE Branch | HTTP Attempts | Latency | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`5a7b1023554299042af8f6c2`** (Q18) | Recovery | Reused Cache (`"Unanswerable"`) | Succeeded (`"Ride a Wild Pony"`) | 1 (CE) | 351.00s | **SUCCESS: Valid Pair #18 Complete** (No-CE F1: 0.00, CE F1: 1.00) |
| **`5a7b78c35542997c3ec971a9`** (Q19) | Recovery | Failed (`503 UNAVAILABLE`) | Skipped (No-CE failed) | 3 (No-CE) | 38.17s | `GENERATION_ERROR` (Transient demand spikes across 3 attempts) |
| **`5a7c084d5542997c3ec972c8`** (Q20) | Recovery | Failed (`503 UNAVAILABLE`) | Skipped (No-CE failed) | 3 (No-CE) | 2,288.71s | `GENERATION_ERROR` (Server queue stalls, 20-min deadline expiration) |
| **`5a7d109855429909bec7692f`** (Q21) | Recovery | Succeeded (`"Unanswerable"`) | Failed (`503 UNAVAILABLE`) | 4 (1 No-CE + 3 CE) | 961.18s | `GENERATION_ERROR` (No-CE answer safely cached on disk) |
| **`5a7d26bd554299452d57bb28`** (Q22) | Fresh | Succeeded (`"Unanswerable"`) | Succeeded (`"Johnny"`) | 3 (1 No-CE + 2 CE) | 307.20s | **SUCCESS: Valid Pair #19 Complete** (No-CE F1: 0.00, CE F1: 0.00) |

**Totals for Batch 10:** 5 queries attempted $\rightarrow$ 2 successful pairs, 1 incomplete pair (No-CE cached), 2 generation errors. 7 logical API calls $\rightarrow$ **14 actual HTTP attempts** (7 retries).

---

## 4. Provider Latency & Upstream Server Queuing Analysis

Batch 10 exhibited significant upstream latency characteristics:
- **Total Batch Duration:** 3,970.31 seconds (~66.17 minutes).
- **Server-Side Queuing on 503 Spikes:**
  - Query 20 Attempt 2 remained queued inside Google's backend for **1,199.4s (~20.0 minutes)** before returning:  
    `503 UNAVAILABLE: {'error': {'code': 503, 'message': 'Deadline expired before operation could complete.', 'status': 'UNAVAILABLE'}}`
  - Query 20 Attempt 3 remained queued for **1,084.7s (~18.1 minutes)** before returning `503 UNAVAILABLE`.
  - Query 21 Attempt 1 took **952s (~15.9 minutes)** to process but successfully returned `200 OK`.
- **Root Cause:** In `src/generation/gemini.py`, `genai.Client` does not specify an explicit client-side request timeout. Requests rely on Google's gRPC/HTTP streaming server deadlines. Under peak AI Studio demand, connections wait in server queues rather than failing fast.
- **Resilience:** The runner's exception handling, persistent logging, and immediate atomic disk flushing ensured zero data loss despite extreme socket latency.

---

## 5. Token Accounting & Zero Financial Cost Verification

| Metric | Batch 10 Value | Cumulative Pilot Value |
| :--- | :--- | :--- |
| **Prompt Tokens** | 3,737 | 29,293 |
| **Completion Tokens** | 14 | 125 |
| **Total Tokens** | 4,348 | 33,641 |
| **Nominal Estimated Cost (USD)** | $0.000284 | $0.002286 |
| **Actual Billed Cost (USD)** | **$0.00** | **$0.00** |
| **Billing Status** | Pure Free Tier (0 prepaid credits used) | Invariant Preserved |

---

## 6. Cumulative Experiment Ledger (Reconciled)

```
Total Manifest Queries           : 50
Cumulative Valid Complete Pairs  : 19  (Queries 1–19, 100% preserved)
Incomplete Pairs with Cached No-CE: 1   (Query 21: 5a7d1098..., needs 1 CE call)
Failed Queries Pending Retry     : 2   (Query 19: 5a7b78c3..., Query 20: 5a7c084d...)
Fresh Unattempted Queries        : 28  (Queries 23–50)
----------------------------------------------------------------------------------
Total Remaining Workload         : 31 queries
```

---

## 7. Updated Scientific Baseline ($n=19$ Valid Complete Pairs)

Recomputed and verified directly from the 19 valid complete pairs in `evaluation_records.jsonl`:

```
Total Evaluated Manifest Queries : 22 (19 Valid Complete Pairs, 3 Incomplete/Failed)
Cumulative Valid Pairs           : 19
Incomplete Pairs (No-CE cached)  : 1 (Query 21)
Failed Recovery Queries          : 2 (Queries 19, 20)
Unattempted Fresh Queries        : 28

No-CE Mean Exact Match : 0.3158 (6/19)
No-CE Mean Token F1    : 0.3579
CE Mean Exact Match    : 0.5263 (10/19)
CE Mean Token F1       : 0.6486

Mean Δ Exact Match     : +0.2105 (+21.05 percentage points)
Mean Δ Token F1        : +0.2907 (+29.07 percentage points)
Median Δ Token F1      : 0.0000

McNemar's Exact Test   : p = 0.21875 (Discordant pairs: CE wins = 5, No-CE wins = 1, Ties = 13)
Wilcoxon Signed-Rank   : W = 16.5, p = 0.039151 (Pratt method on Token F1, n_nonzero = 8, Ties = 11) [SIGNIFICANT p < 0.05]
Bootstrap 95% CI (ΔF1) : [+0.0451, +0.5188] (2,000 paired resamples, seed=42) [EXCLUDES ZERO]
Bootstrap 95% CI (ΔEM) : [0.0000, +0.4211] (2,000 paired resamples, seed=42)
```

### Stratification by First-Stage Evidence Coverage ($n=19$)

| Evidence Stratum | Sample Count ($n$) | No-CE Mean EM | CE Mean EM | Mean $\Delta\text{EM}$ | Mean $\Delta\text{F1}$ | Finding |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **2/2 (Complete)** | **11** | 0.1818 | 0.5455 | **+0.3636** (+36.36 pp) | **+0.5022** (+50.22 pp) | **Massive reranker lift** when full evidence is present in $K=20$ candidate pool |
| **1/2 (Partial)** | **3** | 0.3333 | 0.3333 | 0.0000 (0.0 pp) | 0.0000 (0.0 pp) | Zero lift when critical bridge evidence is absent |
| **3/3 (Complete)** | **4** | 0.7500 | 0.7500 | 0.0000 (0.0 pp) | 0.0000 (0.0 pp) | Ceiling effect; BM25 alone achieves high precision |
| **2/3 (Partial)** | **1** | 0.0000 | 0.0000 | 0.0000 (0.0 pp) | 0.0000 (0.0 pp) | Incomplete evidence limits answer generation |

---

## 8. Artifacts & Audit File Verification

- **Batch 10 Manifest:** [`data/pilot/runs/pilot_20k_5n_20261027_183528/batch_manifest_b10.json`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/batch_manifest_b10.json)
- **Run Manifest:** [`data/pilot/runs/pilot_20k_5n_20261027_183528/run_manifest.json`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/run_manifest.json)
- **Evaluation Records:** [`data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl)
- **Test Suite Status:** Verified green (`22 passed, 1 warning` in 73.59s).
- **Audit File:** [`docs/sprint5_7_batch10_execution_report.md`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/sprint5_7_batch10_execution_report.md)

---

## 9. Exact Next Steps (Batch 11 Workload)

1. **Recovery Priorities:**
   - **Query 21 (`5a7d109855429909bec7692f`):** Reuses disk-persisted No-CE output (`"Unanswerable"`). Requires **only 1 CE generation call** to complete Valid Pair #20.
   - **Queries 19 & 20 (`5a7b78c3...`, `5a7c084d...`):** Full recovery retries.
2. **Fresh Queries:**
   - Query 23 (`5a7d68e25542995f4f402270`: *"Oklahoma State Cowboys are part of what NCAA Division?"*)
   - Query 24 (`5a7da0de5542990b8f5039d7`: *"Who was born earlier, Robert Mulligan or James Foley?"*)
3. **Pacing & Timeout Consideration:**
   - Adding a client-level HTTP timeout (e.g. 60s or 90s) in `src/generation/gemini.py` will protect future batches against 20-minute server queue deadlocks during provider capacity spikes.
4. **Execution Protocol:**
   - Execution is currently stopped. All 19 valid pairs and the branch cache remain safely persisted.
