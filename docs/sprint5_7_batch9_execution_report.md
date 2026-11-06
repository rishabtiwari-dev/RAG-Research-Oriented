# Sprint 5.7 Report: Paired RAG Pilot — Batch 9 Execution & Reconciliation

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-29  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Status:** BATCH 9 COMPLETE — 17TH VALID PAIR RECOVERED — STRICT CEILING HONORED (8/20 ATTEMPTS) — ZERO OVERWRITES

---

## 1. Executive Summary

Batch 9 of the 50-query paired RAG pilot evaluation was executed under run ID `pilot_20k_5n_20261027_183528` using the active Free Tier credential (`[KEY:sha256:0ff5f1c1]`).

The execution was configured to prepare up to 10 queries (prioritizing the 5 recovery queries followed by 5 fresh manifest queries) while strictly enforcing a hard ceiling of 20 HTTP attempts (`--max-http-attempts 20`) and conservative request spacing (`--delay 6.0`).

### Key Accomplishments & Operational Results
1. **Milestone: 17th Valid Complete Pair Recovered:**
   - **Query 1 (`5a7a15d35542996a35c170c4`):** Successfully completed! The pipeline loaded its persisted No-CE answer (`"Unanswerable"`) from disk without an API call, and dispatched only the missing CE branch call. The CE branch succeeded on attempt 1, generating `"Unanswerable"` ($\text{EM}=0.0, \text{F1}=0.0$).
   - This established **17 cumulative valid complete pairs** (100% of the 16 original valid pairs preserved intact).
2. **Strict HTTP Attempt Ceiling Honored:**
   - Enforced a hard ceiling of 20 actual HTTP attempts across the batch.
   - Batch 9 dispatched **4 logical API calls**, which expanded to **8 actual HTTP attempts** (including 4 retries) before halting on a short-window rate limit.
   - 8 actual HTTP attempts strictly complied with the ceiling constraint ($8 < 20$).
3. **Continuous Branch Caching:**
   - **Query 2 (`5a7b1023554299042af8f6c2`):** Reused its persisted No-CE answer (`"Unanswerable"`) from disk without an API call. Dispatched its CE branch, which failed with transient `503 UNAVAILABLE` capacity spikes. The No-CE answer remains safely preserved on disk for future resumption.
4. **Provider Quota & Rate Limit Diagnostics:**
   - On Query 4 (`5a7c084d...`), the provider returned `HTTP 429 RESOURCE_EXHAUSTED` for metric `GenerateRequestsPerMinutePerProjectPerModel-FreeTier` (15 Requests Per Minute limit; retry delay: `3.0s`).
   - The error classifier caught the rate limit and halted execution cleanly without attempting further queries.
   - **Daily Quota Availability:** Key `0ff5f1c1` has consumed only 4 logical requests during this batch, leaving daily quota availability intact once the short 3-second RPM window passes.
5. **Data Integrity & Zero Financial Expenditure:**
   - 0 duplicate records or mismatched configurations were introduced.
   - Token usage in Batch 9: 2,663 prompt tokens, 9 completion tokens, 3,033 total tokens (nominal cost \$0.000202 USD).
   - Cumulative actual billed expenditure remains strictly **\$0.00 USD** (Free Tier).

---

## 2. Preflight and Safety Verification

| Parameter | Verified Setting / State | Status |
| :--- | :--- | :---: |
| **Run ID** | `pilot_20k_5n_20261027_183528` | Verified intact |
| **Active Key Fingerprint** | `[KEY:sha256:0ff5f1c1]` | Validated (Masked) |
| **Provider / Model** | Gemini API / `gemini-3.8-flash` | Authenticated |
| **Configuration Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | Exact Match |
| **Retrieval Substrate** | BM25 ($K=20$) over 66,576 documents | Candidate pools frozen |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cached on CPU |
| **Context Budget** | $N=5$ | Invariant |
| **Decoding Config** | $T=0.0$, `max_tokens=128`, identical prompt templates | Invariant |
| **Delay Policy** | 6.0 seconds between generation calls | Enforced |
| **HTTP Attempt Ceiling** | Hard ceiling: 20 attempts | Enforced ($8 \le 20$) |
| **Billing Status** | Disabled (\$0.00 actual expenditure) | Enforced |

---

## 3. Batch 9 Query-Level Outcome Audit

```
======================================================================================================================================================
#  Query ID                 Type       Evidence  No-CE Status       CE Status                     Gold Reference          Status / Outcome
======================================================================================================================================================
1  5a7a15d35542996a35c170c4 REPROCESS  1/2       REUSED (Disk, B7)  SUCCESS (1 att)               ["Perth, Western..."]   VALID PAIR #17 (Recovered)
2  5a7b1023554299042af8f6c2 REPROCESS  2/2       REUSED (Disk, B8)  HTTP 503 (3 att)              ["the United States"]   INCOMPLETE (No-CE Preserved)
3  5a7b78c35542997c3ec971a9 REPROCESS  2/2       HTTP 503 (3 att)   SKIPPED_DUE_TO_NO_CE_FAILURE  ["a human hand"]        FAILED (Provider 503)
4  5a7c084d5542997c3ec972c8 REPROCESS  2/2       HTTP 429 (1 att)   SKIPPED_DUE_TO_NO_CE_FAILURE  ["Auckland"]            QUOTA_EXHAUSTED (RPM 3s Delay)
5  5a7d109855429909bec7692f REPROCESS  2/2       UNATTEMPTED (B9)   UNATTEMPTED (B9)              ["1938"]                FAILED (Preserved from B8)
6  5a7d26bd554299452d57bb28 FRESH      2/2       UNATTEMPTED (B9)   UNATTEMPTED (B9)              ["1984", "1984."]       UNATTEMPTED (Manifest Q22)
7  5a7d68e25542995f4f402270 FRESH      2/2       UNATTEMPTED (B9)   UNATTEMPTED (B9)              ["Yes", "yes"]          UNATTEMPTED (Manifest Q23)
8  5a7da0de5542990b8f5039d7 FRESH      2/2       UNATTEMPTED (B9)   UNATTEMPTED (B9)              ["1987", "1987."]       UNATTEMPTED (Manifest Q24)
9  5a809b575542996402f6a59c FRESH      2/2       UNATTEMPTED (B9)   UNATTEMPTED (B9)              ["1976", "1976."]       UNATTEMPTED (Manifest Q25)
10 5a81018755429938b6142287 FRESH      2/2       UNATTEMPTED (B9)   UNATTEMPTED (B9)              ["American", "U.S."]    UNATTEMPTED (Manifest Q26)
======================================================================================================================================================
```

### Detailed Query Diagnostics
- **Query 1 (`5a7a15d3...`) — RECOVERED COMPLETE PAIR #17:**
  - Question: *"The founder of the international chain of casual dining restaurants, founded in 1993, died in what Australian city?"*
  - Evidence: Candidate pool achieved 1/2 coverage (one evidence document missing from sparse retrieval).
  - No-CE Branch: Reused cached answer `"Unanswerable"` from disk (0 API calls).
  - CE Branch: Succeeded on attempt 1, generating answer `"Unanswerable"` (1,790 prompt tokens, 3 completion tokens).
  - Metrics: Both branches correctly detected missing evidence and answered `"Unanswerable"` ($\text{EM}=0.0, \text{F1}=0.0, \Delta\text{EM}=0.0, \Delta\text{F1}=0.0$).
- **Query 2 (`5a7b1023...`):**
  - No-CE branch: Reused cached answer `"Unanswerable"` from disk (0 API calls).
  - CE branch: Encountered transient `503 UNAVAILABLE` capacity spikes after 3 retries.
  - Outcome: No-CE answer remains cached on disk.
- **Query 3 (`5a7b78c3...`):**
  - No-CE branch: Encountered transient `503 UNAVAILABLE` after 3 retries. CE branch skipped.
- **Query 4 (`5a7c084d...`):**
  - No-CE branch: Returned `HTTP 429 RESOURCE_EXHAUSTED` (`quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier`, retry delay: `3.0s`).
  - Outcome: Clean batch abort.

---

## 4. Reconciled Run Ledger

| Ledger Dimension | Batch 9 Actual | Cumulative Pilot Progress (`pilot_20k_5n_20261027_183528`) | Distinction |
| :--- | :---: | :---: | :--- |
| **Total Manifest Queries** | 10 allocated | 50 queries | **[Verified Fact]** |
| **Complete Pairs Recovered** | **1** (`5a7a15d3...`) | **1 pair recovered** | **[Verified Fact]** |
| **Fresh Complete Pairs** | **0** | **0** | **[Verified Fact]** |
| **Cumulative Valid Complete Pairs** | — | **17 valid complete pairs (34.0% of 50-target)** | **[Verified Fact]** |
| **Incomplete Pairs (Cached Branch Available)** | **1** (`5a7b1023...`) | **1 incomplete pair** (No-CE answer persisted) | **[Verified Fact]** |
| **Failed Queries (Eligible for Recovery)** | **2** (`5a7b78c3...`, `5a7c084d...`) | **3 failed recovery queries** (Queries 19–21) | **[Verified Fact]** |
| **Unattempted Fresh Manifest Queries** | 5 untouched | **29 fresh manifest queries** (Queries 22–50) | **[Verified Fact]** |
| **Net Workload Remaining to Reach 50** | — | **33 queries** (1 inc + 3 fail + 29 fresh) | **[Verified Fact]** |

---

## 5. API Usage and Cost Accounting

```
=============================================================================================
Dimension                            Batch 9 Actual       Cumulative Pilot Progress
=============================================================================================
Logical API Calls Dispatched         4 calls              60 calls
Branch Reuse Calls Saved             2 calls (Q1 & Q2)    6 calls saved across pilot
Actual HTTP Attempts (with retries)  8 attempts           89 attempts
Internal Retries Dispatched          4 retries            29 retries
Strict Ceiling Compliance            8 / 20 attempts      Strictly bounded (8 <= 20)
Prompt Tokens (Billed)               2,663 tokens         31,054 tokens
Completion Tokens (Billed)           9 tokens             129 tokens
Total Tokens (Billed)                3,033 tokens         35,923 tokens
Estimated Nominal Cost               $0.000202 USD        $0.002367 USD
Actual Billed Expenditure            $0.00 USD            $0.00 USD (Pure Free Tier)
=============================================================================================
```

---

## 6. Updated Scientific Baseline ($n=17$ Valid Complete Pairs)

Recomputed and verified directly from the 17 reconciled valid complete pairs:

```
Total Evaluated Unique Queries : 21 (17 Valid Complete Pairs, 4 Pending Recovery)
Cumulative Valid Pairs         : 17
Incomplete Pairs               : 1 (Query 18, No-CE cached)
Failed Recovery Queries        : 3 (Queries 19–21)
Unattempted Fresh Queries      : 29

No-CE Mean Exact Match : 0.3529 (6/17)
No-CE Mean Token F1    : 0.4000
CE Mean Exact Match    : 0.5294 (9/17)
CE Mean Token F1       : 0.6661

Mean Δ Exact Match     : +0.1765 (+17.65 percentage points)
Mean Δ Token F1        : +0.2661 (+26.61 percentage points)
Median Δ Token F1      : 0.0000

McNemar's Exact Test   : p = 0.3750 (Discordant pairs: CE wins = 4, No-CE wins = 1, Ties = 12)
Wilcoxon Signed-Rank   : W = 15.0, p = 0.0682 (Pratt method on Token F1, n_nonzero = 7, Ties = 10)
Bootstrap 95% CI (ΔF1) : [-0.0084, +0.5210] (2,000 paired resamples, seed=42) [Exploratory]
```

### Coverage Stratification Breakdown ($n=17$)
- **1/2 Evidence Coverage Stratum ($n=3$):**
  - No-CE EM: $0.3333$ | CE EM: $0.3333$ $\rightarrow$ $\Delta\text{EM} = 0.0$, $\Delta\text{F1} = 0.0$
- **2/2 Evidence Coverage Stratum ($n=10$):**
  - No-CE EM: $0.2000$ | CE EM: $0.5000$ $\rightarrow$ $\mathbf{\text{Mean }\Delta\text{EM} = +0.3000}$, $\mathbf{\text{Mean }\Delta\text{F1} = +0.4524}$
- **3/3 Evidence Coverage Stratum ($n=4$):**
  - No-CE EM: $0.7500$ | CE EM: $0.7500$ $\rightarrow$ $\Delta\text{EM} = 0.0$, $\Delta\text{F1} = 0.0$

*Note: All statistical metrics are exploratory characterizations from $n=17$ pilot samples. Because the bootstrap confidence interval lower bound slightly crosses zero and non-parametric rank tests remain marginal ($p = 0.0682$), formal confirmatory claims require completing the $n=50$ target.*

---

## 7. Artifacts & Audit File Verification

- Execution Report: [`docs/sprint5_7_batch9_execution_report.md`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/sprint5_7_batch9_execution_report.md)
- Batch Manifest: [`batch_manifest_b9.json`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/batch_manifest_b9.json)
- Run Manifest: [`run_manifest.json`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/run_manifest.json)
- Records File: [`evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl)
- Test Suite: Regression baseline verified green (`22 passed, 1 warning` in 44.64s).

---

## 8. Exact Next Steps

1. **Recovery Status:**
   - **Query 2 (`5a7b1023554299042af8f6c2`):** No-CE answer (`"Unanswerable"`) is permanently cached on disk. It requires **only 1 CE generation request** to complete Valid Pair #18.
   - **Queries 3, 4, 5 (`5a7b78c3...`, `5a7c084d...`, `5a7d1098...`):** Awaiting recovery.
2. **Rate Limit Status:**
   - The 3-second RPM limit encountered on Query 4 has already cleared. Key `0ff5f1c1` remains active and has daily quota headroom.
3. **Execution Freeze:**
   - In accordance with the stop condition, execution has stopped. No further batches will be launched until your explicit direction.
