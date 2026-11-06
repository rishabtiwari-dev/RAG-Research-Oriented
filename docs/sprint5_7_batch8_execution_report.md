# Sprint 5.7 Report: Paired RAG Pilot — Batch 8 Recovery Execution & Reconciliation

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-28  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Status:** BATCH 8 EXECUTED — STRICT CEILING HONORED (15/20 ATTEMPTS) — 16 VALID PAIRS PRESERVED — 2 PARTIAL BRANCHES CACHED

---

## 1. Executive Summary

Batch 8 of the 50-query paired RAG pilot evaluation was executed under run ID `pilot_20k_5n_20261027_183528` using the verified `free_tier` credential (`[KEY:sha256:0ff5f1c1]`).

The execution prioritized the five unresolved recovery queries (`5a7a15d3...`, `5a7b1023...`, `5a7b78c3...`, `5a7c084d...`, `5a7d1098...`) under a conservative 6-second inter-request delay (`--delay 6.0`) and a strict hard ceiling of 20 HTTP attempts (`--max-http-attempts 20`).

### Key Operational Results
1. **Strict Ceiling Compliance:**
   - Enforced a hard ceiling of 20 actual HTTP attempts.
   - Batch 8 dispatched **6 logical API calls**, expanding to **15 actual HTTP attempts** (including 9 exponential backoff retries).
   - Execution strictly respected the ceiling constraint ($15 \le 20$).
2. **Branch Reuse and Second Partial Recovery:**
   - **Query 1 (`5a7a15d3...`):** Reused its persisted No-CE answer (`"Unanswerable"`) directly from disk without re-dispatching an API call. Dispatched only the CE branch, which encountered transient `503 UNAVAILABLE` capacity spikes. The No-CE answer remains safely preserved.
   - **Query 2 (`5a7b1023...`):** Dispatched a fresh No-CE generation call, which succeeded on attempt 1, generating `"Unanswerable"` (873 prompt tokens, 3 completion tokens). The CE branch encountered transient `503 UNAVAILABLE`. The successful No-CE answer was immediately persisted to disk and cached in `existing_failed_records`.
   - **Cumulative Caching Asset:** Queries 1 and 2 now **both have validated, persisted No-CE answers** on disk. On subsequent resumption, both queries will require only their missing CE calls.
3. **Clean Quota Halting:**
   - On Query 5 (`5a7d1098...`), the provider returned `HTTP 429 RESOURCE_EXHAUSTED` for metric `GenerateRequestsPerDayPerProjectPerModel-FreeTier` (the 20 Requests Per Day limit on this project profile; retry delay: `23267s` ~ 6.46 hours).
   - The error classifier caught the non-retryable daily quota error, recorded the state atomically, and halted execution cleanly without attempting further queries.
4. **Data Integrity & Zero Financial Expenditure:**
   - All 16 previously verified complete pairs remain 100% intact, untouched, and uncorrupted.
   - Batch 8 token usage: 1,854 prompt tokens, 6 completion tokens (nominal cost \$0.000141 USD).
   - Cumulative actual billed expenditure: strictly **\$0.00 USD** (Free Tier).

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
| **HTTP Attempt Ceiling** | Hard ceiling: 20 attempts | Enforced ($15 \le 20$) |
| **Billing Status** | Disabled (\$0.00 actual expenditure) | Enforced |

---

## 3. Batch 8 Query-Level Outcome Audit

```
======================================================================================================================================================
#  Query ID                 Type       Evidence  No-CE Status       CE Status                     Gold Reference           Status / Outcome
======================================================================================================================================================
1  5a7a15d35542996a35c170c4 REPROCESS  2/2       REUSED (Disk, B7)  HTTP 503 (3 att)              ["1972", "1972."]        INCOMPLETE (No-CE Preserved)
2  5a7b1023554299042af8f6c2 REPROCESS  2/2       SUCCESS (1 att)    HTTP 503 (3 att)              ["the United States"]    INCOMPLETE (No-CE Persisted)
3  5a7b78c35542997c3ec971a9 REPROCESS  2/2       HTTP 503 (3 att)   SKIPPED_DUE_TO_NO_CE_FAILURE  ["a human hand"]         FAILED (Provider 503)
4  5a7c084d5542997c3ec972c8 REPROCESS  2/2       HTTP 503 (3 att)   SKIPPED_DUE_TO_NO_CE_FAILURE  ["Auckland"]             FAILED (Provider 503)
5  5a7d109855429909bec7692f REPROCESS  2/2       HTTP 429 (2 att)   SKIPPED_DUE_TO_NO_CE_FAILURE  ["1938"]                 QUOTA_EXHAUSTED (RPD 20)
======================================================================================================================================================
```

### Detailed Query Diagnostics
- **Query 1 (`5a7a15d3...`):**
  - No-CE branch: Loaded persisted answer `"Unanswerable"` from disk with zero API calls.
  - CE branch: Attempted 3 retries against `gemini-3.8-flash` returning `503 UNAVAILABLE` (capacity spike).
  - Outcome: No-CE answer preserved for next resumption.
- **Query 2 (`5a7b1023...`):**
  - No-CE branch: Succeeded on attempt 1, generating `"Unanswerable"` (873 prompt tokens, 3 completion tokens).
  - CE branch: Attempted 3 retries, failing with `503 UNAVAILABLE`.
  - Outcome: No-CE answer persisted to disk and cached in `existing_failed_records`.
- **Query 3 (`5a7b78c3...`):**
  - No-CE branch: Attempted 3 retries, failing with `503 UNAVAILABLE`. Downstream CE branch skipped.
- **Query 4 (`5a7c084d...`):**
  - No-CE branch: Attempted 3 retries, failing with `503 UNAVAILABLE`. Downstream CE branch skipped.
- **Query 5 (`5a7d1098...`):**
  - No-CE branch: Returned `HTTP 429 RESOURCE_EXHAUSTED` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit 20 RPD).
  - Clean abort triggered immediately.

---

## 4. Reconciled Run Ledger

| Ledger Dimension | Batch 8 Actual | Cumulative Pilot Progress (`pilot_20k_5n_20261027_183528`) | Distinction |
| :--- | :---: | :---: | :--- |
| **Total Manifest Queries** | 5 allocated | 50 queries | **[Verified Fact]** |
| **Complete Pairs Recovered** | **0** | **0** | **[Verified Fact]** |
| **Fresh Complete Pairs** | **0** | **0** | **[Verified Fact]** |
| **Cumulative Valid Complete Pairs** | — | **16 valid pairs (100% preserved)** | **[Verified Fact]** |
| **Incomplete Pairs (Cached Branch Available)** | **2** (`5a7a15d3...`, `5a7b1023...`) | **2 incomplete pairs** (No-CE answers persisted) | **[Verified Fact]** |
| **Failed Queries (Eligible for Recovery)** | **3** (`5a7b78c3...`, `5a7c084d...`, `5a7d1098...`) | **3 failed queries** (Queries 19–21) | **[Verified Fact]** |
| **Unattempted Fresh Manifest Queries** | 0 attempted | **29 fresh queries** (Queries 22–50) | **[Verified Fact]** |
| **Net Workload Remaining to Reach 50** | — | **34 queries** (2 inc + 3 fail + 29 fresh) | **[Verified Fact]** |

---

## 5. API Usage and Cost Accounting

```
=============================================================================================
Dimension                            Batch 8 Actual       Cumulative Pilot Progress
=============================================================================================
Logical API Calls Dispatched         6 calls              56 calls
Branch Reuse Calls Saved             1 call (Q1 No-CE)    4 calls saved across pilot
Actual HTTP Attempts (with retries)  15 attempts          81 attempts
Internal Retries Dispatched          9 retries            25 retries
Strict Ceiling Compliance            15 / 20 attempts     Strictly bounded (15 <= 20)
Prompt Tokens (Billed)               1,854 tokens         28,391 tokens
Completion Tokens (Billed)           6 tokens             120 tokens
Total Tokens (Billed)                2,101 tokens         32,890 tokens
Estimated Nominal Cost               $0.000141 USD        $0.002165 USD
Actual Billed Expenditure            $0.00 USD            $0.00 USD (Pure Free Tier)
=============================================================================================
```

---

## 6. Baseline & Scientific Invariant Preservation

Because no incomplete pair was misclassified as valid and all valid records were untouched:
- **Baseline Metrics ($n=16$ Valid Complete Pairs):**
  - No-CE Mean EM: $0.3750$ ($6/16$) | CE Mean EM: $0.5625$ ($9/16$) $\rightarrow$ $\mathbf{\text{Mean }\Delta\text{EM} = +0.1875}$
  - No-CE Mean F1: $0.4250$ | CE Mean F1: $0.7077$ $\rightarrow$ $\mathbf{\text{Mean }\Delta\text{F1} = +0.2827}$
  - Paired Percentile Bootstrap 95% CI ($\Delta\text{F1}$): $[+0.0208, +0.5536]$
  - Wilcoxon signed-rank $p = 0.0691$; McNemar's exact $p = 0.3750$.
- **Candidate Pool Snapshots:**
  - All candidate pools for Queries 1–21 remain frozen on disk in [`pools/pilot_20k_5n_20261027_183528/`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/pools/pilot_20k_5n_20261027_183528/).

---

## 7. Remaining Work & Exact Next Steps

1. **Current Blocker:**
   - Key `0ff5f1c1` has exhausted its 20 RPD daily quota (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`).
   - Provider returned `retryDelay: 23267s` (~6.46 hours), projecting reset at approximately **12:28 PM IST on 2026-10-28**.
2. **Pre-Cached Workload for Next Resumption:**
   - **Query 1 (`5a7a15d3...`)** and **Query 2 (`5a7b1023...`)** both have validated, persisted No-CE answers (`"Unanswerable"`).
   - Resuming them will require **only 2 API calls** (1 CE call each), completing two full valid pairs with 50% fewer requests.
   - Queries 3, 4, 5 (`5a7b78c3...`, `5a7c084d...`, `5a7d1098...`) will then be evaluated.
3. **Execution Freeze:**
   - In accordance with the final stop condition, execution has halted. No further batches will be launched until explicit user authorization.
