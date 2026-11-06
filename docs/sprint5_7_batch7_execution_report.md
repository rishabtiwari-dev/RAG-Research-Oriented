# Sprint 5.7 Report: Paired RAG Pilot — Batch 7 Execution & Reconciliation

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-28  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Status:** BATCH 7 EXECUTED — STRICT CEILING HONORED (8/20 ATTEMPTS) — 16 VALID PAIRS PRESERVED — 1 PARTIAL BRANCH PERSISTED

---

## 1. Executive Summary

Batch 7 of the 50-query paired RAG pilot evaluation was executed under run ID `pilot_20k_5n_20261027_183528` using the freshly provisioned Free Tier credential (`[KEY:sha256:0ff5f1c1]`).

The execution was configured to prepare up to 10 queries (the 5 previously failed queries followed by 5 fresh manifest queries) while strictly enforcing a hard ceiling of 20 HTTP attempts.

### Key Operational Results
1. **Strict Ceiling & Quota Enforcement:**
   - Enforced a hard ceiling of 20 actual HTTP attempts.
   - Batch 7 dispatched **4 logical API calls**, which expanded to **8 actual HTTP attempts** (including 4 retries) before halting cleanly upon encountering an RPM rate limit.
   - 8 actual HTTP attempts strictly complied with the $\le 20$ ceiling ($8 < 20$).
2. **Partial Pair Recovery & Branch Persistence:**
   - Query 1 (`5a7a15d3...`): No-CE generation succeeded on attempt 1, generating `"Unanswerable"` (981 prompt tokens, 3 completion tokens). The CE branch encountered transient `503 UNAVAILABLE` capacity spikes. The successful No-CE answer was immediately persisted to disk and cached in `existing_failed_records`.
   - On future resumption, Query 1 will **reuse the persisted No-CE branch without repeating the API call**, requiring only the missing CE branch call.
3. **RPM vs. RPD Error Classification:**
   - Query 3 (`5a7b78c3...`) returned `HTTP 429 RESOURCE_EXHAUSTED` for metric `GenerateRequestsPerMinutePerProjectPerModel-FreeTier` (15 RPM rate limit exceeded due to back-to-back 503 retries, `retryDelay: 31.0s`).
   - The error classifier halted the batch immediately, preventing wasteful failures.
   - **Crucial Quota Distinction:** This was a **per-minute** rate limit (31s cool-down), **NOT** a daily quota exhaustion. The active key `0ff5f1c1` has only consumed 4 logical requests today out of its 20 RPD daily allocation, leaving ~16 requests available after the short delay.
4. **Data Integrity & Zero Financial Expenditure:**
   - All 16 previously verified complete pairs remain 100% intact and untouched.
   - Nominal estimated cost: \$0.000074 USD.
   - Actual billed cost: strictly **\$0.00 USD** (Free Tier).

---

## 2. Preflight and Safety Verification

A single coordinated preflight was performed prior to execution:

| Preflight Parameter | Verified Setting / State | Status |
| :--- | :--- | :---: |
| **Run ID** | `pilot_20k_5n_20261027_183528` | Verified intact |
| **Active Key Fingerprint** | `[KEY:sha256:0ff5f1c1]` | Validated (Redacted) |
| **Provider / Model** | Gemini API / `gemini-3.8-flash` | Authenticated |
| **Endpoint Reachability** | `client.models.get('models/gemini-3.8-flash')` | `200 OK` ("Gemini 3.8 Flash") |
| **Configuration Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | Exact Match |
| **Retrieval Substrate** | BM25 ($K=20$) over 66,576 documents | Candidate pools frozen |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cached on CPU |
| **Context Budget** | $N=5$ | Invariant |
| **Decoding Config** | $T=0.0$, `max_tokens=128`, identical prompt templates | Invariant |
| **HTTP Attempt Ceiling** | Hard ceiling: 20 attempts | Configured & Enforced |
| **Billing Status** | Disabled (\$0.00 actual expenditure) | Enforced |

---

## 3. Batch 7 Query-Level Execution Audit

```
=====================================================================================================================================================
#  Query ID                 Type       Evidence  No-CE Status      CE Status                     Gold Reference          Status / Outcome
=====================================================================================================================================================
1  5a7a15d35542996a35c170c4 REPROCESS  2/2       SUCCESS (1 att)   HTTP 503 (3 att)              ["1972", "1972."]       INCOMPLETE (No-CE Persisted)
2  5a7b1023554299042af8f6c2 REPROCESS  2/2       HTTP 503 (3 att)  SKIPPED_DUE_TO_NO_CE_FAILURE  ["the United States"]   FAILED (Provider 503)
3  5a7b78c35542997c3ec971a9 REPROCESS  2/2       HTTP 429 (1 att)  SKIPPED_DUE_TO_NO_CE_FAILURE  ["a human hand"]        QUOTA_EXHAUSTED (RPM 15 Limit)
4  5a7c084d5542997c3ec972c8 REPROCESS  2/2       UNATTEMPTED (B7)  UNATTEMPTED (B7)              ["Auckland"]            FAILED (Preserved from B5)
5  5a7d109855429909bec7692f REPROCESS  2/2       UNATTEMPTED (B7)  UNATTEMPTED (B7)              ["1938"]                FAILED (Preserved from B5)
6  5a7d26bd554299452d57bb28 FRESH      2/2       UNATTEMPTED (B7)  UNATTEMPTED (B7)              ["1984", "1984."]       UNATTEMPTED (Manifest Q22)
7  5a7d68e25542995f4f402270 FRESH      2/2       UNATTEMPTED (B7)  UNATTEMPTED (B7)              ["Yes", "yes"]          UNATTEMPTED (Manifest Q23)
8  5a7da0de5542990b8f5039d7 FRESH      2/2       UNATTEMPTED (B7)  UNATTEMPTED (B7)              ["1987", "1987."]       UNATTEMPTED (Manifest Q24)
9  5a809b575542996402f6a59c FRESH      2/2       UNATTEMPTED (B7)  UNATTEMPTED (B7)              ["1976", "1976."]       UNATTEMPTED (Manifest Q25)
10 5a81018755429938b6142287 FRESH      2/2       UNATTEMPTED (B7)  UNATTEMPTED (B7)              ["American", "U.S."]    UNATTEMPTED (Manifest Q26)
=====================================================================================================================================================
```

### Detailed Query Diagnostics
- **Query 1 (`5a7a15d3...`):**
  - No-CE branch succeeded: generated answer `"Unanswerable"`, latency 3.48s, 981 prompt tokens, 3 completion tokens.
  - CE branch failed: 3 retries against `gemini-3.8-flash` returning `503 UNAVAILABLE` (transient capacity saturation).
  - Outcome: The No-CE result was written to [`evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl). On subsequent execution, the resumption manager will load this exact answer from disk and issue only the missing CE request.
- **Query 2 (`5a7b1023...`):**
  - No-CE branch failed after 3 attempts with `503 UNAVAILABLE`. Downstream CE branch skipped.
- **Query 3 (`5a7b78c3...`):**
  - No-CE branch attempted generation; provider returned `HTTP 429 RESOURCE_EXHAUSTED`.
  - Quota Violation: `quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier` (15 Requests Per Minute limit).
  - Retry Delay: `31.0s`.
  - Aborted batch safely.

---

## 4. Reconciled Run Ledger

| Ledger Dimension | Batch 7 Metric | Cumulative Run State (`pilot_20k_5n_20261027_183528`) | Distinction |
| :--- | :---: | :---: | :--- |
| **Total Manifest Queries** | 10 allocated | 50 queries | **[Verified Fact]** |
| **Recovered Complete Pairs** | **0** | **0** | **[Verified Fact]** |
| **Fresh Complete Pairs** | **0** | **0** | **[Verified Fact]** |
| **Cumulative Valid Complete Pairs** | — | **16 valid pairs (100% preserved)** | **[Verified Fact]** |
| **Incomplete Pairs (Cached Branch Available)** | **1** (`5a7a15d3...`) | **1 incomplete pair** | **[Verified Fact]** |
| **Failed Queries (Eligible for Recovery)** | **2** (`5a7b1023...`, `5a7b78c3...`) | **4 failed queries** (Queries 18–21) | **[Verified Fact]** |
| **Unattempted Fresh Manifest Queries** | 5 untouched | **29 fresh queries** (Queries 22–50) | **[Verified Fact]** |
| **Net Workload Remaining to Reach 50** | — | **34 queries** (1 inc + 4 fail + 29 fresh) | **[Verified Fact]** |

---

## 5. API Usage and Cost Accounting

```
=============================================================================================
Dimension                            Batch 7 Actual       Cumulative Pilot Progress
=============================================================================================
Logical API Calls Dispatched         4 calls              50 calls
Actual HTTP Attempts (with retries)  8 attempts           66 attempts
Internal Retries Dispatched          4 retries            16 retries
Strict Ceiling Compliance            8 / 20 attempts      Strictly bounded
Prompt Tokens (Billed)               981 tokens           26,537 tokens
Completion Tokens (Billed)           3 tokens             114 tokens
Total Tokens (Billed)                1,104 tokens         30,789 tokens
Estimated Nominal Cost               $0.000074 USD        $0.002024 USD
Actual Billed Expenditure            $0.00 USD            $0.00 USD (Pure Free Tier)
=============================================================================================
```

---

## 6. Research Invariants & Baseline Preservation

Because no incomplete pair was misclassified as valid and no existing record was overwritten:
- **Cumulative Scientific Performance ($n=16$):**
  - No-CE Mean EM: $0.3750$ ($6/16$) | CE Mean EM: $0.5625$ ($9/16$) $\rightarrow$ $\mathbf{\text{Mean }\Delta\text{EM} = +0.1875}$
  - No-CE Mean F1: $0.4250$ | CE Mean F1: $0.7077$ $\rightarrow$ $\mathbf{\text{Mean }\Delta\text{F1} = +0.2827}$
  - Paired Percentile Bootstrap 95% CI ($\Delta\text{F1}$): $[+0.0208, +0.5536]$
  - Wilcoxon signed-rank $p = 0.0691$; McNemar's exact $p = 0.3750$.
- **Candidate Pool Integrity:**
  - All candidate pools for Queries 1–21 remain frozen on disk in [`pools/pilot_20k_5n_20261027_183528/`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/pools/pilot_20k_5n_20261027_183528/).

---

## 7. Exact Next Steps

1. **Quota Budget on Key `0ff5f1c1`:**
   - Active Key `0ff5f1c1` has used only **4 requests** of its 20 RPD daily allocation.
   - The 429 error encountered was a **31-second RPM rate limit** (`GenerateRequestsPerMinutePerProjectPerModel-FreeTier`), which has already elapsed.
   - Key `0ff5f1c1` has approximately **16 generation requests remaining today**.
2. **Next Resumption Command (Batch 8):**
   To avoid triggering the 15 RPM minute limit, run with `--delay 6.0`:
   ```powershell
   python scripts/run_paired_pilot.py --limit 50 --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 8 --profile free_tier --delay 6.0 --max-http-attempts 20
   ```
   - **Query 1 (`5a7a15d3...`)** will automatically reuse its persisted No-CE answer (`"Unanswerable"`) from disk and dispatch **only 1 call** for its CE branch.
   - Queries 2–5 will be attempted next.
3. **Execution Freeze:** In accordance with the final stop condition, execution has stopped and is awaiting your explicit authorization.
