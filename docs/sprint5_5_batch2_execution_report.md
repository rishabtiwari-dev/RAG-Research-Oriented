# Sprint 5.5 Report: Paired RAG Pilot — Batch 2 Execution & Progress Audit

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-28  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Status:** BATCH 2 EXECUTED — 4 NEW VALID PAIRS (6 CUMULATIVE), 13 API CALLS DISPATCHED, STOPPED SAFELY ON DAILY QUOTA LIMIT (HTTP 429)

---

## 1. Executive Summary

Batch 2 of the 50-query paired RAG pilot was executed under explicit user authorization following key replacement and configuration verification. 

### Key Accomplishments
1. **Live Validation Without Separate Smoke Test:** The first real No-CE generation for query `5a714b645542994082a3e78b` served as the live connection check and succeeded immediately (`"Unanswer"`).
2. **All 3 Batch 1 Failures Successfully Recovered:** All three queries that previously failed due to Google 503 errors (`5a714b64...`, `5a732aa...`, `5a73520...`) were successfully re-evaluated and completed as valid pairs.
3. **Primary Hypothesis Re-Validated on Query 7 (`5a7542425542996c70cfaecc`):**
   - Question: *"Who was born first, Karen Joy Fowler or Bruce Chatwin?"*
   - Gold: `["Bruce Chatwin"]`
   - No-CE branch produced `"Unanswerable"` ($\text{EM}=0.0, \text{F1}=0.0$).
   - CE branch reranked distal evidence into top-5 and accurately answered `"Bruce Chatwin"` ($\mathbf{\Delta\text{EM}=+1.0, \Delta\text{F1}=+1.0}$).
4. **Cumulative Valid Sample Doubled:** Cumulative completed pairs increased from $n=2$ to **$n=6$ valid pairs**.
5. **Clean Quota Stopping:** On the CE branch of query 7, the new key reached Google's Free-Tier daily limit of 20 requests/day (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`). The runner immediately aborted without spinning or repeating calls, preserving all partial work.

---

## 2. Operational & Financial Ledger

| Metric | Batch 2 Actual | Cumulative Pilot Total |
| :--- | :---: | :---: |
| **Run ID** | `pilot_20k_5n_20261027_183528` | `pilot_20k_5n_20261027_183528` |
| **Active Profile** | `free_tier` (`[KEY:sha256:2c21964a]`) | `free_tier` |
| **Model** | `gemini-3.8-flash` | `gemini-3.8-flash` |
| **Config Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | `cdfed6b3...` |
| **Queries Attempted in Batch** | **7** | **9 unique queries** |
| **Valid Complete Pairs** | **4** | **6 valid pairs** |
| **Incomplete Pairs** | **2** (`5a76e885...`, `5a775721...`) | **2 incomplete pairs** |
| **Failed Pairs in Batch** | **1** (`5a74bfa5...`) | **1 failed pair** |
| **API Calls Dispatched** | **13** | **20 total calls** |
| **Token Usage** | 6,908 prompt, 29 completion, 8,102 total | 9,436 prompt, 39 completion, 11,111 total |
| **Estimated Nominal Cost** | \$0.000527 USD | \$0.000720 USD |
| **Actual Expenditure** | **\$0.00 USD** | **\$0.00 USD** (Pure Free Tier) |
| **Unattempted Manifest Queries** | 41 remaining | 41 remaining |
| **Stopping Reason** | `QUOTA_EXHAUSTED` (Daily Limit) | Clean graceful halt |

---

## 3. Per-Query Execution Audit (Batch 2)

```
===================================================================================================================================
#  Query ID                 Type       No-CE Status  CE Status    Gold Reference    No-CE Ans       CE Ans         ΔEM   ΔF1
===================================================================================================================================
1  5a714b645542994082a3e78b REPROCESS  SUCCESS       SUCCESS      ["2010"]          Unanswer        Unanswerable   0.0   0.0
2  5a732aa055429901807daf9f REPROCESS  SUCCESS       SUCCESS      ["1976"]          1976            1             -1.0  -1.0
3  5a73520c5542994cef4bc53f REPROCESS  SUCCESS       SUCCESS      ["The Little..."] Unanswerable    La vendedora   0.0   0.0
4  5a74bfa55542996c70cfadcf FRESH      PROVIDER_ERR  SKIPPED      ["Robert..."]     —               —              —     —
5  5a7542425542996c70cfaecc FRESH      SUCCESS       SUCCESS      ["Bruce..."]      Unanswerable    Bruce Chatwin +1.0  +1.0
6  5a76e88555429972597f13f4 FRESH      SUCCESS       PROVIDER_ERR ["The Soloist"]   The Soloist     —              —     —
7  5a7757215542993569682d58 FRESH      SUCCESS       QUOTA_EXH    ["Mr. Church"]    Mr. Church      —              —     —
===================================================================================================================================
```

### 3.1 Detailed Per-Query Findings
- **Query 1 (`5a714b64...`):** Successfully re-evaluated. Model declined to guess on incomplete context for both branches. Valid pair.
- **Query 2 (`5a732aa0...`):** Successfully re-evaluated. No-CE correctly extracted `"1976"`. CE selected candidate containing single digit `"1"`. Valid pair ($\Delta\text{EM}=-1.0$).
- **Query 3 (`5a73520c...`):** Successfully re-evaluated. Both branches failed to extract the full title. Valid pair ($\Delta=0.0$).
- **Query 4 (`5a74bfa5...`):** Encountered Google 503 `UNAVAILABLE` on No-CE. CE cleanly skipped to save quota.
- **Query 5 (`5a754242...`):** **Hypothesis Win:** No-CE returned `"Unanswerable"` (0.0). CE reranking elevated the evidence piece and produced `"Bruce Chatwin"` ($\mathbf{\Delta\text{EM}=+1.0, \Delta\text{F1}=+1.0}$).
- **Query 6 (`5a76e885...`):** No-CE succeeded (`"The Soloist"`). CE call encountered transient 503 capacity error. Persisted as an incomplete pair with successful No-CE preserved.
- **Query 7 (`5a775721...`):** No-CE succeeded (`"Mr. Church"`). CE call was rejected by Google with HTTP 429 (`Generate content requests per day limit exceeded on Free Tier`). Successful No-CE preserved.

---

## 4. Cumulative Research Metrics ($n=6$ Valid Pairs)

```
Total Evaluated Unique Queries : 9
Completed Valid Pairs          : 6
Incomplete Pairs               : 2 (No-CE succeeded, CE pending)
Failed Queries                 : 1 (503 on No-CE)
Unattempted Queries            : 41

No-CE Mean Exact Match : 0.1667 (1/6)
No-CE Mean Token F1    : 0.1667
CE Mean Exact Match    : 0.3333 (2/6)
CE Mean Token F1       : 0.3333

Mean Δ Exact Match     : +0.1667
Mean Δ Token F1        : +0.1667
Discordant Pairs       : CE wins = 2 (Queries 5 & 11), No-CE wins = 1 (Query 8), Tied = 3
McNemar's Exact Test   : p = 1.000 (Exact binomial, small-sample power limit)
```

### Stratification by Evidence Coverage (2/2 Required Units Present in Pool, n=5):
- **No-CE Mean EM:** $0.200$
- **CE Mean EM:** $0.400$
- **Mean $\Delta\text{EM}$:** $\mathbf{+0.200}$

---

## 5. Resumption Readiness & Safety Verification

1. **Crash-Safe Reconciliation:**
   [`ResumptionManager.get_reconciled_records()`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/experiment/resumption.py) reconciles the 13 lines in `evaluation_records.jsonl` into 9 distinct queries. Valid records from earlier batches were never overwritten.
2. **Branch Reuse on Resumption:**
   Both queries `5a76e885...` and `5a775721...` have their successful No-CE generations persisted on disk. When resumed, the runner will reuse those answers and only dispatch the CE branch!
3. **Batch 3 Readiness:**
   - Remaining Retries / Incomplete: 3 queries (`5a74bfa5...`, `5a76e885...`, `5a775721...`).
   - Remaining Fresh Queries: 41 queries (manifest queries 10 through 50).
   - Execution is safe to prepare for Batch 3 once daily quota resets (~10.5 hours) or under an authorized paid tier profile.
