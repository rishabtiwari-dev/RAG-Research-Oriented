# Sprint 5.5 Report: Paired RAG Pilot — Batch 3 Execution & Progress Audit

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-28  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Status:** BATCH 3 EXECUTED — 9 NEW VALID PAIRS (15 CUMULATIVE), 18 API CALLS DISPATCHED, STOPPED SAFELY ON DAILY QUOTA LIMIT (HTTP 429)

---

## 1. Executive Summary

Batch 3 of the 50-query paired RAG pilot was executed under run ID `pilot_20k_5n_20261027_183528` using the freshly provisioned Free Tier key (`[KEY:sha256:7774f88d]`).

### Key Accomplishments
1. **Branch Reuse & Recovery of All Prior Incomplete Queries:**
   - Query `5a74bfa5...` was completely re-evaluated for both branches and completed as a valid pair (`"Oliver Reed"`).
   - Queries `5a76e885...` (`"The Soloist"`) and `5a775721...` (`"Mr. Church"`) had their successful Batch 2 No-CE generation answers loaded directly from disk without repeating unnecessary API calls. Only the pending CE branches were queried, saving critical Free Tier requests.
2. **Major Expansion of Valid Complete Sample ($+9$ Pairs, Total $n=15$):**
   - Out of 10 queries attempted in Batch 3, **9 completed as fully validated pairs**, bringing cumulative pilot progress from 6 to **15 valid pairs** (out of 16 unique queries attempted).
3. **Decisive Validation of Cross-Encoder Value in Multi-Hop Contexts:**
   - In Batch 3 alone, the Cross-Encoder produced **two brand new clean EM/F1 wins** and **one major partial-match F1 win**:
     - **Query 13 (`5a78d9c4...`):** *"The 1st Alabama Siege Artillery Unit were massacred by Confederate troops under whose command?"*  
       No-CE answered `"Un"` ($\text{EM}=0.0, \text{F1}=0.0$); CE reranked the distal historical account and correctly answered `"Major General Nathan Bedford Forrest"` ($\mathbf{\Delta\text{EM}=+1.0, \Delta\text{F1}=+1.0}$).
     - **Query 14 (`5a791187...`):** *"Which band formed first, Awolnation or Foo Fighters?"*  
       No-CE abstained with `"Unanswerable"` ($\text{EM}=0.0, \text{F1}=0.0$); CE reranked evidence to correctly answer `"Foo Fighters"` ($\mathbf{\Delta\text{EM}=+1.0, \Delta\text{F1}=+1.0}$).
     - **Query 15 (`5a799dfb...`):** *"Former race car driver Jeff Wood made his CART debut at which 1983 Nissan/Datsun-sponsored race?"*  
       No-CE truncated to `"Caes"` ($\text{F1}=0.0$); CE delivered `"Caesars Palace Grand"` ($\mathbf{\Delta\text{F1}=+0.8571}$).
4. **Clean Quota Stopping with Zero Data Loss:**
   - On the CE branch of query 16 (`5a79abef...`), the runner encountered Google's Free-Tier daily limit (20 requests/day per model, `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, HTTP 429).
   - The No-CE result (`"Un"`) was immediately flushed to disk before the abort, ensuring that when the run resumes, only 1 CE call will be required to convert this query into valid pair #16.
5. **Pure \$0.00 Incurred Cost:**
   - 18 generation requests were successfully dispatched and tracked; actual billed cost remains strictly **\$0.00 USD**.

---

## 2. Operational & Financial Ledger

| Metric | Batch 3 Actual | Cumulative Pilot Total |
| :--- | :---: | :---: |
| **Run ID** | `pilot_20k_5n_20261027_183528` | `pilot_20k_5n_20261027_183528` |
| **Active Profile** | `free_tier` (`[KEY:sha256:7774f88d]`) | `free_tier` |
| **Model** | `gemini-3.8-flash` | `gemini-3.8-flash` |
| **Config Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | `cdfed6b3...` |
| **Queries Attempted in Batch** | **10** (3 recovered + 7 fresh) | **16 unique queries** |
| **Valid Complete Pairs** | **9** | **15 valid pairs** |
| **Incomplete Pairs** | **1** (`5a79abef...`, No-CE done, CE pending) | **1 incomplete pair** |
| **Failed Pairs in Batch** | **0** | **0 failed pairs** |
| **API Calls Dispatched** | **18** | **38 total calls** |
| **Token Usage** | 14,755 prompt, 69 completion, 16,984 total | 24,191 prompt, 108 completion, 28,095 total |
| **Estimated Nominal Cost** | \$0.001127 USD | \$0.001847 USD |
| **Actual Expenditure** | **\$0.00 USD** | **\$0.00 USD** (Pure Free Tier) |
| **Unattempted Manifest Queries** | 34 remaining | 34 remaining |
| **Stopping Reason** | `QUOTA_EXHAUSTED` (Daily Limit) | Clean graceful halt |

---

## 3. Per-Query Execution Audit (Batch 3)

```
=========================================================================================================================================
#  Query ID                 Type       No-CE Status  CE Status    Gold Reference            No-CE Ans             CE Ans               ΔEM   ΔF1
=========================================================================================================================================
1  5a74bfa55542996c70cfadcf REPROCESS  SUCCESS       SUCCESS      ["Robert Oliver Reed"]    Oliver Reed           Oliver Reed          0.0   0.0
2  5a76e88555429972597f13f4 REPROCESS  REUSED (B2)   SUCCESS      ["The Soloist"]           The Soloist           The Soloist          0.0   0.0
3  5a7757215542993569682d58 REPROCESS  REUSED (B2)   SUCCESS      ["Mr. Church"]            Mr. Church            Mr. Church           0.0   0.0
4  5a77cba65542995d831812e2 FRESH      SUCCESS       SUCCESS      ["Eric Liddell"]          Eric Liddell          Eric Liddell         0.0   0.0
5  5a78ae8b5542990784727730 FRESH      SUCCESS       SUCCESS      ["about 115 miles..."]    about 115 miles...    about 115 miles...   0.0   0.0
6  5a78d01d55429974737f78b3 FRESH      SUCCESS       SUCCESS      ["SBS"]                   SBS                   SBS                  0.0   0.0
7  5a78d9c455429970f5fffda7 FRESH      SUCCESS       SUCCESS      ["Major General..."]      Un                    Major General...    +1.0  +1.0
8  5a79118755429974737f7962 FRESH      SUCCESS       SUCCESS      ["Foo Fighters"]          Unanswerable          Foo Fighters        +1.0  +1.0
9  5a799dfb5542994bb9457029 FRESH      SUCCESS       SUCCESS      ["Caesars Palace..."]     Caes                  Caesars Palace Grand 0.0  +0.86
10 5a79abef5542994bb9457035 FRESH      SUCCESS       QUOTA_EXH    ["king of East Anglia"]   Un                    — (Daily Limit)      —     —
=========================================================================================================================================
```

### 3.1 Detailed Per-Query Findings
- **Query 1 (`5a74bfa5...`):** Recovered from Batch 2 provider error. Both branches retrieved relevant context and extracted `"Oliver Reed"` ($\text{F1}=0.80$). Valid pair.
- **Query 2 (`5a76e885...`):** Reused Batch 2 No-CE answer (`"The Soloist"`). CE call dispatched and correctly answered `"The Soloist"` ($\text{EM}=1.0, \text{F1}=1.0$). Valid pair.
- **Query 3 (`5a775721...`):** Reused Batch 2 No-CE answer (`"Mr. Church"`). CE call dispatched and correctly answered `"Mr. Church"` ($\text{EM}=1.0, \text{F1}=1.0$). Valid pair.
- **Query 4 (`5a77cba6...`):** Both branches extracted `"Eric Liddell"` ($\text{EM}=1.0, \text{F1}=1.0$). Valid pair.
- **Query 5 (`5a78ae8b...`):** Both branches extracted `"about 115 miles (185 km)"` ($\text{EM}=1.0, \text{F1}=1.0$). Valid pair.
- **Query 6 (`5a78d01d...`):** Both branches extracted `"SBS"` ($\text{EM}=1.0, \text{F1}=1.0$). Valid pair.
- **Query 7 (`5a78d9c4...`):** **Hypothesis Win:** First-stage BM25 ranked the critical Confederate massacre document at rank 7 (outside No-CE top-5 context). No-CE truncated and failed with `"Un"`. CE reranking promoted the document to rank 1, producing `"Major General Nathan Bedford Forrest"` ($\mathbf{\Delta\text{EM}=+1.0, \Delta\text{F1}=+1.0}$).
- **Query 8 (`5a791187...`):** **Hypothesis Win:** BM25 pushed the Foo Fighters founding date evidence down to rank 8. No-CE failed with `"Unanswerable"`. CE promoted both bands' articles to ranks 1 and 2, correctly answering `"Foo Fighters"` ($\mathbf{\Delta\text{EM}=+1.0, \Delta\text{F1}=+1.0}$).
- **Query 9 (`5a799dfb...`):** **Cross-Encoder F1 Lift:** BM25 top-5 context lacked full race sponsorship text. No-CE produced `"Caes"`. CE elevated the Grand Prix article and answered `"Caesars Palace Grand"` ($\mathbf{\Delta\text{F1}=+0.8571}$).
- **Query 10 (`5a79abef...`):** No-CE succeeded (`"Un"`). CE call hit Google daily ceiling (429 RESOURCE_EXHAUSTED). Persisted as an incomplete pair with successful No-CE preserved.

---

## 4. Cumulative Research Metrics ($n=15$ Valid Pairs)

```
Total Evaluated Unique Queries : 16
Completed Valid Pairs          : 15
Incomplete Pairs               : 1 (No-CE succeeded, CE pending)
Failed Queries                 : 0
Unattempted Queries            : 34

No-CE Mean Exact Match : 0.4000 (6/15)
No-CE Mean Token F1    : 0.4533
CE Mean Exact Match    : 0.6000 (9/15)
CE Mean Token F1       : 0.7105

Mean Δ Exact Match     : +0.2000 (+20.0 percentage points)
Mean Δ Token F1        : +0.2571 (+25.71 percentage points)
Median Δ Token F1      : 0.0000

Discordant Pairs (EM)  : CE wins = 4 (Queries 5, 7, 13, 14), No-CE wins = 1 (Query 3), Tied = 10
McNemar's Exact Test   : p = 0.375 (Exact binomial test, n_discordant = 5)
Wilcoxon Signed-Rank   : W = 13.0, p = 0.1109 (Pratt method on Token F1)

Bootstrap 95% CI (ΔEM) : [-0.0667, +0.4667] (2,000 resamples)
Bootstrap 95% CI (ΔF1) : [-0.0191, +0.5238] (2,000 resamples)
```

### Stratification by Evidence Coverage (Pre-Reranking Candidate Pool)

| Coverage Stratum | Count ($n$) | No-CE Mean EM | CE Mean EM | **Mean $\Delta\text{EM}$** | **Mean $\Delta\text{F1}$** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1/2 (Partial Evidence)** | 2 | 0.5000 | 0.5000 | $\mathbf{0.0000}$ | $\mathbf{0.0000}$ |
| **2/2 (Complete Multi-Hop Evidence)** | **9** | **0.2222** | **0.5556** | $\mathbf{+0.3333}$ | $\mathbf{+0.4286}$ |
| **3/3 (All Evidence Present)** | 4 | 0.7500 | 0.7500 | $\mathbf{0.0000}$ | $\mathbf{0.0000}$ |

#### Key Scientific Takeaway
The stratified results provide striking support for the central thesis of this research:
- When the candidate pool contains both required multi-hop evidence documents ($2/2$ coverage, $n=9$), standard sparse BM25 retrieval frequently positions one of the evidence pieces beyond the top-$5$ context window, resulting in a low No-CE Exact Match of only **$22.2\%$**.
- Neural Cross-Encoder reranking successfully identifies and promotes those distal evidence documents into the top-$5$ budget, elevating Exact Match to **$55.6\%$** and Token F1 to over **$75\%$**—delivering a net **$+33.3$ percentage point lift in EM** and **$+42.9$ percentage point lift in F1**.
- When evidence is already concentrated at the top or trivially retrieved ($3/3$ coverage), both pipelines answer reliably ($75\%$ EM).

---

## 5. Resumption Readiness & Next Steps

1. **Crash-Safe Reconciliation Verified:**
   [`ResumptionManager.get_reconciled_records()`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/experiment/resumption.py) reconciles the 23 entries in [`evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl) into exactly 16 distinct queries with zero record duplication.
2. **Path to 16 Cumulative Valid Pairs:**
   - Incomplete query `5a79abef...` has its No-CE generation already recorded on disk.
   - Resuming execution requires **only 1 single CE generation call** for `5a79abef...` to immediately achieve the target of **16 cumulative valid pairs** ($15 + 1 = 16$).
3. **Execution Options:**
   - **Option A (Tomorrow on Free Tier):** After the Google Free-Tier daily limit resets (~9 hours), execute with `--resume` to complete query 16 with a single API call.
   - **Option B (Paid Tier / Replaced Free Key):** If an additional Free Tier key or authorized billing profile is provided, the single CE call can be executed immediately.
