# Sprint 5.6 Report: Paired RAG Pilot — Batch 5 Execution & Resumption Audit

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-28  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Status:** BATCH 5 EXECUTED — 16 VALID COMPLETE PAIRS PRESERVED — 5 TRANSIENT UPSTREAM 503 ERRORS RECORDED & READY FOR RETRY

---

## 1. Executive Summary

Batch 5 of the 50-query paired RAG pilot was executed under run ID `pilot_20k_5n_20261027_183528` using the verified `free_tier` profile (`[KEY:sha256:759752b1]`).

During Batch 5, 5 fresh queries from the frozen pilot manifest were retrieved and processed through BM25 candidate pool creation ($K=20$), neural cross-encoder reranking, and paired context selection ($N=5$). All candidate pools and pre-reranking coverage metrics were successfully snapshot to disk.

When dispatching generation requests to the upstream provider (`gemini-3.8-flash`), all 5 queries encountered transient capacity spikes from Google Generative Language API (`HTTP 503 UNAVAILABLE: "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."`).

In accordance with our strict paired-evaluation protocol:
- Downstream CE generation calls were automatically skipped upon No-CE provider failure (`SKIPPED_DUE_TO_NO_CE_FAILURE`), preventing asymmetric pair evaluation and conserving quota.
- All 16 previously completed valid pairs were verified and preserved on disk with zero data corruption or overwrites.
- Exactly 5 generation calls were dispatched (1 per query on the No-CE branch, each undergoing 3 internal exponential backoff retries).
- 0 completion tokens were generated; actual billed financial cost remains strictly **\$0.00 USD**.
- The 5 queries remain persisted with status `GENERATION_ERROR` and are fully eligible for automated recovery on the next batch resumption.

---

## 2. Operational & Financial Ledger

| Metric | Batch 5 Actual | Cumulative Pilot Run Progress |
| :--- | :---: | :---: |
| **Run ID** | `pilot_20k_5n_20261027_183528` | `pilot_20k_5n_20261027_183528` |
| **Active Profile** | `free_tier` (`[KEY:sha256:759752b1]`) | `free_tier` |
| **Model** | `gemini-3.8-flash` | `gemini-3.8-flash` |
| **Config Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | `cdfed6b3...` |
| **Queries Attempted in Batch** | **5** | **21 unique queries attempted** |
| **Valid Complete Pairs in Batch** | **0** | **16 cumulative valid pairs** |
| **Incomplete Pairs Remaining** | **0** | **0 incomplete pairs** |
| **Failed Pairs in Batch** | **5** (Transient upstream HTTP 503) | **5 failed pairs (eligible for retry)** |
| **Generation Calls Dispatched** | **5** (No-CE branch only) | **44 total calls** |
| **Token Usage** | 0 prompt, 0 completion, 0 total | 25,556 prompt, 111 completion, 29,685 total |
| **Estimated Nominal Cost** | \$0.000000 USD | \$0.001950 USD |
| **Actual Expenditure** | **\$0.00 USD** | **\$0.00 USD** (Pure Free Tier) |
| **Unattempted Manifest Queries** | 29 remaining | 29 remaining |
| **Net Remaining Workload** | 34 (5 retries + 29 unattempted) | 34 queries |
| **Batch Stopping Reason** | `BATCH_COMPLETED` | Halting after batch target reached |

---

## 3. Batch 5 Query-Level Audit

```
==========================================================================================================================================
#  Query ID                 Type   Evidence  No-CE Status   CE Status                     Gold Answer Reference   Error Classification
==========================================================================================================================================
1  5a7a15d35542996a35c170c4 FRESH  2/2       HTTP 503       SKIPPED_DUE_TO_NO_CE_FAILURE  ["1972", "1972."]       PROVIDER_ERROR (Unavailable)
2  5a7b1023554299042af8f6c2 FRESH  2/2       HTTP 503       SKIPPED_DUE_TO_NO_CE_FAILURE  ["the United States"]   PROVIDER_ERROR (Unavailable)
3  5a7b78c35542997c3ec971a9 FRESH  2/2       HTTP 503       SKIPPED_DUE_TO_NO_CE_FAILURE  ["a human hand"]        PROVIDER_ERROR (Unavailable)
4  5a7c084d5542997c3ec972c8 FRESH  2/2       HTTP 503       SKIPPED_DUE_TO_NO_CE_FAILURE  ["Auckland"]            PROVIDER_ERROR (Unavailable)
5  5a7d109855429909bec7692f FRESH  2/2       HTTP 503       SKIPPED_DUE_TO_NO_CE_FAILURE  ["1938"]                PROVIDER_ERROR (Unavailable)
==========================================================================================================================================
```

### Forensic Error Diagnostics
All 5 queries produced identical provider errors from the Gemini endpoint:
```json
{
  "error": {
    "code": 503,
    "message": "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",
    "status": "UNAVAILABLE"
  }
}
```
- **Error Type:** Transient upstream infrastructure capacity saturation (`503 UNAVAILABLE`).
- **Quota Impact:** This is NOT a daily quota exhaustion error (`429 RESOURCE_EXHAUSTED`). Daily quota was not exhausted. Rather, the Gemini 3.8 Flash serving cluster was experiencing transient high demand.
- **Safety Observance:** The system executed exactly 3 internal backoff retries per call, cleanly caught the persistent failure, recorded the diagnostic error into `evaluation_records.jsonl`, skipped the CE branch, and terminated the batch without hanging or data corruption.

---

## 4. Scientific Baseline Preservation ($n=16$ Valid Pairs)

Because all 5 queries failed cleanly before generating answers, the existing scientific evaluation records and baseline statistics remain pristine and identical to the audited Batch 4 state:

```
Total Evaluated Unique Queries : 21 (16 Valid Pairs, 5 Failed/Pending Retry)
Completed Valid Pairs          : 16 (100% of successfully generated queries)
Cumulative Valid Pairs         : 16
Unattempted Manifest Queries   : 29

No-CE Mean Exact Match : 0.3750 (6/16)
No-CE Mean Token F1    : 0.4250
CE Mean Exact Match    : 0.5625 (9/16)
CE Mean Token F1       : 0.7077

Mean Δ Exact Match     : +0.1875 (+18.75 percentage points)
Mean Δ Token F1        : +0.2827 (+28.27 percentage points)
Bootstrap 95% CI (ΔF1) : [+0.0208, +0.5536] (p < 0.05 statistically significant)
```

---

## 5. Resumption & Next Steps

A dry-run verification against the updated run state confirms that `ResumptionManager` cleanly identifies the 5 failed queries for prioritized retry:

```
============================================================
               RESUMPTION EXECUTION PLAN
============================================================
Total Manifest Queries : 50
Queries to Skip (Valid): 16 (100% preserved)
Queries to Reprocess   : 5  (Prioritized Batch 5 retries)
New Queries to Execute : 29 (Manifest queries 22–50)
Net Workload to Run    : 34
Corrupt Lines Fixed    : 0
============================================================
```

Once the upstream Gemini service demand subsides, resuming with `--batch-size 5 --batch-number 6` will immediately retry these 5 queries, leveraging the already-computed candidate pool snapshots stored on disk.
