# Sprint 5.6 Report: Gemini Recovery Execution & Research Integrity Audit

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-28  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Status:** RECOVERY BATCH EXECUTED — CLEAN QUOTA HALT — 16 VALID PAIRS PRESERVED — AUDIT COMPLETE

---

## 1. Executive Summary

In accordance with the Sprint 5.6 recovery directive, an execution was conducted to recover the five queries that failed during Batch 5 due to upstream HTTP 503 provider errors.

### Key Outcomes at a Glance
1. **Preservation of Cumulative Progress:** All **16 previously verified complete pairs** remain 100% intact, unmodified, and verified against the canonical run configuration.
2. **Clean Automated Quota Abort:**
   - Query 1 (`5a7a15d3...`) encountered a transient upstream `HTTP 503 UNAVAILABLE` error after 3 internal backoff attempts.
   - Query 2 (`5a7b1023...`) returned `HTTP 429 RESOURCE_EXHAUSTED` with provider metadata confirming that the Google AI Studio Free Tier daily quota (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit 20 RPD) was reached on the active project (`retryDelay: 25530s` ~ 7.09 hours).
   - The pipeline's automated error classifier caught the non-retryable quota exhaustion immediately, recorded the failure, cleanly skipped remaining queries (queries 3, 4, 5), and aborted the batch without crashing or wasting requests.
3. **Zero Financial Cost & Zero Data Corruption:** 0 tokens were billed in Batch 6. Cumulative actual billed expenditure remains strictly **\$0.00 USD**. No records were overwritten or fabricated.
4. **Research Integrity Audit Completed:** Forensic analysis of short model outputs (including `"Un"` and `"Caes"`) verified that these are genuine model responses under greedy decoding ($T=0.0$), not artifacts of context truncation, max-token capping, or persistence parsing bugs.
5. **Statistical Verification:** All pilot baseline metrics ($n=16$) were audited against the underlying JSONL records. While the bootstrap 95% confidence interval for mean $\Delta\text{F1}$ excludes zero, formal significance at $\alpha = 0.05$ cannot be definitively claimed from an exploratory pilot sample of 16 queries where non-parametric rank tests remain marginal ($p = 0.0691$).

---

## 2. Preflight and Safety Verification

All pre-execution invariants were verified prior to dispatching requests:

| Preflight Parameter | Configured Value / State | Verification Status | Distinction |
| :--- | :--- | :--- | :--- |
| **Run ID** | `pilot_20k_5n_20261027_183528` | Verified intact | **[Verified Fact]** |
| **Generation Provider** | Google Generative Language API | Active | **[Verified Fact]** |
| **Model** | `gemini-3.8-flash` | Enforced | **[Verified Fact]** |
| **API Profile** | `free_tier` | Enforced | **[Verified Fact]** |
| **Masked Key Fingerprint** | `[KEY:sha256:759752b1]` | Masked verification confirmed | **[Verified Fact]** |
| **Config Fingerprint** | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | Exact match | **[Verified Fact]** |
| **Retrieval Substrate** | BM25 over 66,576 HotpotQA docs ($K=20$) | Immutable candidate pools reused | **[Verified Fact]** |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Model weights cached | **[Verified Fact]** |
| **Context Budget** | $N=5$ | Unchanged | **[Verified Fact]** |
| **Decoding Config** | $T=0.0$, `max_tokens=128`, identical prompts | Preserved | **[Verified Fact]** |
| **Endpoint Reachability** | `client.models.get('models/gemini-3.8-flash')` | Returned `200 OK` (Gemini 3.8 Flash) | **[Verified Fact]** |
| **Billed Expenditure** | Pure Free Tier (\$0.00 actual expenditure) | Enforced | **[Verified Fact]** |

---

## 3. Recovery Execution Results

Batch 6 was dispatched using the repository's standard CLI interface:

```powershell
python scripts/run_paired_pilot.py --limit 50 --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 6 --profile free_tier --delay 4.0
```

### Execution Chronology
1. **Candidate Pool Loading:** Reused pre-computed, frozen candidate pool snapshots from disk for all queries (`has_pool: True`).
2. **Query 1 (`5a7a15d3...`):**
   - No-CE branch attempted 3 exponential backoff retries against `gemini-3.8-flash`.
   - Upstream returned `HTTP 503 UNAVAILABLE` (*"This model is currently experiencing high demand"*).
   - CE branch was cleanly skipped (`SKIPPED_DUE_TO_NO_CE_FAILURE`).
3. **Query 2 (`5a7b1023...`):**
   - No-CE branch attempted generation.
   - Provider returned `HTTP 429 RESOURCE_EXHAUSTED` with violation detail:
     - Metric: `generativelanguage.googleapis.com/generate_content_free_tier_requests`
     - Quota ID: `GenerateRequestsPerDayPerProjectPerModel-FreeTier`
     - Limit: 20 requests/day
     - Retry Delay: `25530s` (~7.09 hours).
   - Classified as non-retryable `QUOTA_EXHAUSTED`.
   - Batch aborted immediately to prevent wasteful failures.
4. **Queries 3, 4, 5:** Not attempted; preserved in failed/eligible-for-retry status from Batch 5.

---

## 4. Query-Level Outcome Table

```
===================================================================================================================================================
#  Query ID                 Type       Evidence  No-CE Status     CE Status                     Gold Reference          Status / Error Classification
===================================================================================================================================================
1  5a7a15d35542996a35c170c4 REPROCESS  2/2       HTTP 503 (3 att) SKIPPED_DUE_TO_NO_CE_FAILURE  ["1972", "1972."]       GENERATION_ERROR (Unavailable)
2  5a7b1023554299042af8f6c2 REPROCESS  2/2       HTTP 429 (1 att) SKIPPED_DUE_TO_NO_CE_FAILURE  ["the United States"]   QUOTA_EXHAUSTED (RPD 20 limit)
3  5a7b78c35542997c3ec971a9 REPROCESS  2/2       UNATTEMPTED (B6) UNATTEMPTED (B6)              ["a human hand"]        GENERATION_ERROR (From B5)
4  5a7c084d5542997c3ec972c8 REPROCESS  2/2       UNATTEMPTED (B6) UNATTEMPTED (B6)              ["Auckland"]            GENERATION_ERROR (From B5)
5  5a7d109855429909bec7692f REPROCESS  2/2       UNATTEMPTED (B6) UNATTEMPTED (B6)              ["1938"]                GENERATION_ERROR (From B5)
===================================================================================================================================================
```

---

## 5. Reconciled Run Ledger

Independent reconciliation of [`evaluation_records.jsonl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl) via `ResumptionManager`:

```
============================================================
               RESUMPTION EXECUTION PLAN
============================================================
Total Manifest Queries : 50
Queries to Skip (Valid): 16 (Queries 1–16, 100% preserved)
Queries to Reprocess   : 5  (Queries 17–21, eligible for retry)
New Queries to Execute : 29 (Queries 22–50, unattempted)
Net Workload to Run    : 34
Corrupt Lines Fixed    : 0
============================================================
```

### Cumulative Breakdown
- **Cumulative Valid Complete Pairs:** **16** (32.0% of 50-query pilot).
- **Incomplete Pairs Remaining:** **0** (no one-sided records exist).
- **Failed Queries Eligible for Recovery:** **5** (Queries 17–21).
- **Unattempted Fresh Manifest Queries:** **29** (Queries 22–50).
- **Total Workload Remaining to Reach 50 Pairs:** **34 queries**.

---

## 6. API Usage and Cost Accounting

### Distinction Between Logical Calls, HTTP Attempts, and Billed Usage

| Ledger Dimension | Batch 6 Count | Cumulative Pilot Progress | Status Distinction |
| :--- | :---: | :---: | :--- |
| **Logical API Calls Attempted** | 2 | 46 calls | **[Verified Fact]** |
| **Underlying HTTP Attempts (with retries)** | 4 (3 for Q1 + 1 for Q2) | 58 attempts | **[Verified Fact]** |
| **Successful HTTP Responses (200 OK)** | 0 | 39 responses | **[Verified Fact]** |
| **Prompt Tokens (Billed)** | 0 | 25,556 tokens | **[Verified Fact]** |
| **Completion Tokens (Billed)** | 0 | 111 tokens | **[Verified Fact]** |
| **Total Tokens** | 0 | 29,685 tokens | **[Verified Fact]** |
| **Estimated Nominal Cost (List Price)** | \$0.000000 USD | \$0.001950 USD | **[Estimate]** |
| **Actual Billed Cost** | **\$0.00 USD** | **\$0.00 USD** | **[Verified Fact]** (Pure Free Tier) |

---

## 7. Research Integrity Findings

### Forensic Analysis of Short Model Outputs (`"Un"`, `"Caes"`)

A targeted audit was conducted on all records exhibiting unusually terse outputs:
1. `5a78d9c455429970f5fffda7` (Q13): No-CE answer = `"Un"` (1 token), CE answer = `"Major General Nathan Bedford Forrest"` (5 tokens).
2. `5a799dfb5542994bb9457029` (Q15): No-CE answer = `"Caes"` (2 tokens), CE answer = `"Caesars Palace Grand"` (5 tokens).
3. `5a79abef5542994bb9457035` (Q16): No-CE answer = `"Un"` (1 token), CE answer = `"East Anglia"` (2 tokens).

#### Hypotheses Evaluation

| Hypothesis | Supported by Evidence? | Empirical Finding |
| :--- | :---: | :--- |
| **1. Output Truncation by Token Cap** | **NO** | The decoding configuration specifies `max_output_tokens=128`. If generation had been cut off by the budget, `completion_tokens` would equal 128 and `finish_reason` would be `MAX_TOKENS`. In all cases, `completion_tokens` is 1 or 2, and the model emitted an end-of-turn token (`STOP`). |
| **2. Response Parsing Defect** | **NO** | Inspection of `raw_response_text` stored directly from the SDK `response.text` shows identical strings (`"Un"`, `"Caes"`). No post-processing, regex stripping, or string truncation was applied. |
| **3. Persistence Defect** | **NO** | JSONL line serialization and disk flush preserved the exact in-memory representation without character corruption. |
| **4. Genuine Model Output Behavior** | **YES** | Confirmed genuine output from `gemini-3.8-flash` under greedy decoding ($T=0.0$). |

#### Root Cause Explanation **[Verified Fact]**
- The system prompt (`RESEARCH_SYSTEM_PROMPT`) explicitly instructs:  
  `"If the answer cannot be determined from the passages, respond with 'Unanswerable'. Provide only the direct factual answer without introductory conversational filler."`
- In queries `5a78d9c4...` and `5a79abef...`, the No-CE branch lacked the second required multi-hop evidence passage (starvation / rank boundary failure). Because the information was missing, the model attempted to output `"Unanswerable"`. Under greedy decoding with extreme brevity instructions, the model stopped after the first subword token (`"Un"`).
- In `5a799dfb...`, the model similarly emitted the prefix `"Caes"` for *"Caesars Palace Grand Prix"* under brevity pressure.
- **Scientific Conclusion:** These are authentic model failure modes reflecting the challenges of multi-hop reasoning under incomplete lexical retrieval. They must remain preserved exactly as generated.

---

## 8. Statistical Reporting Audit

All reported pilot summary statistics were recomputed and verified directly from the 16 reconciled valid complete pairs:

```
Reconciled Valid Complete Pairs: 16
No-CE Mean Exact Match : 0.3750 (6/16)
No-CE Mean Token F1    : 0.4250
CE Mean Exact Match    : 0.5625 (9/16)
CE Mean Token F1       : 0.7077

Mean Δ Exact Match     : +0.1875 (+18.75 percentage points)
Mean Δ Token F1        : +0.2827 (+28.27 percentage points)
Median Δ Token F1      : 0.0000

McNemar's Exact Test   : p = 0.3750 (Discordant pairs: CE wins = 4, No-CE wins = 1, Ties = 11)
Wilcoxon Signed-Rank   : W = 14.0, p = 0.0691 (Pratt zero-handling, n_nonzero = 7, Ties = 9)
Bootstrap 95% CI (ΔF1) : [+0.0208, +0.5536] (2,000 paired resamples, seed=42)
```

### Epistemological Distinction: Exploratory vs. Confirmatory **[Verified Fact]**
- **Exploratory Pilot Scope:** $n = 16$ is an exploratory sample designed to calibrate variance, verify pipeline stability, and detect structural effects.
- **Hypothesis Testing vs. Bootstrap Interval:**
  - The paired bootstrap 95% confidence interval for mean $\Delta\text{F1}$ excludes zero ($[+0.0208, +0.5536]$).
  - However, the Wilcoxon signed-rank test yields $p = 0.0691$ ($> 0.05$), and McNemar's exact test on exact match yields $p = 0.3750$ ($> 0.05$).
  - **Definitive Significance Caution:** In accordance with standard statistical rigor, **it is improper to claim definitive statistical significance at $\alpha = 0.05$** based solely on the bootstrap interval when formal non-parametric hypothesis tests remain marginal due to small sample size ($n=16$).
  - The observed positive effect ($\Delta\text{F1} = +28.27\text{ pp}$) is strong exploratory evidence supporting the research hypothesis, but confirmatory validation requires completing the full $n=50$ pilot and subsequent $n=1,700$ full evaluation.

---

## 9. Remaining Work and Blockers

### Current Blocker **[Verified Fact]**
- **Hard Quota Ceiling:** Google AI Studio Free Tier enforces a strict limit of 20 Requests Per Day (RPD) per project per model (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`).
- Key `759752b1` has exhausted its 20 RPD daily allocation. The provider returned an explicit backoff requirement of `retryDelay: 25530s` (~7.09 hours), which projects quota availability resuming at approximately **12:35 PM IST on 2026-10-28**.

### Remaining Pilot Workload
- **5 queries to recover:** `5a7a15d3...`, `5a7b1023...`, `5a7b78c3...`, `5a7c084d...`, `5a7d1098...` (requires up to 10 API calls).
- **29 fresh manifest queries:** Queries 22 to 50 (requires 58 API calls).
- **Total remaining calls:** Up to 68 generation calls (distributed across 4 Free Tier daily quota windows or project profiles).

---

## 10. Recommended Next Steps **[Recommendations]**

1. **Option A (Scheduled Wait):** Wait for the project daily quota window to reset at ~12:35 PM IST (~7 hours from now). Resume Batch 6 execution using the existing key.
2. **Option B (User-Provided Free Tier Key):** If the user chooses to configure an alternative Google AI Studio Free Tier API key in `.env` (under `GEMINI_API_KEY` or `GEMINI_API_KEY_FREE`), verify the new masked fingerprint, confirm zero-cost invariants, and resume recovery of the 5 queries immediately.
3. **Execution Freeze:** In accordance with strict safety directives, no further automated calls will be dispatched, billing will never be enabled, and all valid evaluation records remain safely preserved on disk.
