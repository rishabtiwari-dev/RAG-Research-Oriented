# Sprint 5.9: Pilot Reconciliation, Statistical Validation, and Scale Preparation Report
**Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG**

**Date:** 2026-10-29  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**API Key Fingerprint:** `[KEY:sha256:2c21964a]` (Profile: `free_tier`, Model: `gemini-3.8-flash`)  
**Status:** Audit Complete | 20 Valid Pairs Verified | Batch 12 Quota-Halted | Scale Pipeline Designed  

---

## Executive Summary

1. **Pilot State Reconciled (Phase 1):**
   - The authoritative pilot manifest (`data/pilot/pilot_manifest.json`, seed=42) contains **exactly 100 queries** (fingerprint `086f5ce4d99ef7fd153625c7b5435b8be9c2543a4a0d8944404b25640e26aae6`). The 50-pair target is the interim pilot milestone.
   - Exactly **20 unique valid complete pairs** are confirmed and fully evaluated.
   - Exactly **24 queries have been attempted** (Queries 1–24).
   - Exactly **76 unattempted queries** remain in the pilot manifest (Queries 25–100).
   - The frozen configuration fingerprint (`cdfed6b3...`) is 100% identical across all 20 valid pairs on disk.

2. **Branch Recovery Execution (Phase 2):**
   - Resumed run `pilot_20k_5n_20261027_183528` via Batch 12 targeting the 4 incomplete queries (Q19, Q21, Q23, Q24).
   - Valid complete pairs (20) were cleanly skipped.
   - For Q19 (`5a7b78c3...`), the pipeline successfully reused the pre-existing No-CE generation, conserving quota.
   - Outbound CE requests for Q19 encountered two upstream Google GenAI 504 `DEADLINE_EXCEEDED` timeouts at the finite client-side 60.0s boundary, followed on the 3rd attempt by a non-retryable 429 `RESOURCE_EXHAUSTED` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, daily quota of 20 requests exceeded).
   - The pipeline halted cleanly at 3 HTTP attempts without retrying or corrupting records. Zero valid pairs were lost.

3. **Independent Statistical Validation (Phase 3, $n=20$):**
   - **No-CE Baseline:** Mean Exact Match = 30.0% (6/20), Mean Token F1 = 0.3400.
   - **Cross-Encoder Reranked:** Mean Exact Match = 50.0% (10/20), Mean Token F1 = 0.6162.
   - **Observed Lift:** $\Delta\text{EM} = +20.0\text{ pp}$ ($+0.2000$), $\Delta\text{F1} = +27.62\text{ pp}$ ($+0.2762$).
   - **Wilcoxon Signed-Rank Test (Token F1):** $W = 17.5, p = 0.038746$ (Pratt method, two-sided alternative hypothesis). Statistically significant at $\alpha = 0.05$ ($p < 0.05$).
   - **Paired Bootstrap 95% Confidence Interval (2,000 resamples):** $\Delta\text{F1} \in [+0.0500, +0.5095]$ (strictly positive).
   - **Mechanistic Root Cause Confirmed:** The entire performance lift is concentrated in the **2/2 full coverage stratum** ($n=11$), where $\Delta\text{EM} = +36.36\text{ pp}$ and $\Delta\text{F1} = +0.5022$. In this stratum, BM25 finds all required multi-hop facts within the top 20 pool but scatters them across ranks 6–20; Cross-Encoder concentrates them into the top 5, unlocking generative answer synthesis.

4. **Confirmatory Scale Preparation (Phase 4, $N=1,700$):**
   - **Population:** Verified 7,404 eligible multi-hop questions and 66,576 canonical corpus documents.
   - **Stratified Sample:** Proportional allocation across all 6 strata yields exactly 1,700 queries (882 2-hop bridge, 263 2-hop comparison, 352 3-hop bridge, 56 3-hop comparison, 124 4plus-hop bridge, 23 4plus-hop comparison).
   - **Zero-Cost Offline Stages:** BM25 indexing (~4.2s), retrieval ($K=20$, ~34s), and neural Cross-Encoder reranking ($N=5$, ~13.6 min CPU) are fully decoupled from LLM generation and require $0.00 and 0 API calls.
   - **Generation Economics:** 1,700 pairs require 3,400 LLM calls (~2.21M prompt tokens, ~51K completion tokens). Commercial API cost equivalent is **~$0.18 to $0.20 USD**.
   - **Quota Blocker:** Free Tier daily quota (20 RPD) enforces an insurmountable wall-clock ceiling of **170 days** for 1,700 queries (and 3 days for the remaining 30 pilot queries).

---

## 1. Phase 1 — Reconciled Pilot State

### 1.1 Manifest and Ledger Verification
| Parameter | Authoritative Value | Verification Source |
| :--- | :--- | :--- |
| **Manifest Total Queries** | **100** | `data/pilot/pilot_manifest.json` (SHA-256: `086f5ce4...`) |
| **Interim Pilot Target** | **50** | Experimental Plan Milestone |
| **Valid Complete Pairs** | **20** | `evaluation_records.jsonl` (`is_valid_pair = True`) |
| **Attempted Queries** | **24** | Queries 1–24 in manifest sequence |
| **Incomplete Queries** | **4** | Q19, Q21, Q23, Q24 |
| **Unattempted Queries** | **76** | Queries 25–100 in manifest sequence |
| **Active Key Fingerprint** | `[KEY:sha256:2c21964a]` | Environment credential audit |
| **Profile & Model** | `free_tier` / `gemini-3.8-flash` | `ProfileManager` resolved |
| **Configuration Fingerprint** | `cdfed6b3...` | 100% match across all records |

### 1.2 Target Queries Detailed State
| Query | Query ID | No-CE Status | CE Status | Record Status | `is_valid_pair` | Details |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q19** | `5a7b78c3...` | `SUCCESS` | `QUOTA_EXHAUSTED` | `QUOTA_EXHAUSTED` | `False` | No-CE preserved; CE hit 429 quota exhaustion |
| **Q20** | `5a7c084d...` | `SUCCESS` | `SUCCESS` | `SUCCESS` | `True` | Complete Valid Pair (EM=0.0, F1=0.0) |
| **Q21** | `5a7d1098...` | `SUCCESS` | `PROVIDER_ERROR` | `GENERATION_ERROR` | `False` | No-CE preserved ("Unanswerable"); CE hit 504 timeout |
| **Q23** | `5a7d68e2...` | `PROVIDER_ERROR` | `SKIPPED...` | `GENERATION_ERROR` | `False` | No-CE hit 504 timeout; CE skipped |
| **Q24** | `5a7da0de...` | `PROVIDER_ERROR` | `SKIPPED...` | `GENERATION_ERROR` | `False` | No-CE hit 504 timeout; CE skipped |

---

## 2. Phase 2 — Branch Recovery Execution (Batch 12)

### 2.1 Batch 12 Execution Telemetry
```powershell
python scripts/run_paired_pilot.py --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 4 --batch-number 12 --profile free_tier --delay 6.0 --max-http-attempts 20 --http-timeout 60.0
```

- **Resumption Validation:** Verified compatible configuration fingerprint `cdfed6b3...`.
- **Pre-existing Skips:** Queries 1–18, Q20, Q22 skipped cleanly ($n=20$).
- **Allocation:** 4 queries scheduled for recovery (Q19, Q21, Q23, Q24).
- **Execution Log:**
  1. `Q19` No-CE branch: Pre-existing generation reused from disk (`[PairedEvaluator] Reusing pre-existing No-CE generation...`).
  2. `Q19` CE branch Attempt 1 (03:13:12): Timed out at 59s with `504 Gateway Timeout` (`DEADLINE_EXCEEDED`). Backoff 1.0s.
  3. `Q19` CE branch Attempt 2 (03:14:12): Timed out at 58s with `504 Gateway Timeout` (`DEADLINE_EXCEEDED`). Backoff 2.0s.
  4. `Q19` CE branch Attempt 3 (03:15:12): Received `429 RESOURCE_EXHAUSTED`. Google AI Studio enforced the hard daily cap of 20 Requests Per Day:
     - `quotaMetric: generativelanguage.googleapis.com/generate_content_free_tier_requests`
     - `quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier`
     - `limit: 20`
     - `retryDelay: 33286s` (~9.25 hours).
  5. The pipeline caught the non-retryable 429 error and initiated clean emergency shutdown.
- **Attempts Used in Batch 12:** Exactly 3 HTTP attempts.
- **Total Valid Complete Pairs Preserved:** Exactly 20.

---

## 3. Phase 3 — Independent Statistical Validation ($n=20$)

All calculations below were independently executed directly on `evaluation_records.jsonl`.

### 3.1 Primary Comparative Performance
| Metric | No-CE Baseline | Cross-Encoder Reranked | Paired Difference ($\Delta$) | 95% Bootstrap CI |
| :--- | :--- | :--- | :--- | :--- |
| **Exact Match (EM)** | 30.00% (6/20) | 50.00% (10/20) | **+20.00 pp** (+0.2000) | $[+0.0000, +0.4000]$ |
| **Token-level F1** | 0.3400 | 0.6162 | **+0.2762** (+27.62 pp) | $[+0.0500, +0.5095]$ |
| **Median Token F1** | 0.0000 | 0.8286 | **0.0000** | — |

### 3.2 Non-Parametric Hypothesis Testing
1. **Wilcoxon Signed-Rank Test (Token F1):**
   - **Hypothesis:** $H_0: \text{Median}(\Delta\text{F1}) = 0$ vs. $H_1: \text{Median}(\Delta\text{F1}) \neq 0$ (Two-sided, pre-registered confirmatory standard).
   - **Zero Handling:** Pratt method (`zero_method='pratt'`), incorporating zero differences into the rank vector.
   - **Ties & Counts:** $N = 20$, $N_{\text{nonzero}} = 8$ (CE wins: 7, No-CE wins: 1, Ties: 12).
   - **Test Statistic & p-value:**
     - Pratt Two-Sided: $W = 17.5, p = 0.038746$ (**$p < 0.05$ — Statistically Significant**).
     - Pratt Greater (One-Sided): $W = 114.5, p = 0.019373$ ($p < 0.05$).
     - Wilcoxon Discarding Zeros: $W = 5.5, p = 0.067156$.
2. **McNemar's Exact Test (Exact Match):**
   - Contingency Table: Both 0 = 9, CE Win = 5, No-CE Win = 1, Both 1 = 5.
   - Discordant Pairs: 6 (CE wins: 5, No-CE wins: 1).
   - Exact Binomial Two-Sided: $p = 0.218750$.

### 3.3 Evidence Coverage Stratification Breakdown
| Pre-Reranking Coverage | Count ($n$) | No-CE Mean EM | CE Mean EM | $\Delta\text{EM}$ | No-CE Mean F1 | CE Mean F1 | $\Delta\text{F1}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1/2 (Partial)** | 4 | 25.00% | 25.00% | 0.00 pp | 0.2500 | 0.2500 | 0.0000 |
| **2/2 (Complete)** | **11** | **18.18%** | **54.55%** | **+36.36 pp** | **0.1818** | **0.6840** | **+0.5022** |
| **2/3 (Partial)** | 1 | 0.00% | 0.00% | 0.00 pp | 0.0000 | 0.0000 | 0.0000 |
| **3/3 (Complete)** | 4 | 75.00% | 75.00% | 0.00 pp | 0.9500 | 0.9500 | 0.0000 |
| **All Strata** | 20 | 30.00% | 50.00% | +20.00 pp | 0.3400 | 0.6162 | +0.2762 |

### 3.4 Scientific Interpretation of Mechanism
- In the **2/2 coverage stratum** ($n=11$), BM25 successfully retrieves both necessary documents into the $K=20$ candidate pool. However, BM25 ranks one or both documents outside the top 5 (e.g. ranks 7, 10, 12, 14, 20).
- Without cross-encoder reranking, the LLM prompt receives irrelevant distractors and fails to answer (EM = 18.18%, F1 = 0.1818).
- The neural Cross-Encoder elevates both gold evidence documents into the top 5, producing a massive performance surge ($\Delta\text{EM} = +36.36\text{ pp}$, $\Delta\text{F1} = +0.5022$).
- In incomplete coverage strata ($1/2$ and $2/3$), reranking cannot create missing evidence ($\Delta\text{F1} = 0.0$).
- In $3/3$ coverage, BM25 already placed gold documents at ranks 1–4, so No-CE achieves high accuracy (75% EM, 0.95 F1) and CE preserves this without distortion.

---

## 4. Phase 4 — Confirmatory 1,700+ Query Experiment Preparation

### 4.1 Population Integrity and Stratification ($N=1,700$)
From `data/dataset_preparation/eligibility/population.jsonl`, 7,404 of 7,405 questions are verified eligible (99.99%).

| Stratum Key | Population Count | Population % | $N=1,700$ Target Allocation |
| :--- | :--- | :--- | :--- |
| **2-hop bridge** | 3,843 | 51.90% | **882** |
| **2-hop comparison** | 1,147 | 15.49% | **263** |
| **3-hop bridge** | 1,532 | 20.69% | **352** |
| **3-hop comparison** | 242 | 3.27% | **56** |
| **4plus-hop bridge** | 542 | 7.32% | **124** |
| **4plus-hop comparison** | 98 | 1.32% | **23** |
| **Total** | **7,404** | **100.00%** | **1,700** |

### 4.2 Deterministic Local Offline Pipeline (Zero Cost, Zero API Calls)
All pre-generation stages can be executed 100% offline without contacting Google GenAI:
1. **Corpus Loading & BM25 Index:** Loads 66,576 documents into memory; index build takes ~4.2 seconds.
2. **First-Stage Retrieval ($K=20$):** Retrieves top 20 documents for all 1,700 queries in ~34 seconds total (~0.02s/query).
3. **Candidate Pool Snapshotting & Distribution Metrics:** Computes pre-reranking coverage and Track A/B distribution metrics offline. Snapshot files are immutably written to disk.
4. **Cross-Encoder Neural Reranking ($N=5$):** Evaluates `cross-encoder/ms-marco-MiniLM-L-6-v2` locally on the 34,000 query-passage pairs ($1,700 \times 20$). Total compute time is **~13.6 minutes on CPU** (~1–2 minutes on GPU).
5. **Paired Prompt Assembly:** Serializes frozen paired context prompts (No-CE top-5 vs. CE top-5) to disk before any LLM calls are made.

### 4.3 Generation Budgeting and Quota Projections
- **Paired LLM Calls Required:** $1,700 \times 2 = 3,400$ requests.
- **Token Volume:**
  - Input: $3,400 \times 650\text{ tokens} \approx 2,210,000\text{ tokens}$ (~2.21M tokens).
  - Output: $3,400 \times 15\text{ tokens} \approx 51,000\text{ tokens}$ (~51K tokens).
- **Commercial API Cost Equivalent (Gemini 2.5 Flash):**
  - Prompt: $2.21\text{M} \times \$0.075/\text{M} = \$0.1658$
  - Completion: $0.051\text{M} \times \$0.30/\text{M} = \$0.0153$
  - **Total Cost:** **~$0.181 USD** (under **$0.25 USD**).
- **Free Tier vs. Paid Tier Execution Feasibility:**
  | Execution Environment | Rate Limit | Daily Cap | Wall-Clock Time (3,400 reqs) | Total Cost | Feasibility |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | **Google AI Studio Free Tier** | 15 RPM | **20 RPD** | **170 days** | $0.00 | **Physically Infeasible** |
  | **Pay-As-You-Go (Tier 1, capped at $1.00)** | 1,000 RPM | 10,000 RPD | **~5.6 to 34 minutes** | **~$0.18 USD** | **Recommended** |
  | **Remaining Pilot (30 pairs, 60 reqs) on Free Tier** | 15 RPM | 20 RPD | **3 days** | $0.00 | Feasible over 3 quota windows |

---

## 5. Current Blockers and Recommended Next Command

### 5.1 Active Blockers
1. **Google AI Studio Free Tier Quota Exhaustion:** The active key `[KEY:sha256:2c21964a]` has exhausted its 20 RPD limit. The provider explicitly returned `retryDelay: 33286s` (~9.25 hours). Quota will reset at approximately **12:30 PM IST on 2026-10-29**.
2. **Strict Safety Policy Maintained:** No live generation calls for the 1,700-query experiment or the pilot will be dispatched without explicit authorization.

### 5.2 Next Execution Command
When the daily quota window resets (or if an alternative key is supplied in `.env`), run this command to recover the 4 incomplete queries (Q19, Q21, Q23, Q24) and proceed toward Milestone 25:

```powershell
python scripts/run_paired_pilot.py --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 4 --batch-number 13 --profile free_tier --delay 6.0 --max-http-attempts 20 --http-timeout 60.0
```
