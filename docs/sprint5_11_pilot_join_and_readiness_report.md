# Sprint 5.11: Pilot Join, Output Audit, and Paid-Tier Readiness Report

**Research Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** October 29, 2026  
**Status:** Audit Completed (100% Offline, Read-Only, Zero API Calls, $0.00 Spent)  
**Frozen Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Run ID:** `pilot_20k_5n_20261027_183528`

---

## 1. Executive Summary & Verdicts

This report provides the formal pre-execution audit for Sprint 5.11, synthesizing:
1. The 1-to-1 join of the 20 valid pilot pairs to the 1,700-query transition matrix.
2. A forensic audit of short generation outputs ($\le 5$ chars) and historical token verification.
3. A read-only verification of execution profile compatibility between `free_tier` and `paid` tiers.
4. An exact reconciliation of outstanding recovery workloads and request budgets.
5. Rigorous binomial statistical testing of retrieval-to-reranking transitions and mechanistic analysis of the 34 demoted bridge queries.
6. A token-grounded spending plan and application-level spending control assessment for pilot completion.

### Authoritative Summary of Findings

| Evaluation Dimension | Authoritative Finding / Metric | Verification Status |
| :--- | :--- | :---: |
| **Valid Complete Pairs** | Exactly **20 pairs** verified in `evaluation_records.jsonl` | PASS |
| **Incomplete Pilot Pairs** | Exactly **4 queries** (Q19, Q21, Q23, Q24) | PASS |
| **Reusable Cached Branches** | Q19 No-CE (`"Unanswerable"`) and Q21 No-CE (`"Unanswerable"`) | PASS |
| **Outstanding Recovery Requests** | **6 HTTP attempts** to recover all 4 incomplete queries | PASS |
| **Milestone 50 Workload** | **58 HTTP attempts** (6 recovery + 52 for unattempted Q25–Q50) | PASS |
| **Full 100-Query Workload** | **158 HTTP attempts** (6 recovery + 152 for unattempted Q25–Q100) | PASS |
| **Profile Fingerprint Compatibility** | **INCOMPATIBLE if CLI flag changed.** `--profile paid` alters `extra_params` and breaks fingerprint `cdfed6b3...`. | **ALERT** |
| **Safest Profile Solution** | Retain `--profile free_tier` in CLI command; load paid key in `GEMINI_API_KEY_FREE` | PASS |
| **Transition Asymmetry ($p$-value)** | $p = 4.15 \times 10^{-75}$ (Exact two-sided binomial test, $380/414$ promoted, $91.79\%$) | PASS |
| **34 Demoted Cases Mechanism** | All 34 are 2-hop bridge queries; retained doc mean rank 1.18 vs demoted doc mean rank 9.06 | PASS |
| **Empirical Cost Per Request** | **$0.000057 USD** ($0.0057$ cents per call) based on 40 observed pilot outputs | PASS |
| **Milestone 50 Total Cost** | **$0.0033 USD** initial ($0.0042 USD conservative w/ 25% retries) | PASS |
| **Execution Recommendation** | **CONDITIONAL GO** (Retain `--profile free_tier` with small bounded batches) | **GO** |

---

## 2. Task 6: Verification of Paid-Tier Configuration Compatibility

We conducted an architectural inspection of `src/generation/profile.py`, `src/experiment/resumption.py`, `src/generation/paired.py`, and `scripts/run_paired_pilot.py` to determine whether changing the execution profile changes the semantic experiment configuration fingerprint.

### Implementation Trace
1. **Fingerprint Calculation:**  
   In `src/generation/paired.py`, `GenerationConfig.compute_fingerprint()` hashes a canonical dictionary:
   ```python
   canonical_dict = {
       "model_name": self.model_name,
       "temperature": f"{self.temperature:.4f}",
       "max_tokens": self.max_tokens,
       "top_p": f"{self.top_p:.4f}" if self.top_p is not None else None,
       "system_prompt": self.system_prompt,
       "prompt_template": self.prompt_template,
       "max_retries": self.max_retries,
       "retry_backoff_base": f"{self.retry_backoff_base:.2f}",
       "extra_params": unfreeze_value(self.extra_params),
   }
   ```
2. **Runner Profile Injection:**  
   In `scripts/run_paired_pilot.py` (lines 211–217):
   ```python
   gen_config = GenerationConfig(
       provider=provider,
       model_name=target_model,
       temperature=0.0,
       max_tokens=128,
       extra_params={"profile": resolved_profile.profile_name} if provider == "gemini" else {},
   )
   ```
   Because `extra_params` explicitly incorporates `resolved_profile.profile_name`, **the CLI profile name directly enters the canonical hash**.
3. **Resumption Guard:**  
   In `src/experiment/resumption.py` (lines 251–265), `ResumptionManager.validate_or_init_run()` compares `existing_cfg.generation_config_fingerprint` to `self.expected_config.generation_config_fingerprint`. If they differ, it raises:
   ```python
   ConfigurationMismatchError: Unsafe resumption rejected! Configuration drift detected ...
   ```

### Profile Fingerprint Verification Matrix

| Profile Specification | `extra_params` Value | Resulting Configuration Fingerprint | Status Relative to Frozen Run |
| :--- | :---: | :--- | :---: |
| `--profile free_tier` | `{'profile': 'free_tier'}` | `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` | **MATCH (Compatible)** |
| `--profile default` | `{'profile': 'default'}` | `7e2836120b6ed680277a0b5cfc139308812c029bc5bf96edbefd3f5861a3a4e2` | MISMATCH (Rejected) |
| `--profile rag_research` | `{'profile': 'rag_research'}` | `ca6662755aae26072f111bcf319689c3c607f0387b5d05309e3a0ef969eb32ee` | MISMATCH (Rejected) |
| `--profile paid` | `{'profile': 'paid'}` | `7f625cc761ce2ac905bfbe7cd0ef863827c9354f6cdd947c65222e161ad4a1ab` | MISMATCH (Rejected) |

### Setting Categorization

| Setting Category | Specific Settings | Resumption Impact |
| :--- | :--- | :--- |
| **Experiment-Defining Settings** | Model (`gemini-3.8-flash`), temperature ($0.0$), max output tokens ($128$), system prompt, prompt template, $K=20$, $N=5$, seed ($42$). | Must remain identical. Any change invalidates semantic comparability. |
| **Execution Environment Settings** | Injected `extra_params["profile"]`. | **Accidentally coupled to fingerprint.** Changing the CLI flag alters the hash. |
| **Billing & Quota Settings** | Environment variable name (`GEMINI_API_KEY_FREE`), rate limit tiers, credit balances. | Purely client-side environment / Google-side project attributes. Not sent in API payload. |
| **Generation & Output Settings** | Decoding parameters, stop sequences, error sanitization. | Handled identically across profiles. |

### Safest Solution
**Do NOT change the CLI flag to `--profile paid`.**  
The Google GenAI SDK does not transmit the client profile name to Google servers. Google determines whether a request is free-tier or paid-tier exclusively based on the Cloud Project linked to the API key provided in the HTTP authorization header.  
Therefore, placing the paid-tier API key in the environment variable read by `free_tier` (`GEMINI_API_KEY_FREE`) and retaining `--profile free_tier` in the runner command ensures:
1. `extra_params` remains `{'profile': 'free_tier'}`.
2. The fingerprint remains `cdfed6b312bd...`.
3. `ResumptionManager` allows seamless resumption.
4. All 20 existing valid complete pairs and cached branches are preserved and reused.

---

## 3. Task 7: Exact Recovery Request Budget Reconciliation

We cross-referenced `data/pilot/pilot_manifest.json`, `data/pilot/runs/pilot_20k_5n_20261027_183528/run_manifest.json`, and all 12 batch manifests.

### Query Accounting

| Question Index | Query ID | Current Run Status | No-CE Status | CE Status | Reusable Cache | Next Required Action | Outstanding HTTP Requests |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Q1–Q18** | *(18 queries)* | `VALID_PAIR` | `SUCCESS` | `SUCCESS` | Both | None (Skipped) | 0 |
| **Q19** | `5a7b78c3...` | `INCOMPLETE` | `SUCCESS` | `QUOTA_EXHAUSTED` | No-CE | Generate CE branch only | **1** |
| **Q20** | `5a7c084d...` | `VALID_PAIR` | `SUCCESS` | `SUCCESS` | Both | None (Skipped) | 0 |
| **Q21** | `5a7d1098...` | `INCOMPLETE` | `SUCCESS` | `PROVIDER_ERROR` | No-CE | Generate CE branch only | **1** |
| **Q22** | `5a7d26bd...` | `VALID_PAIR` | `SUCCESS` | `SUCCESS` | Both | None (Skipped) | 0 |
| **Q23** | `5a7d68e2...` | `INCOMPLETE` | `PROVIDER_ERROR` | `SKIPPED` | None | Generate No-CE and CE branches | **2** |
| **Q24** | `5a7da0de...` | `INCOMPLETE` | `PROVIDER_ERROR` | `SKIPPED` | None | Generate No-CE and CE branches | **2** |
| **Q25–Q50** | *(26 queries)* | `UNATTEMPTED` | *None* | *None* | None | Generate No-CE and CE branches | **52** ($26 \times 2$) |
| **Q51–Q100**| *(50 queries)* | `UNATTEMPTED` | *None* | *None* | None | Post-Milestone 50 Workload | **100** ($50 \times 2$) |

### Summary of Outstanding Request Budgets

1. **Recovery of Incomplete Pairs (Q19, Q21, Q23, Q24):**
   - Initial HTTP requests: **6** ($1 + 1 + 2 + 2$)
   - Expected retries under stable connection: 0–1
   - Total recovery budget: **6–7 HTTP requests**
2. **Completion of Milestone 50 (Q1 through Q50):**
   - Initial HTTP requests: **58** ($6\text{ recovery} + 52\text{ unattempted}$)
   - Conservative planning budget (accounting for 25% retry margin): **73 HTTP requests**
3. **Completion of Full Pilot Manifest (Q1 through Q100):**
   - Initial HTTP requests: **158** ($6\text{ recovery} + 152\text{ unattempted}$)
   - Conservative planning budget (accounting for 25% retry margin): **200 HTTP requests**

---

## 4. Task 8: Verification of Statistical Claims

Using all 1,700 records in `data/experiments/confirmatory_1700/transition_records_1700.jsonl`, we independently recomputed the evidence-completeness transition statistics and analyzed the discordant pairs.

### 1. Exact Binomial Test on Promotion vs. Demotion Asymmetry
Across the 1,111 queries with complete candidate pool evidence ($K=20$):
- **PROMOTED (No-CE incomplete $\to$ CE complete):** 380 queries ($34.20\%$)
- **DEMOTED (No-CE complete $\to$ CE incomplete):** 34 queries ($3.06\%$)
- **Discordant Pairs ($n_{\text{discordant}}$):** $380 + 34 = 414$
- **ALREADY_SATURATED (Concordant complete):** 566 queries ($50.95\%$)
- **UNRECOVERED (Concordant incomplete):** 131 queries ($11.79\%$)

Under the standard McNemar framework for paired binary transitions, the null hypothesis posits symmetric discordance:
$$H_0: P(\text{Promoted}) = P(\text{Demoted}) = 0.5$$

We computed the exact two-sided binomial test using `scipy.stats.binomtest(380, 414, p=0.5, alternative='two-sided')`:
- **Successes ($k$):** 380
- **Total Trials ($n$):** 414
- **Observed Proportion:** $0.917874$ ($91.79\%$)
- **Exact Two-Sided $p$-value:** **$4.14833 \times 10^{-75}$**
- **95% Clopper-Pearson Confidence Interval:** $[0.887128, 0.942457]$ ($[88.71\%, 94.25\%]$)

#### Methodological Assumptions & Scope
- **Assumptions:** Each query's evidence transition is modeled as an independent Bernoulli trial conditional on entering the discordant set. Reranking decisions for distinct queries are independent.
- **Scope Restriction:** This test strictly evaluates the **directional asymmetry of binary evidence completeness transitions** in the top-5 retrieval window. It does **not** evaluate downstream generation accuracy, semantic fluency, or universal causal efficacy across arbitrary corpora.

### 2. Mechanistic Analysis of the 34 Demoted Cases
All 34 demoted queries belong to the **bridge** question type (0 comparison queries were demoted). In HotpotQA, bridge queries require a multi-step chain across at least 2 distinct documents.

We tracked every individual gold evidence document across the 34 demoted queries ($34 \text{ queries} \times 2 \text{ gold docs} = 68 \text{ document instances}$):
- Exactly 1 gold document remained in the top-5: **`REMAINED_IN_TOP_N` ($n=34$)**
- Exactly 1 gold document fell out of the top-5: **`LEFT_TOP_N` ($n=34$)**

#### Rank Distribution Comparison

| Gold Document Category | Sample Size ($n$) | Missing Scores | Original BM25 Rank Mean $\pm$ Std | Original BM25 Rank Median (Range) | Cross-Encoder Rank Mean $\pm$ Std | Cross-Encoder Rank Median (Range) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Retained Gold Evidence** | 34 | 34 (100%) | $1.32 \pm 0.79$ | $1.0$ (1–5) | $1.18 \pm 0.57$ | $1.0$ (1–4) |
| **Demoted Gold Evidence** | 34 | 34 (100%) | $3.15 \pm 1.42$ | $3.0$ (1–5) | $9.06 \pm 4.01$ | $7.0$ (6–20) |

- **Original BM25 Ranks:** In 27 of 34 cases ($79.4\%$), the retained document was originally Rank 1. The demoted documents were distributed lower in the initial list: 11 at Rank 2, 4 at Rank 3, 6 at Rank 4, and 9 at Rank 5.
- **Reranked Positions:** Cross-encoders boosted the primary document to Rank 1 in 30 of 34 cases ($88.2\%$). However, the secondary bridge document was displaced: 13 documents fell immediately outside the cutoff to **Rank 6**, 6 fell to Rank 7, and 15 were scattered between Ranks 8 and 20.
- **Missing-Score Cases:** 34 / 34 ($100\%$). Raw cross-encoder logit scores were not serialized in `transition_records_1700.jsonl` (only discrete ordinal ranks were preserved).
- **Epistemic Caution:** Cross-encoder scores represent uncalibrated semantic similarity logits against the query string. These findings illustrate a **plausible retrieval mechanism**—namely, that cross-encoders strongly favor the passage sharing direct lexical overlap with the query, displacing the secondary bridge hop passage—rather than proving universal causality.

---

## 5. Task 9: Controlled Pilot Spending Plan & Cost Enforcement

We analyzed token telemetry across all 40 completed generation records from the pilot run to ground cost estimates in empirical data.

### Empirical Token Telemetry ($N=40$ generation calls)

| Metric | Prompt Tokens | Completion Tokens | Total Tokens |
| :--- | :---: | :---: | :---: |
| **Mean** | **753.25** | **3.17** | **871.70** |
| **Median** | 711.00 | 3.00 | 828.00 |
| **Minimum** | 476 | 1 | 579 |
| **Maximum** | 1,310 | 12 | 1,434 |
| **Standard Deviation** | 181.10 | 2.27 | 183.68 |

### Official Model Pricing (`gemini-3.8-flash`)
From `src/generation/profile.py` (`PRICING_GEMINI_FLASH`):
- **Input / Prompt Tokens:** $\$0.075$ per 1,000,000 tokens ($\$0.000000075$ per token)
- **Output / Completion Tokens:** $\$0.300$ per 1,000,000 tokens ($\$0.000000300$ per token)

$$\text{Cost}_{\text{call}} = (753.25 \times 0.000000075) + (3.17 \times 0.000000300) = \mathbf{\$0.0000574\text{ USD}}$$

### Comprehensive Pilot Spending Estimates

| Workload Scope | Outstanding Initial Requests | Expected Prompt Tokens | Expected Completion Tokens | Estimated Base Cost (USD) | Conservative Request Budget (w/ Retries) | Conservative Planning Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recovery Only (Q19, Q21, Q23, Q24)** | 6 | 4,520 | 19 | $\$0.0003$ | 8 | **$\$0.0005$** |
| **Milestone 50 Completion** | 58 | 43,688 | 184 | $\$0.0033$ | 73 | **$\$0.0042$** |
| **Full 100-Query Pilot Completion** | 158 | 119,014 | 502 | $\$0.0091$ | 200 | **$\$0.0115$** |

### Proposed Application Spending Ceiling ($1.00 USD)
- **Margin:** The conservative cost to complete Milestone 50 ($\$0.0042$) represents **$0.42\%$** of a $\$1.00$ ceiling. The full 100-query pilot ($\$0.0115$) represents **$1.15\%$** of the ceiling.
- **Enforcement Assessment in Existing Runner:**
  - `scripts/run_paired_pilot.py` currently computes cost *post hoc* (`compute_cost_usd`) and writes it to batch manifests. It does **not** have a pre-request dollar spending budget.
  - Google Cloud does not provide a synchronous, client-configurable hard billing ceiling via the Gemini API key itself.
  - However, the runner **does enforce a strict outbound request ceiling via `AttemptBudget` (`--max-http-attempts`)**.
  - Because 20 HTTP attempts cost at most $\approx \$0.0012$ USD, the request ceiling acts as a safe, deterministic financial proxy.
- **Protocol Recommendation:** Execute in small capped batches (e.g. `--batch-size 5 --max-http-attempts 20`), checkpointing and inspecting spending after every batch.

---

## 6. Authoritative GO / NO-GO Recommendation

### Verdict: **CONDITIONAL GO**

Execution of the next pilot batch is authorized under the following conditions:

1. **COMMAND INVARIANT:** Maintain `--profile free_tier` in the runner command.  
   **DO NOT PASS `--profile paid`**, which would alter `extra_params` and trigger a `ConfigurationMismatchError` that breaks resumption.
2. **CREDENTIAL INVARIANT:** Ensure the paid-tier API key is exported into `GEMINI_API_KEY_FREE`. Google will route requests through the paid project while the local application retains its frozen fingerprint `cdfed6b3...`.
3. **BATCHING CONSTRAINTS:** Execute Recovery Batch 13 first:
   ```powershell
   python scripts/run_paired_pilot.py --run-id pilot_20k_5n_20261027_183528 --resume --batch-size 5 --batch-number 13 --profile free_tier --delay 6.0 --max-http-attempts 20 --http-timeout 60.0
   ```
4. **MILESTONE VERIFICATION:** After Batch 13 recovers the 4 incomplete queries, verify that valid complete pairs reach 24 before progressing to Queries Q25–Q50.
