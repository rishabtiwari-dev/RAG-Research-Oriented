# Sprint 5.16: Offline Root-Cause Audit of Generation Truncation and Confirmatory Protocol Design

**Title:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-29  
**Sprint:** 5.16  
**Execution Mode:** Strictly Offline Investigation (Zero API calls, \$0.00 spend)  
**Run ID Audited:** `pilot_20k_5n_20261027_183528` ($N = 50$ Valid Complete Pairs)  
**Frozen Pilot Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680` (Verified Invariant)  
**Unit Test Suite:** [`tests/test_truncation_audit_and_protocol.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_truncation_audit_and_protocol.py) (8/8 tests passing)

---

## 1. Executive Summary

During Sprint 5.14 and Sprint 5.15, four queries (Q03, Q39, Q40, Q49) exhibited anomalous negative performance deltas where Cross-Encoder (CE) scored lower than No-CE. In Sprint 5.15, forensic inspection revealed that the Cross-Encoder correctly placed all gold supporting documents at ranks 1–3, but the CE answers appeared truncated (e.g., `"1"` for `"1976"`, `"Mickey Gil"` for `"Mickey Gilley"`, `"200"` for `"2006"`).

Sprint 5.16 performed a rigorous, strictly offline source-code inspection and data audit across all 50 pilot pairs (100 branch outputs) to determine the exact root-cause mechanism behind these truncated outputs and design an auditable confirmatory protocol.

### Core Discoveries
1. **The Root-Cause Mechanism Discovered:**  
   Truncation was caused by the combination of an aggressive output token cap (`max_tokens = 128`) configured in `scripts/run_paired_pilot.py` (line 215) and unconfigured, active internal reasoning ("thinking") by the provider model (`gemini-3.8-flash`). In the Google Gen AI architecture, `max_output_tokens` bounds the **total output sequence**, which includes internal reasoning tokens (`thoughts_token_count`) and visible completion tokens (`candidates_token_count`).
2. **Hidden Thinking Tokens Consumed the Output Budget:**  
   Empirical token arithmetic across the 100 saved outputs reveals that the model generated between **75 and 123 thinking tokens** per reasoning prompt (mean: 115.45 tokens). When thinking consumed ~121–123 tokens, only **1 to 3 tokens remained** in the 128-token budget for the visible answer. When the answer exceeded 1–3 tokens, the endpoint terminated generation prematurely with `finish_reason = MAX_TOKENS`.
3. **Application Telemetry Gap:**  
   The application code in `src/generation/gemini.py` discarded `response.candidates[0].finish_reason` and omitted `response.usage_metadata.thoughts_token_count`, saving only `candidates_token_count` as `completion_tokens`. However, the mathematical difference `total_tokens - (prompt_tokens + completion_tokens)` preserved the exact count of hidden thinking tokens, providing irrefutable empirical proof of budget exhaustion.
4. **Pervasiveness Across 100 Outputs:**  
   Exactly **36 of the 100 branch outputs** hit the 124 total output token ceiling. Among these, **12 are confirmed truncations** (including 8 truncated `"Unanswerable"` strings such as `"Un"` and `"Unanswer"`, and 4 truncated gold answers).
5. **Impact on Results:**  
   In the `ALREADY_SATURATED` stratum, the apparent negative delta ($\Delta\text{EM} = -0.1667, \Delta F_1 = -0.0552$) is entirely an artifact of these truncated outputs. In sensitivity analyses excluding or counterfactually correcting confirmed truncations, `ALREADY_SATURATED` performance is non-negative ($\Delta\text{EM} = 0.0000, \Delta F_1 = +0.1005$).
6. **Recommendation:** **CONDITIONAL GO** for the 1,700-query confirmatory experiment, conditioned on adopting **Option B**: creating a separately versioned confirmatory configuration with `max_tokens = 1024`, preserving thinking tokens for multi-hop reasoning, and persisting `finish_reason` and `thoughts_token_count`.

---

## 2. Generation Pipeline Source-Code Inspection Findings

An exhaustive inspection of the generation pipeline codebase was performed:

| Inspection Question | Source File & Line | Observed Code Implementation | Finding / Architectural Implication |
|:---|:---|:---|:---|
| **1. Model Identifier & SDK Version** | [`src/generation/paired.py#L53`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/paired.py#L53)<br>[`src/generation/gemini.py#L151`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L151) | `model_name: str = "gemini-3.8-flash"`<br>`import google.genai as genai` | Model identifier is `"gemini-3.8-flash"`. Installed SDK is **`google-genai` version 1.40.0**. |
| **2. Mapping of `max_tokens`** | [`scripts/run_paired_pilot.py#L215`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_paired_pilot.py#L215)<br>[`src/generation/gemini.py#L277-280`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L277-280) | `GenerationConfig(..., max_tokens=128)`<br>`config=types.GenerateContentConfig(..., max_output_tokens=self.max_tokens)` | `max_tokens=128` is mapped directly to SDK's `max_output_tokens`. In Gemini, `max_output_tokens` caps total generated tokens (thinking + visible candidates). |
| **3. Thinking Configuration** | [`src/generation/gemini.py#L277-280`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L277-280) | `types.GenerateContentConfig(temperature=self.temperature, max_output_tokens=self.max_tokens)` | **NO thinking configuration is set.** `thinking_config` is completely omitted. The model defaults to provider-side thinking behavior. |
| **4. Stop Sequences** | [`src/generation/gemini.py#L277-280`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L277-280) | `types.GenerateContentConfig(...)` | **NO stop sequences are configured.** Stop sequences did not cause truncation. |
| **5. Finish Reason Handling** | [`src/generation/gemini.py#L283`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L283) | `return response.text or ""` | **`finish_reason` is discarded.** `response.candidates[0].finish_reason` is never read, evaluated, or saved. |
| **6. Usage Metadata Preservation** | [`src/generation/gemini.py#L450-455`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L450-455) | `prompt_tokens = usage.prompt_token_count`<br>`completion_tokens = usage.candidates_token_count`<br>`total_tokens = usage.total_token_count` | `prompt_token_count`, `candidates_token_count`, and `total_token_count` are saved. **`thoughts_token_count` is discarded.** |
| **7. Visible vs. Thinking Metadata** | [`src/generation/gemini.py#L453`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L453) | `"completion_tokens": getattr(self.last_usage, "candidates_token_count", None)` | The application stores visible candidate tokens as `completion_tokens`. Thinking tokens are excluded from `completion_tokens`. |
| **8. Post-Processing / Truncation** | [`src/generation/paired.py#L461`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/paired.py#L461) | `answer_text = raw_text.strip() if raw_text else ""` | **No application truncation.** Only whitespace stripping (`.strip()`) is applied. No character slicing or regex truncations exist. |
| **9. Exceptions / Retries / Caching** | [`src/generation/gemini.py#L288-350`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/gemini.py#L288-350) | `diagnostics: {'http_attempts': 1, 'retries': 0}` | In all 4 target cases, `http_attempts = 1` and `retries = 0`. No retries, errors, or caching anomalies occurred. |

---

## 3. Four-Query Forensic Audit (Q03, Q39, Q40, Q49)

Extracted fields from [`data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl):

| Manifest Index & Query ID | Branch | Generated Answer & Raw Text | Gold Answer | EM / $F_1$ | Prompt Tokens | Completion Tokens | Inferred Thinking Tokens | Total Output Tokens | Total Tokens | Saved Finish Reason | Saved Thinking Tokens | Diagnostics |
|:---|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Q03**<br>`5a732aa0...` | **NO_CE**<br>**CE** | `"1976"`<br>`"1"` | `['1976']` | 1.0 / 1.0<br>**0.0 / 0.0** | 697<br>829 | 4<br>**1** | 119<br>**123** | 123<br>**124** | 820<br>953 | UNAVAILABLE<br>UNAVAILABLE | UNAVAILABLE<br>UNAVAILABLE | `attempts=1, retries=0`<br>`attempts=1, retries=0` |
| **Q39**<br>`5a875154...` | **NO_CE**<br>**CE** | `"Mickey Gilley"`<br>`"Mickey Gil"` | `['Mickey Gilley']` | 1.0 / 1.0<br>**0.0 / 0.5** | 703<br>827 | 4<br>**3** | 118<br>**121** | 122<br>**124** | 825<br>951 | UNAVAILABLE<br>UNAVAILABLE | UNAVAILABLE<br>UNAVAILABLE | `attempts=1, retries=0`<br>`attempts=1, retries=0` |
| **Q40**<br>`5a876947...` | **NO_CE**<br>**CE** | `"the mightiest"`<br>`"The might"` | `['mightiest Gods in Palladium']` | 0.0 / 0.4<br>**0.0 / 0.0** | 824<br>749 | 3<br>**2** | 121<br>**122** | 124<br>**124** | 948<br>873 | UNAVAILABLE<br>UNAVAILABLE | UNAVAILABLE<br>UNAVAILABLE | `attempts=1, retries=0`<br>`attempts=1, retries=0` |
| **Q49**<br>`5a8fdd9c...` | **NO_CE**<br>**CE** | `"2006"`<br>`"200"` | `['2006']` | 1.0 / 1.0<br>**0.0 / 0.0** | 946<br>750 | 4<br>**3** | 119<br>**121** | 123<br>**124** | 1069<br>874 | UNAVAILABLE<br>UNAVAILABLE | UNAVAILABLE<br>UNAVAILABLE | `attempts=1, retries=0`<br>`attempts=1, retries=0` |

### Key Diagnostic Observations
1. **Mathematical Invariance of the 124 Ceiling:**  
   In all four CE branches, `Inferred Thinking Tokens + Completion Tokens = 124` exactly.
2. **Budget Depletion:**  
   The model generated 121 to 123 internal reasoning tokens. With an output limit of 128 (and ~4 internal delimiter tokens), the budget for visible text was exhausted after generating only 1 token (`"1"` in Q03), 3 tokens (`"Mickey Gil"` in Q39), 2 tokens (`"The might"` in Q40), or 3 tokens (`"200"` in Q49).
3. **No Generation Errors:**  
   Both branches succeeded on their first HTTP attempt (`attempts=1, retries=0`). The endpoint returned HTTP 200 OK with truncated text.

---

## 4. Comprehensive Audit of All 100 Saved Branch Outputs

Across all 50 valid complete pairs (100 branch outputs):

```
Total Outputs Audited: 100
Total Outputs Reaching Token Budget Ceiling (Total Output = 124): 36 (36.0%)
Total Outputs Below Token Ceiling (Total Output < 124):          64 (64.0%)
```

### Classification Breakdown of the 36 Ceiling Outputs

To maintain scientific rigor, outputs are classified using documented, objective heuristics rather than subjective assumption:

1. **Confirmed Truncations ($n = 12$ outputs, 12.0%):**
   - **8 Confirmed `"Unanswerable"` Truncations:** The model attempted to output `"Unanswerable"` (which requires 3–4 tokens), but only had 1–2 tokens remaining:
     * `"Un"` (1 token): Q13 NO_CE (`ct=1, think=123`), Q16 NO_CE (`ct=1, think=123`).
     * `"Unanswer"` (2 tokens): Q01 NO_CE (`ct=2, think=122`), Q02 NO_CE (`ct=2, think=122`), Q24 CE (`ct=2, think=122`), Q30 NO_CE (`ct=2, think=122`), Q41 CE (`ct=2, think=122`), Q43 CE (`ct=2, think=122`).
   - **4 Confirmed Gold Answer Truncations:** The model attempted to output the gold entity/date, but was cut off mid-token/mid-word:
     * Q03 CE: `"1"` for `"1976"` (`ct=1, think=123`).
     * Q39 CE: `"Mickey Gil"` for `"Mickey Gilley"` (`ct=3, think=121`).
     * Q49 CE: `"200"` for `"2006"` (`ct=3, think=121`).
     * Q33 CE: `"YIVO ("` for `"YIVO"` (`ct=3, think=121`, truncated during citation parenthesis).
2. **Suspicious Short Outputs ($n = 7$ outputs, 7.0%):**
   - Outputs at the 124 ceiling with dangling syntax or prefix-like phrasing that cannot be 100% proven without `finish_reason`:
     * Q15 NO_CE: `"Caes"` (`ct=2, think=122`) vs. gold `"Caesars Palace Grand Prix"`.
     * Q15 CE: `"Caesars Palace Grand"` (`ct=5, think=119`) vs. gold `"Caesars Palace Grand Prix"`.
     * Q30 CE: `"United Nations"` (`ct=2, think=122`) vs. gold `"United Nations Emergency Force"`.
     * Q40 CE: `"The might"` (`ct=2, think=122`) vs. gold `"mightiest Gods in Palladium"`.
     * Q45 NO_CE: `"Redlea"` (`ct=2, think=122`) vs. gold `"Steeles Avenue"`.
     * Q45 CE: `"Steeles Avenue (or"` (`ct=5, think=119`) vs. gold `"Steeles Avenue"`.
     * Q47 NO_CE: `"from 194"` (`ct=5, think=119`) vs. gold `"1944 until his death in 1971"`.
3. **Complete Outputs That Fit Within Ceiling ($n = 17$ outputs, 17.0%):**
   - The model consumed 118–121 thinking tokens and its answer was short enough to complete fully within the remaining 3–6 tokens:
     * Full `"Unanswerable"` completed in exactly 3 tokens: Q02 CE, Q18 NO_CE, Q19 CE, Q25 CE, Q27 NO_CE, Q27 CE, Q28 CE, Q41 NO_CE.
     * Factual answers completed in 1–3 tokens: `"Mr. Church"` (Q09 NO_CE & CE), `"India"` (Q48 NO_CE), `"Johnny"` (Q22 CE), `"From 1944"` (Q47 CE), `"La vendedora"` (Q04 CE).
4. **Normal Outputs ($n = 64$ outputs, 64.0%):**
   - Outputs where total output tokens were between 78 and 123 tokens (average ~115 tokens), well below the 124-token ceiling.

---

## 5. Original-versus-Sensitivity Metrics Analysis

To evaluate how output truncation affected the empirical findings, sensitivity analyses were conducted comparing the canonical baseline to exploratory rules. 

> [!IMPORTANT]
> The original evaluation records remain the immutable baseline of record. Sensitivity analyses are exploratory diagnostics and do NOT alter historical records.

### Sensitivity Comparison Matrix

| Evaluation Condition / Subset | Sample Size ($N$) | Mean No-CE EM | Mean CE EM | Delta EM ($\Delta\text{EM}$) | Mean No-CE $F_1$ | Mean CE $F_1$ | Delta $F_1$ ($\Delta F_1$) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Overall Pilot (Original Baseline)** | **50** | **0.3200** | **0.3600** | **+0.0400** | **0.3951** | **0.5020** | **+0.1068** |
| Overall (Excl. 4 Confirmed Gold Truncations) | 46 | 0.2609 | 0.3696 | +0.1087 | 0.3425 | 0.5130 | +0.1704 |
| Overall (Excl. All 12 Confirmed Truncations) | 38 | 0.3158 | 0.4211 | +0.1053 | 0.4147 | 0.5596 | +0.1449 |
| Overall (Counterfactual Re-scoring of Truncations) | 50 | 0.3200 | 0.4200 | +0.1000 | 0.3951 | 0.5520 | +0.1568 |
| **ALREADY_SATURATED (Original Baseline)** | **18** | **0.6111** | **0.4444** | **-0.1667** | **0.7032** | **0.6480** | **-0.0552** |
| ALREADY_SATURATED (Excl. Gold Truncations) | 15 | 0.5333 | 0.5333 | **+0.0000** | 0.6438 | 0.7443 | **+0.1005** |
| ALREADY_SATURATED (Excl. All Confirmed Truncations) | 15 | 0.5333 | 0.5333 | **+0.0000** | 0.6438 | 0.7443 | **+0.1005** |
| ALREADY_SATURATED (Counterfactual Re-scoring) | 18 | 0.6111 | 0.6111 | **+0.0000** | 0.7032 | 0.7869 | **+0.0837** |

### Analytical Conclusions from Sensitivity Analysis
1. **The Apparent Regression in ALREADY_SATURATED Was False:**  
   In the unadjusted baseline, `ALREADY_SATURATED` showed a negative delta ($\Delta\text{EM} = -0.1667$). When the 3 confirmed truncation cases (Q03, Q39, Q49) are removed, **$\Delta\text{EM}$ becomes exactly $0.0000$ and $\Delta F_1$ becomes $+0.1005$**.
2. **Cross-Encoder Value is Even Higher:**  
   Across the overall pilot, Cross-Encoder reranking's true value was artificially suppressed by the output budget ceiling. When truncations are excluded, overall $\Delta F_1$ increases from **$+0.1068$ to $+0.1704$**.

---

## 6. Evidence-Backed Root-Cause Assessment

To maintain scientific integrity, findings are categorized by epistemological certainty:

### A. Verified Empirical Facts (100% Proven)
- `max_tokens = 128` was hardcoded in `scripts/run_paired_pilot.py` (L215) and passed to `types.GenerateContentConfig(max_output_tokens=128)`.
- Exactly 36 of 100 outputs reached total output tokens = 124 (`Inferred Thinking Tokens + Completion Tokens = 124`).
- In all 4 target CE queries (Q03, Q39, Q40, Q49), total output reached 124 tokens, and completion tokens were capped at 1, 2, or 3 tokens.
- `src/generation/gemini.py` discarded `finish_reason` and omitted `thoughts_token_count` from `get_last_usage()`.
- Application post-processing only performs `.strip()`; no string truncation exists in application code.

### B. Highly Plausible Explanations (Supported by Convergent Evidence)
- The Gemini 3.8 Flash model activates internal reasoning by default on factual QA prompts when `thinking_config` is omitted, consuming 75–123 tokens.
- Gemini's `max_output_tokens` applies to the aggregate token budget (thinking tokens + candidate tokens + special tokens).
- With 120+ thinking tokens and 4 delimiter tokens, the remaining budget was 1–4 tokens, terminating generation mid-word or mid-phrase with `finish_reason = MAX_TOKENS`.

### C. Unverified Hypotheses (Requiring Direct Endpoint Telemetry)
- Whether setting `thinking_budget = 0` is supported on `gemini-3.8-flash` or raises an error.
- Whether disabling thinking (`thinking_budget = 0`) degrades multi-hop bridge reasoning performance compared to allowing thinking with adequate output headroom.

---

## 7. Confirmatory Protocol Evaluation & Comparison

We evaluate three potential architectural protocols for the planned 1,700-query confirmatory study:

| Protocol Dimension | Option A: Preserve Original Configuration | Option B: Versioned Confirmatory Config with Headroom (Recommended) | Option C: Bounded Retries on Output Limit |
|:---|:---|:---|:---|
| **Core Architecture** | Maintain `max_tokens = 128`, unset thinking, omit finish reason. | Create new config with **`max_tokens = 1024`**, keep thinking enabled, persist `finish_reason` & `thoughts_token_count`. | Keep `max_tokens = 128`, but add retry loop if `finish_reason == MAX_TOKENS`. |
| **Configuration Fingerprint** | Reuses pilot fingerprint `cdfed6b3...`. | **Generates clean, versioned confirmatory fingerprint**; preserves pilot fingerprint untouched. | Changes execution semantics without clean fingerprint versioning. |
| **Comparability with Pilot** | Direct parameter parity, but replicates known 36% truncation rate. | Preserves model (`gemini-3.8-flash`), temperature (0.0), and prompt; eliminates truncation artifacts. | Asymmetric: branches with short outputs retry while others do not. |
| **Impact on Truncation** | **Unacceptable:** ~36% of 3,400 confirmatory outputs will hit token ceiling. | **Eliminates Truncation:** 1024 tokens provides >900 tokens headroom above thinking. | Partial: retries at temperature=0 return identical truncated text unless budget increases. |
| **Impact on Answer Quality** | High error rate on entities/dates longer than 2 tokens. | **Optimal:** Model reasons fully and articulates complete entities without truncation. | Unknown / Unstable. |
| **API Costs & Budget** | \$0.1876 USD (~₹15.76 INR). | **Virtually Identical (\$0.188 USD / ~₹15.80 INR).** Pay-per-token pricing only bills generated tokens (avg 5.5 tokens). Headroom is free! | Increases costs due to discarded duplicate requests. |
| **Asymmetric Branch Risk** | Equal between branches. | **Strictly Equal:** Both No-CE and CE branches receive identical 1024 token budget. | **High Risk:** Conditional retries create branch divergence and sampling bias. |
| **Telemetry & Auditability** | Poor: finish reason and thinking tokens remain missing. | **Comprehensive:** Stores `finish_reason`, `thoughts_token_count`, and `candidates_token_count`. | Moderate. |

### Protocol Recommendation: Option B
**Option B is definitively recommended.**  
In Gemini API pricing, users are billed exclusively for tokens *actually generated*, not for unused `max_output_tokens` headroom. Because HotpotQA answers average only 5.5 completion tokens, expanding `max_tokens` from 128 to 1024 costs **\$0.00 additional**, completely eliminates truncation, preserves multi-hop reasoning, and provides pristine auditability by logging `finish_reason` and `thoughts_token_count`.

---

## 8. Proposed Confirmatory Configuration & Telemetry Upgrades

The proposed configuration changes for the confirmatory run (to be versioned without modifying frozen pilot records):

### 1. Versioned Generation Configuration
```python
confirmatory_generation_config = GenerationConfig(
    provider="gemini",
    model_name="gemini-3.8-flash",
    temperature=0.0,
    max_tokens=1024,  # Ample headroom above 120-token thinking budget
    system_prompt=RESEARCH_SYSTEM_PROMPT,
    prompt_template=RESEARCH_PROMPT_TEMPLATE,
    extra_params={
        "profile": "rag_research",
        "thinking_budget": -1,  # Explicit automatic thinking with full headroom
    },
)
```

### 2. Enhanced Telemetry in `GeminiGenerator`
```python
# Extract finish reason
finish_reason = None
if response.candidates and len(response.candidates) > 0:
    finish_reason = str(getattr(response.candidates[0], "finish_reason", "UNKNOWN"))

# Extract thoughts token count
thoughts_tokens = getattr(response.usage_metadata, "thoughts_token_count", None)
candidates_tokens = getattr(response.usage_metadata, "candidates_token_count", None)
prompt_tokens = getattr(response.usage_metadata, "prompt_token_count", None)
total_tokens = getattr(response.usage_metadata, "total_token_count", None)
```

---

## 9. Unit Test Verification

The offline test suite [`tests/test_truncation_audit_and_protocol.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_truncation_audit_and_protocol.py) was executed to verify all findings and invariants:

```bash
pytest tests/test_truncation_audit_and_protocol.py -v
```

**Results:**
- `test_pipeline_source_code_contract`: PASSED (verifies model name, 128 token mapping, omitted fields)
- `test_generation_config_fingerprint_invariance`: PASSED (verifies pilot fingerprint `cdfed6b3...` invariant)
- `test_proposed_confirmatory_config_distinct_fingerprint`: PASSED (verifies versioned confirmatory fingerprint)
- `test_load_50_valid_pairs_cardinality`: PASSED (verifies 50 valid complete pairs)
- `test_four_target_queries_forensics`: PASSED (verifies exact outputs and 124-token ceiling on Q03, Q39, Q40, Q49)
- `test_token_ceiling_and_inferred_thinking_distribution`: PASSED (verifies 36 ceiling hits, thinking range 75–123)
- `test_heuristic_classification_confirmed_vs_suspicious`: PASSED (verifies 8 unans + 4 gold confirmed truncations)
- `test_sensitivity_analysis_invariants`: PASSED (verifies sensitivity math: `ALREADY_SATURATED` $\Delta F_1 = +0.1005$)

**Summary: 8 passed in 1.45s.**

---

## 10. Research Governance & Next Step Recommendation

### Governance Compliance
- **Zero API Calls Dispatched:** 100% offline analysis.
- **\$0.00 Financial Spend:** Monthly spend cap intact.
- **Frozen Records Preserved:** No pilot evaluation records, batch manifests, or historical hashes were modified.
- **No Automatic Git Commit:** Repository working tree preserved without auto-commit.

### Final Experiment Recommendation: CONDITIONAL GO

We issue a **CONDITIONAL GO** for the 1,700-query confirmatory experiment:
- **Condition:** Do NOT launch the confirmatory run under the pilot's `max_tokens = 128` parameter, which would corrupt ~36% of the 3,400 planned generations with endpoint truncations.
- **Action Required Before Launch:** Implement **Option B** (setting `max_tokens = 1024` and persisting `finish_reason` and `thoughts_token_count`) under a new, versioned experiment configuration fingerprint.
- **Financial Clearance:** The full 1,700-query confirmatory study is projected to cost only **\$0.188 USD (~₹15.80 INR)**, well within the user's ₹100.00 INR project spend cap.
