# Sprint 7 Closure Report: Research Freeze, Artifact Inventory & Audit Discrepancy Closure

**Project Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*  
**Repository:** `C:\Users\Rishab Tiwari\Desktop\rag-research`  
**Primary Confirmatory Run ID:** `confirmatory_20k_5n_20261029_095900`  
**Historical Pilot Run ID:** `pilot_20k_5n_20261027_183528`  
**Document ID:** `SPRINT-7-FREEZE-CLOSURE-20261030`  
**Date:** October 30, 2026  
**Sprint 7 Completion Status:** **PASS** (Independently verified from raw disk artifacts)

---

## 1. Research Objective and Experiment Identity

### 1.1 Research Question
How does neural cross-encoder reranking affect downstream multi-hop question-answering accuracy (`Exact Match` and `Token F1`) when evaluated through pre-reranking evidence coverage in the first-stage candidate pool ($K = 20$) and evidence transitions across a fixed final-context boundary ($N = 5$)?

### 1.2 Frozen Experimental Identity
All confirmatory and pilot parameters were verified directly from [run_config.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_config.json), [run_manifest.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_manifest.json), and [manifest_1700.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/manifest_1700.json):

| Parameter | Confirmatory Experiment (`N = 1,700`) | Historical Pilot (`N = 50` of `100`) | Verification Source |
| :--- | :--- | :--- | :--- |
| **Run ID** | `confirmatory_20k_5n_20261029_095900` | `pilot_20k_5n_20261027_183528` | `run_config.json` / `run_manifest.json` |
| **Benchmark Dataset** | HotpotQA `dev_distractor` ($7,404$ eligible queries) | HotpotQA `dev_distractor` ($7,404$ eligible queries) | `data/dataset_preparation/eligibility/population.jsonl` |
| **Canonical Corpus** | $66,576$ documents; $18,005$ required evidence units | $66,576$ documents; $18,005$ required evidence units | `corpus_documents.jsonl` / `required_evidence.jsonl` |
| **Manifest Sample Size** | $1,700$ stratified queries (nesting all $100$ pilot queries) | $100$ stratified queries ($50$ evaluated in pilot) | `manifest_1700.json` / `pilot_manifest.json` |
| **Stratification Seed** | `42` | `42` | `manifest_1700.json` / `pilot_manifest.json` |
| **First-Stage Retriever** | `BM25Retriever` ($K = 20$ candidate pool) | `BM25Retriever` ($K = 20$ candidate pool) | `run_config.json` |
| **Final Context Budget** | $N = 5$ documents (`NO_CE` vs. `CE`) | $N = 5$ documents (`NO_CE` vs. `CE`) | `run_config.json` |
| **Cross-Encoder Model** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `run_config.json` |
| **Generator Provider & Model** | `gemini` / `gemini-3.8-flash` | `gemini` / `gemini-3.8-flash` | `run_config.json` |
| **Decoding Parameters** | `temperature = 0.0`, `top_p = 1.0`, `max_tokens = 1024` | `temperature = 0.0`, `top_p = 1.0`, `max_tokens = 128` | `scripts/run_confirmatory_1700.py` / `scripts/run_paired_pilot.py` |
| **Credential Profile** | `free_tier` (`GEMINI_API_KEY_FREE` -> `RAG-R`) | `free_tier` (`GEMINI_API_KEY_FREE` -> `RAG-R`) | `run_config.json` |

---

## 2. Manifest and Configuration Fingerprints

Every cryptographic fingerprint was independently recomputed from raw data structures using the repository's canonical serialization functions:

1. **Confirmatory Manifest Fingerprint (`manifest_1700.json`):**
   - **Recorded & Verified Value:** `3ca604fb85a444bd83eaa7173a3124986cf6bfed9c7b11129e08a7c1f31b3ca2`
   - **Canonical Procedure ([`create_or_load_1700_manifest`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/build_transition_matrix_1700.py#L168-L170)):**
     `hashlib.sha256(json.dumps(manifest["questions"], sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()`
   - **Verification Result:** Exact match across `manifest_1700.json`, `run_config.json`, `run_manifest.json`, and `confirmatory_1700_final_stats.json`.

2. **Historical Pilot Manifest Fingerprint (`pilot_manifest.json`):**
   - **Recorded & Verified Value:** `086f5ce4d99ef7fd153625c7b5435b8be9c2543a4a0d8944404b25640e26aae6`
   - **Canonical Procedure ([`create_pilot_manifest`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/create_pilot_manifest.py#L106-L107)):**
     `hashlib.sha256(json.dumps(pilot_manifest["questions"], sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()`
   - **Verification Result:** Exact match across `pilot_manifest.json` and `data/pilot/runs/pilot_20k_5n_20261027_183528/run_config.json`.

3. **Confirmatory Generation Configuration Fingerprint:**
   - **Recorded & Verified Value:** `184e9d8dd2db2dafd08994cd0f4e8b56bbf94b12d5c939b508009bd58508dd1f`
   - **Canonical Procedure ([`GenerationConfig.compute_fingerprint`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/generation/paired.py#L77-L93)):**
     SHA-256 over `json.dumps(canonical_dict, sort_keys=True, separators=(",", ":"))` with `model_name="gemini-3.8-flash"`, `temperature="0.0000"`, `max_tokens=1024`, `top_p="1.0000"`, `system_prompt=RESEARCH_SYSTEM_PROMPT`, `prompt_template=RESEARCH_PROMPT_TEMPLATE`, `max_retries=3`, `retry_backoff_base="1.00"`, and `extra_params={"profile": "free_tier"}`.
   - **Verification Result:** Exact match across `run_config.json`, `run_manifest.json`, `confirmatory_1700_final_stats.json`, and all `3,400` reconciled branch records in `evaluation_records.jsonl`.

4. **Historical Pilot Generation Configuration Fingerprint:**
   - **Recorded & Verified Value:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`
   - **Canonical Procedure:** Identical to the confirmatory fingerprint except `max_tokens=128` ([`run_paired_pilot.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_paired_pilot.py#L211-L217)).
   - **Verification Result:** Exact match across `data/pilot/runs/pilot_20k_5n_20261027_183528/run_config.json` and all pilot evaluation records.

---

## 3. Authoritative Artifact Locations & SHA-256 Inventory

The machine-readable SHA-256 inventory has been generated at [frozen_artifact_inventory.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/frozen_artifact_inventory.json). All 11 authoritative files are present on disk and verified:

| # | Repository-Relative Path | Format | Size (Bytes) | Physical Lines | Parsed JSONL Records / Structural JSON Counts | SHA-256 Checksum | Status |
| :- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | [corpus_documents.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/dataset_preparation/corpus/corpus_documents.jsonl) | `jsonl` | `96,362,097` | `66,576` | `66,576` parsed records (`0` corrupt lines) | `20906d9c48878c9a2ccd2071a79747a6ad389f184e42fb8f14aa84f15351a668` | `VERIFIED` |
| 2 | [required_evidence.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/dataset_preparation/evidence/required_evidence.jsonl) | `jsonl` | `6,985,585` | `18,005` | `18,005` parsed records (`0` corrupt lines) | `6ce86e1276dff2f1be97cf349cd26f13e20925b90ead722e1dd6be592bc42e6b` | `VERIFIED` |
| 3 | [pilot_manifest.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/pilot_manifest.json) | `json` | `49,530` | `1,378` | JSON object: `9` top-level keys, `100` questions, `6` strata | `069fccbfb35d5388d2c38ba22ffbcc915597727030098a6346a123a6239ee641` | `VERIFIED` |
| 4 | [evaluation_records.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl) *(Pilot)* | `jsonl` | `575,003` | `85` | `85` parsed records (`50` valid pairs, `35` superseded failed lines; `50` reconciled unique valid pairs) | `510a5b2bbdaf1f3db1b1811a0af0142f91619c951f25d9e6ff2a4538bda7fb84` | `VERIFIED` |
| 5 | [manifest_1700.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/manifest_1700.json) | `json` | `887,963` | `24,555` | JSON object: `9` top-level keys, `1,700` questions, `6` strata | `a50e172e2a80eb3cc511a579c7c9bc71fe968292d3f5324fbdcc47f0b133d51f` | `VERIFIED` |
| 6 | [transition_records_1700.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_records_1700.jsonl) | `jsonl` | `1,939,681` | `1,700` | `1,700` parsed records (`0` corrupt lines) | `23ce3edd0fea27eac96ffe98d92b2dda4b581f1560810b43edf0b746b0e832d5` | `VERIFIED` |
| 7 | [run_config.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_config.json) | `json` | `639` | `15` | JSON object: `13` top-level keys (`k=20`, `n=5`, `seed=42`) | `83058cd2386871fdf302fdd3e489d5164071eb669e9c5260bb90c9fabc1e702b` | `VERIFIED` |
| 8 | [run_manifest.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_manifest.json) | `json` | `950` | `28` | JSON object: `17` top-level keys (`1,700` valid pairs, `3,409` dispatched calls) | `2021ae10f5a42bbbd3243bce8fc113d6d0f16e565aba9b884c96d6552f7b5b03` | `VERIFIED` |
| 9 | [evaluation_records.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl) *(Confirmatory)* | `jsonl` | `11,575,088` | `1,706` | `1,706` parsed records (`1,700` valid pairs, `6` superseded failed lines; `1,700` reconciled unique valid pairs) | `2793decfcbc6be1a0a703b9db7c8f13268f7a973a5574088fbc6ee99d22c276b` | `VERIFIED` |
| 10 | [confirmatory_1700_final_stats.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json) | `json` | `22,016` | `765` | JSON object: `7` top-level keys (`25` stratum objects across Tables 1–5 + telemetry) | `09b69017dffef5064d5a90450ef6b62aeddfeb442e6a539a453bfb40bf79e69b` | `VERIFIED` |
| 11 | [pre_manuscript_audit_20261030.md](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/audits/pre_manuscript_audit_20261030.md) | `markdown` | `38,213` | `280` | Markdown report (`33` section headings) | `8058bc061dadf85a93c94a4100b11740c0a685b6fa8c191b72941ab6d0214ca6` | `VERIFIED` |

---

## 4. Data Immutability Statement

All 11 artifacts listed in Section 3 and recorded in [frozen_artifact_inventory.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/frozen_artifact_inventory.json) constitute **frozen, read-only scientific evidence**. Under the project's research freeze policy:
1. No raw evaluation ledger (`evaluation_records.jsonl`), manifest (`manifest_1700.json`, `pilot_manifest.json`), transition ledger (`transition_records_1700.jsonl`), frozen run configuration (`run_config.json`, `run_manifest.json`), or initial statistical output (`confirmatory_1700_final_stats.json`) may be modified, overwritten, reformatted, or deleted.
2. Historical sprint reports in `docs/` are preserved exactly as written; documentation discrepancies identified during the pre-manuscript audit are formally closed in Section 6 below rather than through silent retroactive edits.
3. Automated tests in [test_sprint7_8_freeze_and_stats.py](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_sprint7_8_freeze_and_stats.py) independently recompute the SHA-256 digest of every inventoried file directly from disk bytes to enforce zero byte-level drift.

---

## 5. Audit Methodology and Summary of Findings

In [pre_manuscript_audit_20261030.md](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/audits/pre_manuscript_audit_20261030.md) (currently untracked in Git at `docs/audits/pre_manuscript_audit_20261030.md`), an independent read-only audit verified:
- **Reconciliation & Cardinality:** All `1,706` physical lines in `evaluation_records.jsonl` parse as valid JSON (`0` corrupt lines). Deterministic reconciliation via [`ResumptionManager.get_reconciled_records`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/experiment/resumption.py#L334-L372) yields `1,700` unique valid paired records (`is_valid_pair == True`, `status == "COMPLETED"`) matching the `1,700` unique query IDs in `manifest_1700.json` and `transition_records_1700.jsonl` 1-to-1, while superseding `6` transient failure records (Raw Lines `9, 382, 383, 384, 385, 386`).
- **Context & Metric Exactness:** Across all `1,700` queries (`3,400` branch outputs), `no_ce_candidate_ids` and `ce_candidate_ids` match `transition_records_1700.jsonl` with `0` mismatches, and independent recomputation of [`compute_exact_match`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/answer_metrics.py#L49-L60) and [`compute_token_f1`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/evaluation/answer_metrics.py#L63-L100) matches the stored `no_ce_em`, `ce_em`, `no_ce_f1`, `ce_f1`, `delta_em`, and `delta_f1` fields on all `1,700` records (`0` discrepancies).
- **Aggregate Statistical Reproduction:** All `25` stratum objects across Tables 1–5 in `confirmatory_1700_final_stats.json` were reproduced to machine precision (`< 1e-12`).

---

## 6. Formal Discrepancy Register and Resolution Evidence

Four narrative and accounting discrepancies (`D-1` through `D-4`) were identified during the pre-manuscript audit. None affect the underlying paired generations or statistical tables, and all four are formally resolved below.

### Summary Register

| ID | Discrepancy Title | Scope | Impact on Raw Data / Tables | Resolution Status |
| :--- | :--- | :--- | :--- | :--- |
| **D-1** | `MAX_TOKENS` Query Identifiers in Historical Report Prose | Narrative only (`docs/sprint6_0_confirmatory_1700_final_report.md` §6) | None (`0` impact on metrics; Table 6 count `2` is exact) | **CLOSED** (Verified from raw ledger) |
| **D-2** | Supporting Evidence Units vs. Distinct Gold Documents | Terminology precision (`manifest_1700.json` vs. `transition_records_1700.jsonl`) | None (`0` impact on coverage or transition classification) | **CLOSED** (Verified from manifest & transition ledger) |
| **D-3** | Dispatched Calls (`3,409`) & `9 UNKNOWN` vs. Reconciled Branches (`3,400`) | Runner resumption counter in `run_manifest.json` vs. Table 6 | None (`0` impact on 1,700 reconciled pairs or token sums) | **CLOSED** (Verified from runner code & raw ledger) |
| **D-4** | Verification Test Suite Counts (`47` vs. `200`) and Local Cost Estimate vs. Provider Billing | Reporting precision across sprint documents | None (`0` impact on experimental data) | **CLOSED** (Verified from `pytest` collection & token ledger) |

---

### D-1 — Resolution of `MAX_TOKENS` Query Identifiers

#### Verified Factual Evidence from `evaluation_records.jsonl`
Scanning all `3,400` reconciled branch outputs in [evaluation_records.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl) confirms that exactly **2 branch outputs** (`0.06%`) terminated with `finish_reason == "MAX_TOKENS"`, and the remaining **3,398 branch outputs** (`99.94%`) terminated with `finish_reason == "STOP"`. Both `MAX_TOKENS` events occurred on the `NO_CE` branch:

1. **Query ID `5a7736bc554299373536021b` (Manifest 1-Based Index Q#148, Raw JSONL Line 149):**
   - **Question Metadata:** Gold answer `"Giovanni Battista Viotti"`, 2-hop bridge, transition category `UNRECOVERED` (pre-reranking pool coverage `2/2`, `NO_CE` top-5 coverage `1/2`, `CE` top-5 coverage `1/2`).
   - **`NO_CE` Branch Telemetry:** `finish_reason = "MAX_TOKENS"`, `prompt_tokens = 570`, `completion_tokens = 39`, `thinking_tokens = 981`, `total_tokens = 1,590` ($\text{completion} + \text{thinking} = 39 + 981 = 1,020 \approx 1,024$ token cap).
   - **Observed `NO_CE` Output & Truncation:** `'Antonio Lucio Vivaldi (or Antonio Vivaldi) (or Unanswerable)\nWait, let\'s think: Is Antonio Vivaldi strictly provable to have an "Italian'` — the visible response emitted an initial guess followed by inline self-correction text and was cut off mid-sentence when combined reasoning plus visible tokens reached the 1,024-token ceiling (`no_ce_em = 0.0`, `no_ce_f1 = 0.2727`).
   - **Paired `CE` Branch Telemetry:** `finish_reason = "STOP"`, `prompt_tokens = 574`, `completion_tokens = 2`, `thinking_tokens = 472`, `total_tokens = 1,048`, `ce_answer = "Unanswerable"`, `ce_em = 0.0`, `ce_f1 = 0.0`.

2. **Query ID `5a84b2995542994c784dda11` (Manifest 1-Based Index Q#500, Raw JSONL Line 506):**
   - **Question Metadata:** Gold answer `"Unsane"`, 2-hop bridge, transition category `PROMOTED` (`pool` coverage `2/2`, `NO_CE` top-5 coverage `1/2`, `CE` top-5 coverage `2/2`).
   - **`NO_CE` Branch Telemetry:** `finish_reason = "MAX_TOKENS"`, `prompt_tokens = 448`, `completion_tokens = 39`, `thinking_tokens = 981`, `total_tokens = 1,468` ($\text{completion} + \text{thinking} = 39 + 981 = 1,020 \approx 1,024$ token cap).
   - **Observed `NO_CE` Output & Truncation:** `'Magic Magic, One Percent More Humid, Wonder Wheel, and Jack & Diane (she has also appeared in Black Mass, The Other Boleyn Girl, Wild Child, Atonement, Mal'` — lacking the promoted second-hop document in `NO_CE` top-5, the model enumerated films from the first-hop biography and was cut off mid-word (`"Mal"`) when combined reasoning plus visible tokens reached the 1,024-token ceiling (`no_ce_em = 0.0`, `no_ce_f1 = 0.5532`).
   - **Paired `CE` Branch Telemetry:** `finish_reason = "STOP"`, `prompt_tokens = 472`, `completion_tokens = 2`, `thinking_tokens = 96`, `total_tokens = 570`, `ce_answer = "Unsane"`, `ce_em = 1.0`, `ce_f1 = 1.0`.

> [!WARNING]
> **Historical Erratum — Erroneous Query IDs in Earlier Sprint 6.0 Report Prose:**  
> Section 6 of `docs/sprint6_0_confirmatory_1700_final_report.md` parenthetically cited two erroneous historical IDs (`5a8286a15542994ebcfad595` and `5abbc9385542992f0dc3eb5b`) when referring to the two `MAX_TOKENS` outputs. Direct verification against `manifest_1700.json` and `evaluation_records.jsonl` confirms that neither of those two erroneous historical IDs exists anywhere in the 1,700-query manifest or evaluation ledger. They are recorded solely in this historical-erratum box to document what was incorrect and must never be used as factual query identifiers in manuscript text, tables, or figures.

---

### D-2 — Resolution of Evidence Units vs. Distinct Supporting Documents

Direct inspection of [manifest_1700.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/manifest_1700.json), [transition_records_1700.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_records_1700.jsonl), and [required_evidence.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/dataset_preparation/evidence/required_evidence.jsonl) establishes the exact distinction between **sentence-level supporting evidence units** and **document-level gold supporting articles**:

1. **Distinct Gold Supporting Documents (`expected_gold_docs`):**
   - In `transition_records_1700.jsonl`, `expected_gold_docs == 2` for all `1,700` queries (`100.00%`). Every HotpotQA `dev_distractor` query requires evidence from exactly **2 distinct gold Wikipedia articles** (note: `expected_gold_docs` is stored per query in `transition_records_1700.jsonl` and derived from the distinct `document_id` values in `required_evidence.jsonl`, whereas `manifest_1700.json` stores `evidence_count` and `evidence_ids`).
2. **Sentence-Level Supporting Evidence Units (`evidence_count` in `manifest_1700.json` / `expected_gold_units` in `transition_records_1700.jsonl`):**
   - Across the `1,700` queries, the number of required supporting sentence units (`len(evidence_ids)`) is stratified as follows:
     - **2 evidence units (`2-hop` stratum):** `1,145` queries (`67.35%` — `882` bridge, `263` comparison)
     - **3 evidence units (`3-hop` stratum):** `408` queries (`24.00%` — `352` bridge, `56` comparison)
     - **4+ evidence units (`4plus-hop` stratum):** `147` queries (`8.65%` — `124` bridge, `23` comparison; comprising `118` with 4 units [`6.94%`], `15` with 5 units [`0.88%`], `3` with 6 units [`0.18%`], `3` with 7 units [`0.18%`], and `1` with 8 units [`0.06%`]).
3. **Manuscript Terminology Rule:**
   - All manuscript sections must refer to the `2 / 3 / 4+` stratification as **required supporting sentence units (reasoning hops)** distributed across **2 distinct gold supporting documents per query**, never equating supporting sentence units with distinct document counts.

---

### D-3 — Resolution of Dispatched Calls (`3,409`) vs. Reconciled Branch Outputs (`3,400`)

Direct code and ledger inspection of [`scripts/run_confirmatory_1700.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L157-L170), [`ResumptionManager.get_reconciled_records`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/experiment/resumption.py#L334-L372), [evaluation_records.jsonl](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl), and [run_manifest.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_manifest.json) accounts for every single line and counter value:

1. **The Six Failed Raw Ledger Lines in `evaluation_records.jsonl` (`1,706` lines total):**
   - **Raw Line 9 (`5a7268ce5542991f9a20c4f8`, Manifest Q#9):** During the initial run session on 2026-10-29, `NO_CE` timed out (`AttemptCeilingExceededError`), and `CE` was skipped (`NOT_ATTEMPTED_DUE_TO_NO_CE_FAILURE`). It was immediately recovered on **Raw Line 10** (`is_valid_pair = True`) during that same first session.
   - **Raw Lines 382–386 (Manifest Q#381–Q#385):** At the end of the first session, the run encountered the initial ₹100 INR monthly project spend cap:
     - **Raw Line 382 (`5a804e845542992bc0c4a6e9`, Q#381):** `NO_CE` succeeded (`status = "SUCCESS"`, `finish_reason = "STOP"`, `prompt = 537`, `completion = 3`, `thinking = 56`, `total = 596`), while `CE` failed with `QuotaExhaustedError` (`finish_reason = None`).
     - **Raw Lines 383–386 (Q#382–Q#385):** All 4 queries failed on `NO_CE` (`QuotaExhaustedError`, `finish_reason = None`) and skipped `CE` (`NOT_ATTEMPTED_DUE_TO_NO_CE_FAILURE`, `finish_reason = None`).
2. **Why `run_manifest.json` Recorded `total_dispatched_calls = 3,409` and `UNKNOWN = 9`:**
   - When the runner resumed at Q#381 after the monthly spend cap was raised to ₹500 INR, [`run_confirmatory_1700.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L157-L170) called `existing_reconciled = res_manager.get_reconciled_records()`.
   - Because Q#9 (Raw Line 9) had already been superseded by Raw Line 10, `existing_reconciled` contained **`385` records**: `380` valid pairs (Q#1–Q#380, comprising `760` valid branch dictionaries) plus the **`5` unresolved failed records** at Raw Lines 382–386 (Q#381–Q#385, comprising `10` non-null branch dictionaries: `1` successful `NO_CE` on Q#381 with `finish_reason="STOP"` and `9` failed/skipped branch dictionaries with `finish_reason=None`).
   - The initialization loop iterated over all `385` dictionaries, incrementing `baseline_calls_count` to `760 + 10 = 770` and mapping the `9` `finish_reason=None` branch dictionaries to `"UNKNOWN"` via `fr = g.get("finish_reason") or "UNKNOWN"`.
   - The resumed execution loop then reused `existing_no_ce` on Q#381 and dispatched **`1` replacement call** for Q#381's `CE` branch (`dispatched_calls += 1`, Raw Line 387), followed by **`2,638` calls** for both branches of Q#382–Q#1700 (`1,319 × 2`, Raw Lines 388–1706).
   - Exact arithmetic check:
     $$\underbrace{760}_{\text{Q\#1–Q\#380 valid branches}} + \underbrace{10}_{\text{Lines 382–386 pre-resumption branch dicts}} + \underbrace{1}_{\text{Q\#381 CE replacement call}} + \underbrace{2,638}_{\text{Q\#382–Q\#1700 paired calls}} = 3,409$$
3. **Why the 9 Failed/Skipped Branch Dictionaries Are Excluded from Reconciled Final Outputs:**
   - Once Q#381–Q#385 succeeded on Raw Lines 387–391 (`is_valid_pair = True`), [`ResumptionManager.get_reconciled_records`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/src/experiment/resumption.py#L365-L367) executed `valid_records[qid] = rec; failed_records.pop(qid, None)`, superseding Raw Lines 382–386.
   - Consequently, the reconciled dataset of `1,700` valid pairs contains exactly **`3,400` valid branch generations**: **`3,398 STOP` (`99.94%`), `2 MAX_TOKENS` (`0.06%`), and `0 UNKNOWN` (`0.00%`)**.

---

### D-4 — Resolution of Test Suite Counts and Cost Reporting

#### 1. Reconciliation of Test Suite Counts (`47` vs. `200`)
- **`47` Offline Confirmatory & Reliability Verification Tests:** The 6-file Sprint 5/6 offline verification suite comprises exactly `47` unit and forensic tests (`tests/test_truncation_audit_and_protocol.py` [6], `tests/test_resumption.py` [12], `tests/test_quota_error_handling.py` [7], `tests/test_attempt_ceiling.py` [5], `tests/test_timeout_hardening.py` [5], and `tests/test_confirmatory_1700_offline.py` [12]). Earlier checkpoint reports cited `44` tests (at the $N=380$ checkpoint) and `45` tests (after adding cumulative budget resumption testing) before the final 2 post-run reconciliation tests were added to `test_confirmatory_1700_offline.py`.
- **`200` Repository-Wide Collected Tests (Prior to Sprint 7/8):** Running `pytest --collect-only -q` across all 25 pre-existing test files in `tests/` collected `200` total test items across all historical sprints (Sprints 1–6). That figure represents total test collection across the repository, not a claim that all 200 historical tests were executed during the Sprint 6.0 offline verification run. With the addition of [test_sprint7_8_freeze_and_stats.py](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_sprint7_8_freeze_and_stats.py) in Sprint 8, the new Sprint 7/8 verification suite is executed and reported explicitly.

#### 2. Token Accounting and Cost Separation
- **Reconciled Token Totals (`3,400` Valid Branch Generations):**
  Independently summing token fields across all `1,700` reconciled valid pairs (`3,400` branch dictionaries) confirms exact additive identity:
  - **Prompt tokens:** `2,455,785` (mean `722.29` / branch)
  - **Visible completion tokens:** `12,411` (mean `3.65` / branch)
  - **Thinking (reasoning) tokens:** `782,227` (mean `230.07` / branch)
  - **Total tokens:** `3,250,423` ($2,455,785 + 12,411 + 782,227 = 3,250,423$, `0` discrepancies)
- **Strict Separation Between Local Script Estimate and Provider Billing:**
  1. **Local Script Theoretical Cost Estimate (`$0.4226 USD` / `₹35.50 INR`):** Computed deterministically by [`scripts/run_confirmatory_1700.py`](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/run_confirmatory_1700.py#L61-L63) using its hardcoded Gemini Flash pricing constants (`$0.075` per 1M prompt tokens and `$0.30` per 1M `[completion + thinking]` tokens at `84.0 INR/USD`):
     $$\text{Estimated USD} = \frac{2,455,785}{10^6}\times 0.075 + \frac{12,411 + 782,227}{10^6}\times 0.30 = 0.184184 + 0.238391 = \$0.422575 \approx \$0.4226\text{ USD}\ (₹35.50\text{ INR})$$
  2. **Actual Provider-Billed Expenditure (`UNVERIFIED` in Local Artifacts):** No authoritative Google AI Studio / Google Cloud billing invoice or ledger export is stored in the repository. During live execution, the run triggered an HTTP 429 monthly project spend-cap error at Q#381 when the Google AI Studio project cap was set to `₹100 INR`, and completed after the user increased the monthly spend cap to `₹500 INR`. Therefore, `$0.4226 USD / ₹35.50 INR` must be reported strictly as the local script's formula-based token cost estimate rather than verified provider-billed expenditure.

---

## 7. Outstanding Risks and Limitations

1. **Provider Billing Meter Unverified Locally:** As documented in D-4, while token counts (`3,250,423` total tokens) are 100% verified from provider API response metadata, actual monetary billing on the Google Cloud project is not stored in local repository artifacts.
2. **Single-Benchmark, Single-Generator Confirmatory Scope:** All confirmatory findings ($N = 1,700$) apply to HotpotQA `dev_distractor` under `BM25` ($K = 20$), `cross-encoder/ms-marco-MiniLM-L-6-v2` ($N = 5$), and `gemini-3.8-flash` (`temperature = 0.0`, `max_tokens = 1024`). External validity beyond this configuration must be framed as a scope limitation in the manuscript.
3. **Observational Nature of Post-Reranking Subgroups:** While the overall paired comparison ($N = 1,700$) and pre-reranking pool completeness strata (`Complete Pool` $n = 1,111$ vs. `Incomplete Pool` $n = 589$) condition purely on pre-reranking baseline attributes, the post-reranking transition categories (`PROMOTED`, `ALREADY_SATURATED`, `UNRECOVERED`, `DEMOTED`) and context-change categories (`EXACT_ORDER_TIE`, `REORDERED_ONLY`, `DIFFERENT_TOP_N_SET`) partition queries using post-reranking outcomes and must be interpreted as an empirical decomposition rather than independent randomized sub-experiments.

---

## 8. Final Sprint 7 Completion Status

- **Repository & Git State Inspected:** **PASS**
- **SHA-256 Artifact Inventory Created & Verified (`11/11` files):** **PASS** ([frozen_artifact_inventory.json](file:///C:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/frozen_artifact_inventory.json))
- **Manifest & Configuration Fingerprints Verified Against Canonical Code:** **PASS**
- **Discrepancies `D-1`, `D-2`, `D-3`, `D-4` Formally Closed with Raw Evidence:** **PASS**
- **Overall Sprint 7 Status:** **PASS**
