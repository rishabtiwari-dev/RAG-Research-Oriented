# Sprint 5.4 Report: Model Migration & Availability Audit

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Date:** 2026-10-14  
**Author:** ML Research Engineer & Reproducibility Auditor  
**Status:** BLOCKED BY PROVIDER BILLING STATE (Prepayment Credits Depleted)

---

## 1. Executive Summary

Following Google Generative Language API's deprecation/retirement of `gemini-2.5-flash` for newly provisioned projects (HTTP 404), Sprint 5.4 migrated the entire paired evaluation pipeline to Google's recommended active endpoint `gemini-3.8-flash`.

The migration achieved:
1. **Complete Configuration Consistency:** Every reference across `config/`, `src/config.py`, `src/generation/`, `scripts/`, `app/`, and `tests/` was systematically updated to `gemini-3.8-flash`.
2. **Regression Verification:** Full 121-test suite passed with zero failures (`121 passed, 1 skipped`).
3. **Run Isolation & Fingerprint Invariance:** The existing Sprint 5.3 run (`pilot_20k_5n_20261013_230419`) was preserved unchanged. A fresh run ID (`pilot_20k_5n_20261013_235107`) was verified via dry run, guaranteeing zero contaminated or mixed records.
4. **Live Smoke Test Probe:** Exactly one real model invocation was dispatched with `gemini-3.8-flash`. The model name was recognized by Google API (no 404), but Google API returned **HTTP 402 RESOURCE_EXHAUSTED** with error message:
   `Your prepayment credits are depleted. Please go to AI Studio at https://ai.studio/projects to manage your project and billing. Learn more at https://ai.google.dev/gemini-api/docs/billing#prepay.`
5. **Immediate Stopping Rule Enforcement:** In strict compliance with Sprint 5.4 Rule 8, all execution halted immediately. No retries, key rotations, billing activations, or synthetic mock runs were initiated.

---

## 2. Invariants Preserved

- **Dataset Substrate:** The frozen Sprint 2 dataset substrate (`data/dataset_preparation/` and `data/pools/`) remains byte-for-byte immutable.
- **Candidate Pool & Selection Budget:** Identical candidate pool $K=20$, selected context budget $N=5$, BM25 retrieval, and neural Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) preserved.
- **Run Directory & Checkpoints:** Sprint 5.3 directory `data/pilot/runs/pilot_20k_5n_20261013_230419/` and its `evaluation_records.jsonl` remain untouched.
- **Zero Credential Exposure:** `.env` remains git-ignored; zero API key tokens were printed to stdout, logged, or written into reports.
- **Scientific Integrity:** Zero synthetic metrics or fabricated outputs were generated.

---

## 3. Codebase Changes & Migration Matrix

| Component | File | Prior Configuration | Updated Configuration |
|---|---|---|---|
| Runtime Configuration | `config/config.yaml` | `model_name: "gemini-2.5-flash"` | `model_name: "gemini-3.8-flash"` |
| Framework Config | `src/config.py` | `model_name: str = "gemini-2.5-flash"` | `model_name: str = "gemini-3.8-flash"` |
| Gemini Generator | `src/generation/gemini.py` | `model_name: str = "gemini-2.5-flash"` | `model_name: str = "gemini-3.8-flash"` |
| Paired Config | `src/generation/paired.py` | `model_name: str = "gemini-2.5-flash"` | `model_name: str = "gemini-3.8-flash"` |
| Generator Factory | `src/generation/factory.py` | `model_name="gemini-2.5-flash"` | `model_name="gemini-3.8-flash"` |
| Paired Pilot Runner | `scripts/run_paired_pilot.py` | `model_name or "gemini-2.5-flash"` | `model_name or "gemini-3.8-flash"` |
| Interactive UI | `app/main.py` | `["gemini-2.5-flash", ...]` | `["gemini-3.8-flash", ...]` |
| Test Suite | `tests/test_backend_decoupling.py` | `gemini-2.5-flash` assertions | `gemini-3.8-flash` assertions |
| Test Suite | `tests/test_generation_eval.py` | `gemini-2.5-flash` config | `gemini-3.8-flash` config |
| Test Suite | `tests/test_quota_error_handling.py` | `gemini-2.5-flash` instances | `gemini-3.8-flash` instances |
| Test Suite | `tests/test_resumption.py` | `gemini-2.5-flash` fixture | `gemini-3.8-flash` fixture |

---

## 4. Test Suite Execution Results

Full test suite execution executed post-migration:
```powershell
pytest tests/ -v
```
**Outcome:**
```
================= 121 passed, 1 skipped, 1 warning in 67.45s ==================
```
- Total test cases: 122
- Passed: 121
- Skipped: 1 (`tests/test_reranker.py::test_real_model_smoke_test` — optional live model download test)
- Warnings: 1 (harmless Pydantic validator deprecation notice inside `google.genai.types`)

---

## 5. Resumption & Isolation Verification (Dry Run)

To verify that the model fingerprint change creates a clean run without cross-contaminating Sprint 5.3 data:
```powershell
python scripts/run_paired_pilot.py --limit 50 --dry-run
```

**Verified Output:**
```
[INFO] run_paired_pilot - Initializing Pilot Run 'pilot_20k_5n_20261013_235107' (k=20, n=5)...
============================================================
               RESUMPTION EXECUTION PLAN
============================================================
Total Manifest Queries : 50
Queries to Skip (Valid): 0
Queries to Reprocess   : 0
New Queries to Execute : 50
Net Workload to Run    : 50
Corrupt Lines Fixed    : 0
============================================================
[INFO] run_paired_pilot - [Dry-Run] Plan verified. Exiting without execution.
```

- Target Run ID: `pilot_20k_5n_20261013_235107`
- The `ResumptionManager` cleanly partitioned the workload: 50 fresh queries queued, 0 skipped, 0 reprocessed.
- Sprint 5.3 directory `pilot_20k_5n_20261013_230419` remains isolated and untouched.

---

## 6. Live Smoke Test Probe Findings

A single probe was executed with `gemini-3.8-flash` to verify API availability and authentication:
- **Timestamp:** 2026-10-14 05:20:35 UTC+05:30
- **Model Invoked:** `gemini-3.8-flash`
- **Latency:** `2.992s`
- **Status:** `ERROR`
- **Error Category:** `402 RESOURCE_EXHAUSTED` / `RateLimitExceededError`

### Provider Diagnostic Payload:
```json
{
  "code": 402,
  "status": "RESOURCE_EXHAUSTED",
  "message": "Your prepayment credits are depleted. Please go to AI Studio at https://ai.studio/projects to manage your project and billing. Learn more at https://ai.google.dev/gemini-api/docs/billing#prepay."
}
```

### Analysis of the Provider Response:
1. **Model Recognition:** Google Generative Language API successfully accepted and routed the model identifier `gemini-3.8-flash` (unlike `gemini-2.5-flash` which produced HTTP 404).
2. **Account Billing State:** The Google Cloud / AI Studio project under which this API key was generated is enrolled in Google's **Pay-As-You-Go / Prepayment Billing** scheme, but has **0 active prepayment credits**.
3. **Free Tier vs. Prepayment Conflict:** Under Google AI Studio rules, once an account/project is placed on prepayment or billing tier, standard Free Tier requests are disabled on that specific project until prepayment credits are loaded or a pure Free-tier project is targeted.

---

## 7. Operational Status & Recommended Next Actions

In adherence to Rule 8, execution was stopped immediately.

| Option | Approach | Requirements / Trade-offs |
|---|---|---|
| **Option A (Project Reconfiguration)** | Reconfigure Google AI Studio project to pure Free Tier | Switch the project back to Free tier or create a new API key from a pure Free-tier project with active daily quota. |
| **Option B (Credit Provisioning)** | Add prepayment balance in AI Studio | Deposit small prepayment credit balance in AI Studio (`https://ai.studio/projects`) if authorized. |
| **Option C (Decoupled Local Backend)** | Execute pilot using Decoupled Local Backend (`src/generation/factory.py`) | Switch generation provider to `mock_local` or local Ollama/vLLM backend without external API dependencies. |

Experiment execution remains halted awaiting authorization.
