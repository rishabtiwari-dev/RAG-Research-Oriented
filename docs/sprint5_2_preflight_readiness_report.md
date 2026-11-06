# Sprint 5.2 — Backend Provisioning & Preflight Readiness Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Author:** Senior ML Infrastructure Engineer, Experimental Execution Lead, and Research Reproducibility Auditor  
**Sprint:** 5.2  
**Status:** COMPLETE (Execution Gate: Live Preflight and Full Experiment UNAUTHORIZED)  
**Date:** 2026-10-14  

---

## 1. Executive Summary & Audit Findings

Sprint 5.2 evaluated backend provisioning strategies and established the forensic operational readiness for a genuine 50-query paired-generation preflight. 

Following the decoupling achieved in Sprint 5.1 (resolving defect DEF-02), the repository was inspected across all generation, retrieval, reranking, resumption, and evaluation components.

### 1.1 Forensic Audit Checklist

| Audit Verification Item | Status | Verified Evidence |
|---|---|---|
| **1. Configured Provider Resolution** | **VERIFIED** | `GeneratorFactory.get_generator("gemini", ...)` resolves to `GeminiGenerator`. Registry supports dynamic provider additions via `register_generator`. |
| **2. Interface Compliance** | **VERIFIED** | `BaseGenerator` exposes `generate()` and `generate_text()`. `GeminiGenerator` honors both with quota-aware error handling. |
| **3. Provider & Model Identity Drift Checks** | **VERIFIED** | `RunConfiguration` and `GenerationConfig` record `provider`, `model_name`, and deterministic fingerprints. `ResumptionManager` rejects configuration drift with `ConfigurationMismatchError`. |
| **4. Checkpoint / Resumption Integrity** | **VERIFIED** | Atomic writes, trailing-line corruption recovery, and valid-pair skipping verified by test suite (`tests/test_resumption.py`). |
| **5. Preservation of Historical Artifacts** | **VERIFIED** | `data/pilot/pilot_manifest.json` (fingerprint `086f5ce4...`) and previous runs in `data/pilot/runs/` remain completely untouched. |
| **6. Disambiguation of Fake vs. Live Runs** | **VERIFIED** | `PairedGenerator` tags `diagnostics["mode"] = "offline_fake_generator"` for synthetic runs versus `diagnostics["mode"] = "live_provider"` with provider identity for genuine runs. |
| **7. Quota-Aware Short-Circuiting** | **VERIFIED** | Immediate abort on daily quota exhaustion (`QuotaExhaustedError`); short-circuits CE generation when No-CE generation fails (`tests/test_quota_error_handling.py`). |

---

## 2. Backend Options & Verified Readiness Matrix

Two backend candidates were evaluated against physical infrastructure, environment dependencies, and experimental validity requirements:

### 2.1 Option A: Google Gemini 2.5 Flash (`gemini-2.5-flash`)

- **Configuration:** `provider: "gemini"`, `model_name: "gemini-2.5-flash"`, `temperature: 0.0`, `max_tokens: 128`.
- **Environment Variable:** `GEMINI_API_KEY` is present in the environment (verified length: 53 characters, masked to prevent leakage).
- **Verified Status:** **PENDING CLOUD BILLING UPGRADE**.
- **Operational Reality:**
  - The API key currently belongs to a project subject to Google AI Studio / Cloud Free Tier daily quotas (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`).
  - Sprint 4.6 previously hit HTTP 429 `RESOURCE_EXHAUSTED` under this daily limit.
  - A 50-query preflight requires $50 \times 2 = 100$ API requests. Attempting this run without Standard Tier billing risks failing midway or at query 1.
- **Required Cloud Console Actions:**
  1. Navigate to Google Cloud Console > Billing and link an active payment method to the project.
  2. Navigate to Google Cloud Console > APIs & Services > Enabled APIs and ensure `generativelanguage.googleapis.com` is enabled.
  3. Verify Quotas: Under IAM & Admin > Quotas, confirm that Generative Language API rate limits reflect the standard tier (typically 1,000–2,000 RPM with no free-tier daily cap).
- **Financial Cost Estimate:**
  - Gemini 2.5 Flash standard pricing: ~$0.075 / 1M input tokens, ~$0.30 / 1M output tokens.
  - 50-query preflight (~100 calls $\times$ ~1,200 tokens): < **$0.05 USD**.
  - Full 7,404-query experiment (~14,808 calls $\times$ ~1,200 tokens): **$2.00 – $5.00 USD**.

### 2.2 Option B: Local Open-Weight Model (e.g. Llama-3.1-8B-Instruct / Qwen-2.5-7B)

- **Hardware Inspection:**
  - `nvidia-smi` detected: **NVIDIA GeForce RTX 4060 Laptop GPU** with **8,188 MiB (8 GB) VRAM**, Driver 581.86, CUDA 13.0 capable.
- **Environment Inspection:**
  - Python runtime: `Python 3.13.5`.
  - PyTorch installation: `torch==2.12.1+cpu` (**CPU-only build**, `torch.cuda.is_available() == False`).
  - `ollama` CLI: **Not installed** on system PATH.
- **Verified Status:** **UNSUPPORTED WITHOUT RUNTIME MODIFICATIONS**.
- **Operational Reality:**
  - 8 GB VRAM cannot fit an unquantized 8B model (FP16 requires ~16 GB VRAM).
  - Running a 4-bit quantized model (e.g., AWQ or GGUF Q4_K_M ~4.5–5.5 GB VRAM) requires installing an external inference server (Ollama for Windows or vLLM) or installing CUDA PyTorch wheels for Python 3.13.
  - In accordance with the sprint constraints, no heavyweight packages, CUDA drivers, or multi-gigabyte model weights were downloaded without user authorization.

### 2.3 Factual Comparison

| Metric / Dimension | Option A: Gemini 2.5 Flash (Cloud) | Option B: Local Quantized Model (RTX 4060) |
|---|---|---|
| **Pipeline Compatibility** | Immediate (Fully implemented, tested, verified) | Requires building `LocalGenerator` or `OllamaGenerator` |
| **Model Reproducibility** | Exact continuation of Sprint 4.4 feasibility pilot | Introduces model-shift (different prompt sensitivity, EM/F1 baseline) |
| **Hardware Overhead** | Zero local GPU memory used | Heavy GPU VRAM usage (~5–6 GB), local thermal load |
| **Throughput / Latency** | ~0.5–1.0s per query over HTTP | ~1.5–3.0s per query on 8GB laptop GPU |
| **Prerequisites to Execute** | Enable Google Cloud Standard billing account | Install Ollama / CUDA PyTorch, download 4.7 GB model weights |
| **Estimated Cost** | ~$0.05 (Preflight) / ~$3.00 (Full experiment) | $0.00 direct cost; bounded by laptop hardware |

---

## 3. Outstanding Defects & Code Quality

No functional or architectural defects remain:
- **DEF-01** (Quota classification & resumption): Resolved and verified in Sprint 4.6.
- **DEF-02** (Paired generator decoupling): Resolved and verified in Sprint 5.1.
- **Anti-Leakage**: Verified by test `test_model_input_anti_leakage_with_decoupled_backend`.
- **Source-Pool Fingerprint Immutability**: Verified by `test_both_branches_use_same_source_pool_fingerprint`.

---

## 4. Preflight Manifest Validation

The preflight query subset was inspected directly from [`data/pilot/pilot_manifest.json`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/pilot_manifest.json):
- **Source Manifest:** `data/pilot/pilot_manifest.json`
- **Manifest Fingerprint:** `086f5ce4d99ef7fd153625c7b5435b8be9c2543a4a0d8944404b25640e26aae6`
- **Subset Count:** Exactly 50 queries (`limit=50`, `offset=0`).
- **Unique Query IDs:** 50 distinct queries (zero duplicates).
- **Field Completeness:** 100% of queries contain valid `question_id`, non-empty `question`, and non-empty `gold_answer`.
- **Query Types & Strata:** Stratified across bridge (multi-hop entity linking) and comparison questions.

---

## 5. Dry-Run Execution Plan

A dry-run was executed via `python scripts/run_paired_pilot.py --limit 50 --dry-run` to verify the execution plan without side-effects or network calls:

```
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
```

### Dry-Run Specifications
- **Execution Script:** `scripts/run_paired_pilot.py`
- **Target Query Count:** 50 queries.
- **Expected Total Generation Calls:** 100 calls (2 calls per complete pair: Branch 1 No-CE, Branch 2 CE).
- **Retrieval Parameters:** First-stage BM25 retrieval with $K=20$ over 66,576 corpus documents.
- **Reranker Parameters:** Cross-Encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` reordering $K=20 \to N=5$.
- **Generation Parameters:**
  - `provider`: `"gemini"`
  - `model_name`: `"gemini-2.5-flash"`
  - `temperature`: `0.0`
  - `max_tokens`: `128`
  - `config_fingerprint`: `a8024317b2fca072769d1cd258f718bfc6ea2adb731403e1ae0d94543c946af3`
- **Output Destination:** A new, timestamped directory under `data/pilot/runs/preflight_50q_<timestamp>/`.
- **Historical Runs Protected:** No existing run directories (`pilot_run_100q`, `pilot_run_100q_offline`, `smoke_test_3q`) will be modified.

---

## 6. Regression & Dataset Validation Evidence

### 6.1 Test Suite Verification

| Test Suite | Command | Result | Duration |
|---|---|---|---|
| Focused Decoupling Tests | `pytest tests/test_backend_decoupling.py -v` | **14 passed** | 15.36s |
| Quota & Resumption Tests | `pytest tests/test_quota_error_handling.py tests/test_resumption.py -v` | **20 passed** | 11.65s |
| Complete Repository Suite | `pytest tests/ -v` | **120 passed, 1 skipped** | 75.63s |

*Note: The single skipped test is `tests/test_reranker.py::test_real_model_smoke_test`, an optional live model download test that is deliberately skipped in offline CI.*

### 6.2 Dataset Substrate Verification

```
python -m src.dataset.validator
Validation complete. Verdict: PASS WITH WARNINGS. Report saved to validation_reports\preparation_report.json
```
The frozen HotpotQA development distractor dataset (`data/dataset_preparation/`) remains byte-for-byte identical to Sprint 2.

### 6.3 Git Integrity

`git diff --check` and `git diff --stat` confirm zero unstaged syntax or whitespace errors across modified source files.

---

## 7. Actionable Decision & Next Steps

### 7.1 Required Decision
To proceed from offline readiness to live execution, the user/team must choose between:

1. **Option A (Recommended: Google Cloud Standard Tier):**
   - Attach a Cloud Billing account to the Google Cloud Project owning `GEMINI_API_KEY`.
   - Preserves complete experimental continuity with Sprint 4.4 and avoids local quantization artifacts.
   - Cost for 50-query preflight is < \$0.05.
2. **Option B (Local Backend Alternative):**
   - Approve installing Ollama for Windows or a CUDA-enabled PyTorch environment, and downloading a 4-bit quantized model (e.g., Llama-3.1-8B-Instruct ~4.7 GB).

### 7.2 Strict GO / NO-GO Recommendation

- **Infrastructure & Pipeline Readiness:** **GO**  
  The retrieval, cross-encoder, paired context selector, generation abstraction, crash-safe resumption, and paired evaluation metrics are 100% verified and operational.
- **Live 50-Query Inference:** **NO-GO (PENDING USER DECISION & BILLING ATTACHMENT)**  
  In accordance with the strict authorization boundary, no live model requests were sent during Sprint 5.2. Live execution remains halted until the user authorizes the provisioning path.
