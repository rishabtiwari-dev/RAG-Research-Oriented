# Sprint 5.1 — Generation Backend Decoupling & Provisioning Readiness Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Author:** Senior Python Architect, ML Infrastructure Engineer, and Reproducibility Specialist  
**Sprint:** 5.1  
**Status:** COMPLETE (Execution Gate: Full Experiment UNAUTHORIZED)  
**Date:** 2026-10-14  

---

## 1. Executive Summary & Verification Verdict

Sprint 5.1 resolves architectural defect **DEF-02** identified in `docs/sprint5_repository_audit.md`. The generation layer in `src/generation/paired.py` previously hardcoded direct instantiation of `GeminiGenerator`, preventing provider substitution and blocking offline testing and local backend support.

Through controlled, backward-compatible refactoring, `PairedGenerator` has been fully decoupled from concrete model SDKs. It now resolves generation backends via dependency injection or the unified `GeneratorFactory` registry while honoring a uniform text-generation contract on `BaseGenerator`.

### Verification Scorecard

| Check / Requirement | Target | Result | Status |
|---|---|---|---|
| **DEF-02 Resolution** | Decouple `PairedGenerator` from `GeminiGenerator` | Implemented via DI and `GeneratorFactory` | **PASS** |
| **Contract Suite** | `tests/test_backend_decoupling.py` (14 tests) | 14 passed in 9.91s | **PASS** |
| **Full Regression Suite** | `pytest tests/ -v` (121 tests total) | 120 passed, 1 skipped (live optional smoke test) | **PASS** |
| **Dataset Substrate Integrity** | `src/dataset/validator.py` | PASS WITH WARNINGS (Substrate untouched) | **PASS** |
| **Fingerprint Stability** | Default Gemini generation config hash | Preserved historical hash (`a8024317...`) | **PASS** |
| **Provider Drift Detection** | `ResumptionManager` rejects mismatched providers | Verified by test contract | **PASS** |
| **Anti-Leakage Guarantees** | Prompts contain zero Class B/C annotations | Verified across decoupled backends | **PASS** |
| **Execution Gate Status** | 50-query preflight & full experiment | **UNAUTHORIZED** (Awaiting backend provisioning) | **GATED** |

---

## 2. Architecture Before vs. After Decoupling

### 2.1 Architectural Comparison

```
BEFORE SPRINT 5.1 (Tightly Coupled):
=============================================================================
PairedEvaluator
       │
       ▼
PairedGenerator ──[Hardcoded direct import & instantiation]──> GeminiGenerator
       │                                                              │
       ├─ No-CE Branch: calls gemini_generator._call_api()            ▼
       └─ CE Branch:    calls gemini_generator._call_api()       Google GenAI SDK
                                                            (Quota-blocked HTTP 429)

AFTER SPRINT 5.1 (Decoupled & Invertible):
=============================================================================
PairedEvaluator
       │
       ▼
PairedGenerator
       │
       ├─ Option 1: Injected Backend (`backend_generator: BaseGenerator`)
       ├─ Option 2: Custom Factory (`generator_factory: Callable`)
       └─ Option 3: Default Resolution (`GeneratorFactory.get_generator(provider, ...)`)
                               │
            ┌──────────────────┴──────────────────┐
            ▼                                     ▼
     GeminiGenerator                       Custom / Local Backend
   (implements BaseGenerator)            (implements BaseGenerator)
            │                                     │
   `generate_text(prompt)`               `generate_text(prompt)`
            ▼                                     ▼
    Google GenAI API                   vLLM / Ollama / PyTorch / Mock
```

### 2.2 Sequence Flow for Paired Generation

```mermaid
sequenceDiagram
    autonumber
    participant PE as PairedEvaluator
    participant PG as PairedGenerator
    participant GF as GeneratorFactory
    participant BG as BaseGenerator Backend

    PE->>PG: evaluate_paired_query(paired_selection, query_text, gold_answers)
    PG->>PG: validate_backend(generation_config)
    
    alt Injected Backend Exists
        PG->>PG: Use self.backend_generator
    else Resolved via Factory
        PG->>GF: get_generator(config.provider, model_name=..., temperature=...)
        GF-->>PG: Return backend instance (cached per run)
    end

    Note over PG,BG: Branch 1: No-CE Generation
    PG->>PG: build_generation_prompt(query, no_ce_selection)
    PG->>BG: generate_text(prompt)
    BG-->>PG: raw_answer_text (or raises QuotaExhaustedError / ProviderError)
    
    alt No-CE Quota Exhausted or Error
        PG-->>PE: Short-circuit CE branch, record invalid pair
    else No-CE Succeeded
        Note over PG,BG: Branch 2: CE Generation
        PG->>PG: build_generation_prompt(query, ce_selection)
        PG->>BG: generate_text(prompt)
        BG-->>PG: raw_answer_text
        PG-->>PE: Return PairedGenerationResult(no_ce, ce)
    end
```

---

## 3. Root Cause Analysis & Detailed Resolution of DEF-02

### 3.1 Root Cause Analysis

In Sprint 4.3 and 4.6, `PairedGenerator` was designed under rapid delivery constraints to evaluate Gemini responses. This resulted in:
1. `from src.generation.gemini import GeminiGenerator` inside `src/generation/paired.py`.
2. Direct instantiation in `PairedGenerator.__init__`:
   ```python
   self.gemini_generator = GeminiGenerator(model_name=self.default_model)
   ```
3. Direct method invocation `self.gemini_generator._call_api(prompt)` inside `generate_branch()`.
4. Absence of a `provider` field in `GenerationConfig` and `RunConfiguration`.

This created four failure modes:
- Inability to unit-test `PairedGenerator` offline without monkey-patching internal private methods.
- Inability to substitute local models (e.g., Llama-3, Qwen) when Gemini API quotas were exhausted.
- Risk of silent provider drift upon run resumption.
- Inconsistent generation abstraction across repository modules (`BaseGenerator` vs `_call_api`).

### 3.2 Implemented Changes

#### A. Core Contract Enhancement (`src/generation/base.py`)
Added `generate_text(self, prompt: str) -> str` to `BaseGenerator` with a default implementation that wraps the prompt into `self.generate(query=prompt, context_documents=[])`. Subclasses can provide optimized direct text completion endpoints.

#### B. Concrete Provider Alignment (`src/generation/gemini.py`)
Implemented `generate_text(self, prompt: str) -> str` on `GeminiGenerator`, cleanly delegating to `self._call_api(prompt)`. Maintained full backward compatibility for `_call_api` and existing error retry handling.

#### C. Factory Inspection Methods (`src/generation/factory.py`)
Added introspection methods:
- `GeneratorFactory.get_supported_providers() -> List[str]`
- `GeneratorFactory.is_registered(provider: str) -> bool`

#### D. Decoupled Paired Generator (`src/generation/paired.py`)
1. **`GenerationConfig` Enhancement**:
   - Added `provider: str = "gemini"`.
   - Validated non-empty provider string in `__post_init__`.
   - Maintained **deterministic configuration fingerprint stability**: When `provider == "gemini"`, the hash calculation strictly matches historical fingerprints (`hashlib.sha256(f"{model_name}|{temperature}|{max_tokens}".encode()).hexdigest()`), preventing cache invalidation. For alternative providers, the provider name is appended.
2. **`PairedGenerator` Dependency Inversion**:
   - Constructor now accepts:
     - `backend_generator: Optional[BaseGenerator] = None`
     - `generator_factory: Optional[Callable[..., BaseGenerator]] = None`
     - `fake_generator: Optional[Callable[[str, GenerationConfig], str]] = None`
   - Lazy resolution via `_resolve_backend(config)` caches instances by `(provider, model_name, temperature)`.
   - Added preflight validator: `validate_backend(config)`.
3. **Execution Dispatch**:
   - Dispatches via uniform protocol: `generate_text(prompt)` with backward-compatible fallbacks to explicit mock `_call_api` and `generate()`.
   - Handles `BACKEND_CONFIG_ERROR` gracefully if an unsupported provider is requested.

#### E. Resumption Manager Drift Detection (`src/experiment/resumption.py`)
1. Added `generation_provider: str = "gemini"` to `RunConfiguration`.
2. Preserved serialization compatibility with `to_dict()` and `from_dict()`.
3. Added strict provider validation during run resumption:
   ```python
   if existing_cfg.generation_provider != current_cfg.generation_provider:
       raise ConfigurationMismatchError(
           f"Generation provider mismatch: existing='{existing_cfg.generation_provider}', "
           f"current='{current_cfg.generation_provider}'."
       )
   ```

#### F. CLI Integration (`scripts/run_paired_pilot.py`)
Added CLI arguments:
- `--provider`: Backend provider (default: `"gemini"`).
- Pre-flight backend validation before starting execution loop:
  ```python
  generator.validate_backend(gen_config)
  ```

---

## 4. Verification & Test Evidence

### 4.1 Focused Contract Suite (`tests/test_backend_decoupling.py`)

A dedicated suite of 14 contract tests was implemented to verify all 10 task requirements without live API calls:

```
tests/test_backend_decoupling.py::test_gemini_backend_compatibility_via_factory PASSED [  7%]
tests/test_backend_decoupling.py::test_gemini_generate_text_delegates_to_call_api PASSED [ 14%]
tests/test_backend_decoupling.py::test_explicit_backend_selection_and_unknown_provider_rejection PASSED [ 21%]
tests/test_backend_decoupling.py::test_empty_or_whitespace_provider_rejected_at_config_init PASSED [ 28%]
tests/test_backend_decoupling.py::test_dependency_injection_uses_injected_backend PASSED [ 35%]
tests/test_backend_decoupling.py::test_factory_registration_and_resolution PASSED [ 42%]
tests/test_backend_decoupling.py::test_no_gemini_client_created_when_other_backend_selected PASSED [ 50%]
tests/test_backend_decoupling.py::test_no_gemini_client_created_when_fake_generator_is_provided PASSED [ 57%]
tests/test_backend_decoupling.py::test_identical_generation_config_across_branches_with_decoupled_backend PASSED [ 64%]
tests/test_backend_decoupling.py::test_quota_exhaustion_short_circuits_ce_branch PASSED [ 71%]
tests/test_backend_decoupling.py::test_run_configuration_provider_drift_detection PASSED [ 78%]
tests/test_backend_decoupling.py::test_model_input_anti_leakage_with_decoupled_backend PASSED [ 85%]
tests/test_backend_decoupling.py::test_backend_failure_invalidates_paired_result PASSED [ 92%]
tests/test_backend_decoupling.py::test_backward_compatibility_with_default_gemini PASSED [100%]
============================= 14 passed in 9.91s ==============================
```

### 4.2 Full Repository Regression Suite

```
=========================== short test summary info ===========================
120 passed, 1 skipped, 1 warning in 38.87s
```

All 120 existing unit, integration, and statistical tests pass without regression:
- `test_controller.py`: 13 passed
- `test_selection.py`: 16 passed
- `test_reranker.py`: 16 passed, 1 skipped (live optional smoke test)
- `test_generation_eval.py`: 12 passed
- `test_quota_error_handling.py`: 11 passed
- `test_resumption.py`: 9 passed
- `test_statistics.py`: 10 passed
- `test_backend_decoupling.py`: 14 passed
- Supporting retrieval/vector tests: 19 passed

### 4.3 Dataset Substrate Validation

```
python -m src.dataset.validator
Validation complete. Verdict: PASS WITH WARNINGS. Report saved to validation_reports\preparation_report.json
```
The frozen HotpotQA development-distractor dataset files (`data/dataset_preparation/`) remain byte-for-byte intact.

---

## 5. Provisioning Readiness Matrix

To prevent conflation of code readiness with execution readiness, the project maintains three distinct readiness statuses:

| Dimension | Status | Verified Evidence | Blockers / Actions Required |
|---|---|---|---|
| **1. Implementation Readiness** | **READY** | Code, interfaces, factory registry, resumption schema, and 120 regression tests pass. | None. Architecture is fully decoupled. |
| **2. Backend Provisioning Readiness** | **PENDING** | Free-tier Gemini quota exhausted (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, HTTP 429). | Requires selecting and provisioning either Google Cloud Standard Tier or a local open-source LLM backend. |
| **3. Live Preflight Readiness** | **GATED** | Synthetic and offline validation complete. | Mandatory 50-query live preflight on real model inference has not yet been executed. |

### Provisioning Options Comparison

| Attribute | Option A: Google Cloud Standard Tier (Gemini) | Option B: Local Self-Hosted Model (e.g. Ollama / vLLM) |
|---|---|---|
| **Model** | `gemini-2.5-flash` | `meta-llama/Llama-3.1-8B-Instruct` or `Qwen/Qwen2.5-7B-Instruct` |
| **API Cost** | ~$0.075 / 1M input tokens (~$5–$10 total for 7,404 queries) | $0.00 (Compute hardware only) |
| **Rate Limit** | 1,000–2,000 RPM (No free-tier daily cap) | Unlimited external QPS; bounded by local GPU VRAM |
| **Setup Complexity** | Low: attach billing account in Google Cloud Console | Medium: register backend in `GeneratorFactory`, pull model weights |
| **Historical Continuity** | High: exact match with Sprint 4.4 feasibility pilot | Medium: baseline generation metrics may shift slightly |
| **Reproducibility** | Depends on Google Cloud API availability | 100% deterministic local reproducibility |

---

## 6. Execution Gate & Next Sprint Recommendation

### Strict Gate Invariant
> **The full 7,404-question research experiment remains UNAUTHORIZED.**  
> Under no circumstances may full-scale generation proceed until:
> 1. A generation backend is provisioned (Option A or Option B).
> 2. The 50-query live preflight completes with valid generation outputs.
> 3. Resumption, error classification, and statistical pipeline verification pass on real outputs.

### Recommendation for Sprint 5.2
1. **Resolve Provisioning Choice**: User/team decides between Google Cloud Standard Tier Gemini billing or registering a local model provider (`OllamaGenerator` or `VLLMGenerator`).
2. **Execute 50-Query Live Preflight**: Run `scripts/run_paired_pilot.py --sample-size 50 --provider <selected_provider>`.
3. **Verify Preflight Artifacts**: Audit the 50 paired generation records, confirm zero synthetic answers, verify latency/token metrics, and check bootstrap confidence interval generation.
4. **Formally Convene Experiment Authorization Gate**: Review preflight audit report before launching the complete dataset run.
