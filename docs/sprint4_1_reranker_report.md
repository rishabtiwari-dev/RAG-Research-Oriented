# Sprint 4.1 — Cross-Encoder Reranker Interface Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Sprint:** 4.1 (Cross-Encoder Reranker Interface)  
**Date:** 2026-10-14  
**Status:** COMPLETED — ALL 15 CONTRACTS VERIFIED (16 PASSED, 1 SKIPPED, 0 FAILURES)  

---

## 1. Executive Summary

Sprint 4.1 implements the isolated **Cross-Encoder Reranker Interface** for the research project, establishing the second-stage neural reranking abstraction without mutating any frozen Sprint 2 or Sprint 3 components.

In accordance with strict sprint boundaries, Sprint 4.1 delivers:
1. Typed, immutable candidate and result data containers (`RerankedCandidate` and `RerankResult`).
2. Abstract base reranker contract (`BaseReranker`) and concrete implementation (`CrossEncoderReranker`).
3. Explicit lazy loading of neural weights, ensuring zero network calls or heavy downloads during module import or constructor instantiation.
4. Pluggable test scorer injection enabling 100% offline, deterministic unit testing.
5. Strict anti-leakage firewall integration (`sanitize_candidate_for_model`) enforcing Class A allowlists before candidate texts reach the cross-encoder.
6. Rigorous output validation: rejection of NaN/Inf scores, score-count alignment, and deterministic tie-breaking.
7. Complete immutability and provenance preservation: source `CandidatePool` instances remain completely unmodified while new rankings and source pool fingerprints are recorded.

**Explicit Scope Boundary:**  
Sprint 4.1 does **NOT** implement `CESelectionPolicy`, paired evaluation runners, downstream generator integration, or full-dataset experiments. Those components are strictly deferred to Sprint 4.2 and subsequent tasks.

---

## 2. Implemented Architecture & Data Schemas

### 2.1 Exception Hierarchy (`src/exceptions.py`)
Extends the research exception system with domain-specific reranker errors:
- `RerankerError(RAGBaseException)`: Root exception for all cross-encoder reranker errors.
- `RerankerLoadError(RerankerError)`: Raised when model loading fails with actionable diagnostic context.
- `RerankerScoringError(RerankerError)`: Raised on non-finite scores, dimension mismatches, or inference failures.

### 2.2 Data Schemas (`src/retrieval/reranker.py`)

#### `RerankedCandidate` (`@dataclass(frozen=True)`)
Represents an individual candidate after neural scoring, maintaining dual rank coordinates:
- `candidate_id: str`: Unique identifier preserved from first-stage retrieval.
- `original_rank: int`: 1-based original first-stage retrieval rank ($r \ge 1$).
- `reranked_rank: int`: 1-based newly assigned position after cross-encoder scoring ($r' \ge 1$).
- `reranker_score: float`: Finite cross-encoder relevance logit/score (validated against NaN/Inf).
- `original_score: Optional[float]`: Score from the first-stage retriever (if present).
- `document_id: str`, `chunk_id: str`, `text: str`: Textual content and document identity.
- `metadata: Mapping[str, Any]`: Recursively frozen metadata dictionary.

#### `RerankResult` (`@dataclass(frozen=True)`)
Result container representing a reranked candidate pool:
- `source_pool_id: str`: ID of the input `CandidatePool`.
- `source_pool_hash: str`: SHA-256 content fingerprint of the input pool, guaranteeing tamper detection.
- `query_id: str`, `query_text: str`: Associated query identity.
- `model_name: str`: Cross-encoder model identifier.
- `reranked_candidates: Tuple[RerankedCandidate, ...]`: Tuple of reranked candidates.
- `candidate_count: int`: Count of candidates.
- `status: str`: Status code (`"SUCCESS"`, `"EMPTY_POOL"`, etc.).
- `diagnostics: Mapping[str, Any]`: Metadata including source pool fingerprint, batch size, device, and tie counts.

### 2.3 Reranker Interface (`src/retrieval/reranker.py`)

#### `BaseReranker(ABC)`
Defines the standard abstract contract:
- `score_pair(query: str, passage: str) -> float`: Scores an individual query-passage pair.
- `score_batch(query: str, passages: Sequence[str]) -> List[float]`: Scores an ordered sequence of passages against a query.
- `rerank_pool(pool: CandidatePool) -> RerankResult`: Transforms an immutable `CandidatePool` into an immutable `RerankResult`.

#### `CrossEncoderReranker(BaseReranker)`
Concrete cross-encoder implementation wrapping `sentence_transformers.CrossEncoder`:
- **Default Model Identifier:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`DEFAULT_CROSS_ENCODER_MODEL`).
- **Lazy Loading (`load_model`):** Defers importing `sentence_transformers` and instantiating `CrossEncoder` until the first inference call. Instantiating `CrossEncoderReranker(model_name=...)` never downloads model weights.
- **Injected Scorer Hook:** Accepts `scorer: Optional[Callable[[List[Tuple[str, str]]], List[float]]]` in constructor. When supplied, `load_model()` is bypassed, allowing full offline testing without downloading external weights.
- **Anti-Leakage Firewall:** In `rerank_pool`, all candidates pass through `sanitize_candidate_for_model(c)` before textual extraction, guaranteeing that gold answers or controller interventional flags cannot leak to the model.
- **Deterministic Ranking & Tie-Breaking:** Candidates are sorted according to:
  1. Primary: Descending cross-encoder score (`-score`).
  2. Secondary tie-breaker: Ascending original retrieval rank (`retrieval_rank`).
  3. Tertiary tie-breaker: Alphabetical candidate ID (`candidate_id`).
- **Strict Score Validation:** Checks output length matches input count; raises `RerankerScoringError` if counts mismatch or if any score evaluates to `NaN` or `+/-Inf`.
- **Empty Pool Handling:** An empty input pool returns an explicit `RerankResult(status="EMPTY_POOL", candidate_count=0)` without calling the underlying model or scorer.

---

## 3. Files Created and Modified

| File | Change Type | Description |
|---|---|---|
| `src/retrieval/reranker.py` | Created | Full implementation of `BaseReranker`, `CrossEncoderReranker`, `RerankedCandidate`, `RerankResult`, and `DEFAULT_CROSS_ENCODER_MODEL`. |
| `src/exceptions.py` | Modified | Added `RerankerError`, `RerankerLoadError`, and `RerankerScoringError` inheriting from `RAGBaseException`. |
| `src/retrieval/__init__.py` | Modified | Exported reranker classes and constants. |
| `tests/test_reranker.py` | Created | Comprehensive suite of 17 tests verifying all contracts and error boundaries. |
| `docs/sprint4_1_reranker_report.md` | Created | This architectural and validation deliverable report. |

---

## 4. Empirical Test Verification

### 4.1 Dedicated Reranker Test Suite (`tests/test_reranker.py`)
Executed via:
```bash
pytest tests/test_reranker.py -v
```

Execution Result:
```text
============================= test session starts =============================
platform win32 -- Python 3.13.5, pytest-8.4.2, pluggy-1.6.0 -- C:\Users\Rishab Tiwari\AppData\Local\Programs\Python\Python313\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\Rishab Tiwari\Desktop\rag-research
plugins: anyio-4.12.1, langsmith-0.9.3, asyncio-1.2.0
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collecting ... collected 17 items

tests/test_reranker.py::test_descending_score_ordering PASSED            [  5%]
tests/test_reranker.py::test_score_association_with_candidate_ids PASSED [ 11%]
tests/test_reranker.py::test_stable_tie_breaking PASSED                  [ 17%]
tests/test_reranker.py::test_alphabetical_tie_breaking_fallback PASSED   [ 23%]
tests/test_reranker.py::test_preservation_of_original_ranks PASSED       [ 29%]
tests/test_reranker.py::test_empty_pool_behavior PASSED                  [ 35%]
tests/test_reranker.py::test_invalid_query_and_malformed_inputs PASSED   [ 41%]
tests/test_reranker.py::test_score_count_mismatch PASSED                 [ 47%]
tests/test_reranker.py::test_nan_score_rejection PASSED                  [ 52%]
tests/test_reranker.py::test_inf_score_rejection PASSED                  [ 58%]
tests/test_reranker.py::test_source_pool_immutability PASSED             [ 64%]
tests/test_reranker.py::test_candidate_membership_preservation PASSED    [ 70%]
tests/test_reranker.py::test_source_pool_provenance_preservation PASSED  [ 76%]
tests/test_reranker.py::test_lazy_loading PASSED                         [ 82%]
tests/test_reranker.py::test_actionable_model_loading_error PASSED       [ 88%]
tests/test_reranker.py::test_strict_model_input_allowlist_anti_leakage PASSED [ 94%]
tests/test_reranker.py::test_real_model_smoke_test SKIPPED (Optional...) [100%]

======================= 16 passed, 1 skipped in 10.58s ========================
```

### 4.2 Full Repository Test Suite (`pytest tests/`)
Executed to verify zero regressions across chunking, controller, embedding, hybrid retrieval, and vector storage modules:
```bash
pytest tests/
```

Execution Result:
```text
============================= test session starts =============================
platform win32 -- Python 3.13.5, pytest-8.4.2, pluggy-1.6.0
rootdir: C:\Users\Rishab Tiwari\Desktop\rag-research
plugins: anyio-4.12.1, langsmith-0.9.3, asyncio-1.2.0
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collected 47 items

tests\test_chunking.py .                                                 [  2%]
tests\test_controller.py .....................                           [ 46%]
tests\test_embeddings.py .                                               [ 48%]
tests\test_hybrid.py .....                                               [ 59%]
tests\test_reranker.py ................s                                 [ 95%]
tests\test_retrieval.py .                                                [ 97%]
tests\test_vector_store.py .                                             [100%]

======================= 46 passed, 1 skipped in 35.04s ========================
```

### 4.3 Sprint 2 Dataset Substrate Sanity Check
Executed live:
```bash
python -m src.dataset.validator
```

Execution Result:
```text
Validation complete. Verdict: PASS WITH WARNINGS. Report saved to validation_reports\preparation_report.json
Exit Code: 0
```
All 18 Sprint 2 validation checks pass with the 2 previously documented warnings (unmapped questions and distractor count). Sprint 2 dataset substrate remains intact and frozen.

### 4.4 Bytecode Compilation Sanity Check
Executed:
```bash
python -c "import py_compile; py_compile.compile('src/retrieval/reranker.py', doraise=True); py_compile.compile('tests/test_reranker.py', doraise=True); py_compile.compile('src/exceptions.py', doraise=True); py_compile.compile('src/retrieval/__init__.py', doraise=True); print('PY_COMPILE ALL PASS')"
```
Output:
```text
PY_COMPILE ALL PASS
```

---

## 5. Verification Against All 15 Contract Requirements

| # | Contract / Invariant | Status | Verification Detail |
|---|---|---|---|
| 1 | **Descending Score Ordering** | Verified | Tested in `test_descending_score_ordering`. Highest scores appear at rank 1. |
| 2 | **Score-Candidate Association** | Verified | Tested in `test_score_association_with_candidate_ids`. Candidate ID mappings verified against scores. |
| 3 | **Stable Tie-Breaking (Original Rank)** | Verified | Tested in `test_stable_tie_breaking`. Identical scores preserve ascending `retrieval_rank`. |
| 4 | **Fallback Tie-Breaking (Alphabetical ID)** | Verified | Tested in `test_alphabetical_tie_breaking_fallback`. Co-occurring identical ranks sorted by `candidate_id`. |
| 5 | **Preservation of Original Ranks** | Verified | Tested in `test_preservation_of_original_ranks`. `original_rank` matches first-stage rank while `reranked_rank` reflects new position. |
| 6 | **Empty Pool Behavior** | Verified | Tested in `test_empty_pool_behavior`. Returns `RerankResult` with `candidate_count=0` without invoking model. |
| 7 | **Invalid / Malformed Input Handling** | Verified | Tested in `test_invalid_query_and_malformed_inputs`. Validates non-empty queries, pool type, constructor args. |
| 8 | **Score Count Mismatch Detection** | Verified | Tested in `test_score_count_mismatch`. Raises `RerankerScoringError` when score count $\ne$ candidate count. |
| 9 | **Non-Finite Score Rejection (NaN)** | Verified | Tested in `test_nan_score_rejection`. Rejects NaN outputs with `RerankerScoringError`. |
| 10 | **Non-Finite Score Rejection (Inf)** | Verified | Tested in `test_inf_score_rejection`. Rejects positive/negative infinite scores with `RerankerScoringError`. |
| 11 | **Source Pool Immutability** | Verified | Tested in `test_source_pool_immutability`. `CandidatePool` instances and lists remain unaltered. |
| 12 | **Candidate Membership Preservation** | Verified | Tested in `test_candidate_membership_preservation`. Set of candidate IDs before and after reranking is identical. |
| 13 | **Provenance Preservation** | Verified | Tested in `test_source_pool_provenance_preservation`. `source_pool_id` and SHA-256 `source_pool_hash` preserved in output. |
| 14 | **Lazy Loading & Offline Testing** | Verified | Tested in `test_lazy_loading`. Zero model weights downloaded on import/initialization; mock scorer supported. |
| 15 | **Strict Input Allowlist / Anti-Leakage** | Verified | Tested in `test_strict_model_input_allowlist_anti_leakage`. Only sanitized query and text reach scorer; gold answers and conditions blocked. |

---

## 6. Known Limitations & Explicit Deferred Scope

### Current Limitations:
1. **Single-Node Execution:** Cross-encoder inference in `CrossEncoderReranker` is currently executed sequentially or in single-process batches. Multi-GPU sharded inference is not implemented.
2. **Tokenizer Length Truncation:** Passages exceeding the model's sequence length limit (default 512 tokens) are truncated by `CrossEncoder`'s internal tokenizer. Chunks created with `SentenceAlignedChunker` (~500 characters) comfortably fit within this boundary.

### Explicitly Deferred to Sprint 4.2:
1. **`CESelectionPolicy`:** The selection policy that extracts the top-$N$ candidates from a `RerankResult` to construct generator context remains unimplemented.
2. **Paired Evaluation Runner:** Running paired comparative experiments ($NoCE$ vs. $CE$) across the experimental controller and computing delta coverage metrics is scheduled for Sprint 4.2.
3. **Downstream Generation Integration:** Feeding reranked contexts into downstream generator pipelines is deferred until after selection policies and paired evaluation runners are validated.
