# Sprint 4.2 — CE Selection Policy & Paired Evaluation Preparation Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Sprint:** 4.2 (CE Selection Policy & Paired Evaluation Preparation)  
**Date:** 2026-10-14  
**Status:** COMPLETED — ALL 16 CONTRACTS VERIFIED (16/16 PASSED, ZERO FAILURES)  

---

## 1. Executive Summary

Sprint 4.2 bridges the Sprint 3 Experimental Controller substrate with the Sprint 4.1 Cross-Encoder Reranker Interface by implementing the **Context Selection Layer** and **Paired Selection Evaluation Container**. 

The core achievement of Sprint 4.2 is the creation of an auditable, deterministic comparative framework where:
1. Both the baseline **No-CE** branch and the neural **Cross-Encoder (CE)** branch consume the **identical frozen candidate pool** $C_q$.
2. Candidate pools remain deeply immutable throughout all selection and reranking operations.
3. Candidate membership, candidate IDs, scores, and original retrieval ranks are verified against cryptographic SHA-256 fingerprints before selection occurs.
4. Selected-context evidence coverage is calculated independently for the pre-reranking pool, the No-CE selected context, and the CE selected context using the frozen Sprint 2 containment rule ($e_i \subseteq c_j$) under whitespace normalization.
5. All Class B (gold answers/evidence) and Class C (controller interventional flags) annotations remain strictly firewalled from model-facing prompts.

**Strict Scope Boundary:**  
In accordance with research specifications, downstream generation integration, full-dataset experiments, and end-to-end answer quality evaluation ($EM$, $F_1$, LLM judge) remain **strictly unimplemented** in Sprint 4.2.

---

## 2. Architecture & Interfaces Implemented

### 2.1 Exception Hierarchy (`src/exceptions.py`)
Extended the research framework with explicit selection exceptions:
- `SelectionError(RAGBaseException)`: Raised when context selection fails, candidate membership does not match, scores are non-finite, or source-pool fingerprints mismatch.
- `PairedSelectionError(SelectionError)`: Raised when paired selection comparison violates pairing invariants (e.g. mismatched source pool IDs, divergent $N$ budgets, or pool mutation).

### 2.2 Model-Facing Allowlist & Selection Containers (`src/experiment/selection.py`)

#### `ModelFacingCandidate` (`@dataclass(frozen=True)`)
Extended to support optional rerank coordinates without breaking backwards compatibility:
- `candidate_id: str`: Unique identifier.
- `text: str`: Normalized passage text.
- `retrieval_rank: int`: First-stage retrieval rank ($1$-based).
- `retrieval_score: Optional[float]`: First-stage retrieval score.
- `document_id: str`: Canonical document identifier.
- `reranked_rank: Optional[int] = None`: Cross-encoder rank position ($1$-based).
- `reranker_score: Optional[float] = None`: Finite cross-encoder logit/score.

#### `ContextSelection` (`@dataclass(frozen=True)`)
Unified immutable representation for selected contexts from either No-CE or CE branches:
- `query_id: str`: Query identifier.
- `n_budget: int`: Configured context budget $N$.
- `selected_candidates: Tuple[Union[Candidate, RerankedCandidate], ...]`: Ordered tuple of selected candidates.
- `selection_policy: str`: Policy identifier (`"NoCE_top_N"` or `"CE_top_N"`).
- `source_pool_id: str`: Origin candidate pool ID.
- `source_pool_hash: str`: SHA-256 content fingerprint of the origin candidate pool.
- `is_starved: bool`: True if $|C_q| < N$.
- `status: str`: Status code (`"SUCCESS"`, `"STARVED"`, `"EMPTY_POOL"`).
- `coverage: Optional[CoverageResult]`: Selected-context evidence coverage result.
- `diagnostics: Mapping[str, Any]`: Frozen execution diagnostics.

### 2.3 Selection Policies (`src/experiment/selection.py`)

#### `NoCESelectionPolicy(BaseSelectionPolicy)`
- **Behavior:** Selects the first $N$ candidates in the original first-stage retrieval order ($r = 1, \dots, N$).
- **Starvation Handling:** If $|C_q| < N$, selects all available candidates ($|C_q|$) and sets `is_starved = True`. Never pads with dummy candidates.
- **Empty Pool Handling:** Explicitly returns `ContextSelection(status="EMPTY_POOL", candidate_count=0)`.

#### `CESelectionPolicy(BaseSelectionPolicy)`
- **Inputs:** Consumes `pool: CandidatePool`, `rerank_result: RerankResult`, and optional `n_budget: Optional[int]`.
- **Pre-Selection Invariant Verification:**
  1. `rerank_result.source_pool_id == pool.pool_id` (rejects pool ID mismatch).
  2. `rerank_result.source_pool_hash == pool.content_hash` (rejects fingerprint mismatch).
  3. `rerank_result.query_id == pool.query_id` (rejects query ID mismatch).
  4. Candidate counts and set of candidate IDs are identical (rejects missing or foreign candidates).
  5. Candidate text, document ID, chunk ID, and original rank match the source pool $1:1$.
  6. All cross-encoder scores are finite (`math.isnan(s) == False` and `math.isinf(s) == False`).
  7. Rerank status must be `"SUCCESS"` (or `"EMPTY_POOL"`).
- **Selection Algorithm:**
  1. Sorts candidates by deterministic contract: `(-score, original_rank, candidate_id)`.
  2. Selects top-$N$ candidates (or all available if $|C_q| < N$).
  3. Returns immutable `ContextSelection`.

### 2.4 Paired Selection Container & Coordinator (`src/experiment/selection.py`)

#### `PairedSelectionResult` (`@dataclass(frozen=True)`)
Immutable audit record for paired evaluation:
- Tracks `query_id`, `source_pool_id`, `source_pool_hash`, `requested_k`, `requested_n`, `actual_candidate_count`.
- Holds both `no_ce_selection: ContextSelection` and `ce_selection: Optional[ContextSelection]`.
- Records candidate IDs and ranks for both branches: `no_ce_candidate_ids`, `no_ce_ranks`, `ce_candidate_ids`, `ce_original_ranks`, `ce_reranked_ranks`, `ce_scores`.
- Holds `reranker_model_name`, `status`, `is_starved`, `failure_reason`, and `config_fingerprint`.
- Enforces hard invariants in `__post_init__`:
  - When status is `"SUCCESS"`, `"STARVED"`, or `"EMPTY_POOL"`, both branches must reference the same `source_pool_id`, `source_pool_hash`, and context budget $N$.
  - A failed CE run (`status="CE_FAILURE"`) cannot be represented as a successful comparison.

#### `PairedContextSelector` and `run_paired_selection(...)`
- Orchestrates the paired workflow over a `CandidatePool`.
- Verifies pool fingerprint before and after selection to guarantee zero pool mutation.
- Captures CE inference failures gracefully without corrupting the No-CE result or emitting partial successes.
- Evaluates independent evidence coverage across pool, No-CE context, and CE context.

### 2.5 Selected-Context Evidence Coverage (`src/experiment/evidence_matcher.py`)
Extended `EvidenceMatcher` with:
- `evaluate_candidates(query_id, candidates, evidence_units=None) -> CoverageResult`: Evaluates containment on any candidate sequence.
- `evaluate_context(selection, evidence_units=None) -> CoverageResult`: Evaluates containment directly on a `ContextSelection`.
- `evaluate_pool(pool, evidence_units=None) -> CoverageResult`: Retained with identical behavior, delegating to `evaluate_candidates`.

---

## 3. Files Created and Modified

| File | Change Type | Description |
|---|---|---|
| `src/exceptions.py` | Modified | Added `SelectionError` and `PairedSelectionError`. |
| `src/experiment/selection.py` | Modified | Implemented `CESelectionPolicy`, `PairedSelectionResult`, `PairedContextSelector`, `run_paired_selection`, and extended `ModelFacingCandidate` / `ContextSelection`. |
| `src/experiment/evidence_matcher.py` | Modified | Added `evaluate_candidates` and `evaluate_context` methods to support selected-context evaluation. |
| `src/experiment/__init__.py` | Modified | Re-exported `CESelectionPolicy`, `PairedSelectionResult`, `PairedContextSelector`, and `run_paired_selection`. |
| `tests/test_selection.py` | Created | Comprehensive test suite containing 16 unit and integration tests covering all requirements. |
| `docs/sprint4_2_selection_report.md` | Created | This architectural and validation deliverable report. |

---

## 4. Empirical Test Verification

### 4.1 Dedicated Selection Test Suite (`tests/test_selection.py`)
Executed via:
```bash
pytest tests/test_selection.py -v
```

Execution Result:
```text
============================= test session starts =============================
platform win32 -- Python 3.13.5, pytest-8.4.2, pluggy-1.6.0
collecting ... collected 16 items

tests/test_selection.py::test_ce_selects_highest_scoring_n PASSED        [  6%]
tests/test_selection.py::test_no_ce_selects_first_n_original PASSED      [ 12%]
tests/test_selection.py::test_both_branches_use_same_source_pool_fingerprint PASSED [ 18%]
tests/test_selection.py::test_membership_and_pool_identity_validated PASSED [ 25%]
tests/test_selection.py::test_candidate_score_associations_preserved PASSED [ 31%]
tests/test_selection.py::test_original_and_reranked_ranks_remain_distinct PASSED [ 37%]
tests/test_selection.py::test_equal_score_ordering_deterministic PASSED  [ 43%]
tests/test_selection.py::test_invalid_n_rejected PASSED                  [ 50%]
tests/test_selection.py::test_empty_pools_handled_explicitly PASSED      [ 56%]
tests/test_selection.py::test_starved_pools_follow_policy_without_padding PASSED [ 62%]
tests/test_selection.py::test_source_pools_remain_immutable PASSED       [ 68%]
tests/test_selection.py::test_mismatched_pool_id_or_fingerprint_rejected PASSED [ 75%]
tests/test_selection.py::test_missing_or_non_finite_scores_rejected PASSED [ 81%]
tests/test_selection.py::test_evidence_coverage_calculated_separately_for_each_context PASSED [ 87%]
tests/test_selection.py::test_evidence_annotations_never_in_model_facing_data PASSED [ 93%]
tests/test_selection.py::test_ce_failure_cannot_produce_successful_paired_result PASSED [100%]

============================= 16 passed in 9.35s ==============================
```

### 4.2 Sprint 3 Controller Test Suite (`tests/test_controller.py`)
Executed via:
```bash
pytest tests/test_controller.py -v
```

Execution Result:
```text
============================= 21 passed in 9.12s ==============================
```

### 4.3 Sprint 4.1 Cross-Encoder Reranker Suite (`tests/test_reranker.py`)
Executed via:
```bash
pytest tests/test_reranker.py -v
```

Execution Result:
```text
======================= 16 passed, 1 skipped in 15.37s ========================
```

### 4.4 Full Repository Regression Test Suite (`pytest tests/`)
Executed via:
```bash
pytest tests/
```

Execution Result:
```text
collected 63 items

tests\test_chunking.py .                                                 [  1%]
tests\test_controller.py .....................                           [ 34%]
tests\test_embeddings.py .                                               [ 36%]
tests\test_hybrid.py .....                                               [ 44%]
tests\test_reranker.py ................s                                 [ 71%]
tests\test_retrieval.py .                                                [ 73%]
tests\test_selection.py ................                                 [ 98%]
tests\test_vector_store.py .                                             [100%]

======================= 62 passed, 1 skipped in 40.07s ========================
```

### 4.5 Sprint 2 Dataset Substrate Sanity Check
Executed via:
```bash
python -m src.dataset.validator
```

Execution Result:
```text
Validation complete. Verdict: PASS WITH WARNINGS. Report saved to validation_reports\preparation_report.json
Exit Code: 0 (18/18 validation checks pass; 2 documented warnings)
```

### 4.6 Bytecode Compilation Sanity Check
Executed via:
```bash
python -c "import py_compile; py_compile.compile('src/exceptions.py', doraise=True); py_compile.compile('src/experiment/selection.py', doraise=True); py_compile.compile('src/experiment/evidence_matcher.py', doraise=True); py_compile.compile('src/experiment/__init__.py', doraise=True); py_compile.compile('tests/test_selection.py', doraise=True); print('ALL COMPILED SUCCESSFULLY')"
```
Output:
```text
ALL COMPILED SUCCESSFULLY
```

---

## 5. Verification Against All 16 Contract Requirements

| # | Contract / Invariant | Status | Verification Detail |
|---|---|---|---|
| 1 | **CE selects highest-scoring N** | Verified | Tested in `test_ce_selects_highest_scoring_n`. Sorts candidates by descending CE score and selects top $N$. |
| 2 | **No-CE selects first N original** | Verified | Tested in `test_no_ce_selects_first_n_original`. Selects $r = 1, \dots, N$ in original retrieval rank order. |
| 3 | **Same source-pool fingerprint** | Verified | Tested in `test_both_branches_use_same_source_pool_fingerprint`. Asserts `source_pool_hash` identity across both branches. |
| 4 | **Membership & ID validation** | Verified | Tested in `test_membership_and_pool_identity_validated`. Rejects candidate count mismatches, alien IDs, or query ID drift. |
| 5 | **Candidate-score association** | Verified | Tested in `test_candidate_score_associations_preserved`. Asserts $1:1$ mapping of scores and retrieval scores to candidate IDs. |
| 6 | **Original vs. reranked ranks distinct** | Verified | Tested in `test_original_and_reranked_ranks_remain_distinct`. `original_rank` and `reranked_rank` are independently preserved. |
| 7 | **Deterministic tie-breaking** | Verified | Tested in `test_equal_score_ordering_deterministic`. Equal CE scores break ties on ascending original rank, then candidate ID. |
| 8 | **Invalid N budget rejected** | Verified | Tested in `test_invalid_n_rejected`. Non-positive $N \le 0$ raises `ValueError`. |
| 9 | **Empty pool handling** | Verified | Tested in `test_empty_pools_handled_explicitly`. Produces explicit `ContextSelection(status="EMPTY_POOL")` without crashing. |
| 10 | **Starved pool handling** | Verified | Tested in `test_starved_pools_follow_policy_without_padding`. When $|C_q| < N$, selects all available candidates with `is_starved=True`; no padding. |
| 11 | **Source pool immutability** | Verified | Tested in `test_source_pools_remain_immutable`. Asserts object identity and content hash remain unchanged; mutation raises `FrozenInstanceError`. |
| 12 | **Mismatched pool ID or fingerprint** | Verified | Tested in `test_mismatched_pool_id_or_fingerprint_rejected`. Raises `SelectionError` on ID or hash divergence. |
| 13 | **Missing / non-finite scores rejected** | Verified | Tested in `test_missing_or_non_finite_scores_rejected`. Enforces finite numeric scores on all candidates. |
| 14 | **Independent context evidence coverage** | Verified | Tested in `test_evidence_coverage_calculated_separately_for_each_context`. Measures pool coverage, No-CE context coverage, and CE context coverage independently without overwriting. |
| 15 | **Model-facing firewall isolation** | Verified | Tested in `test_evidence_annotations_never_in_model_facing_data`. Gold answers, required evidence IDs, and condition flags stripped by Class A allowlist. |
| 16 | **CE failure cannot produce success** | Verified | Tested in `test_ce_failure_cannot_produce_successful_paired_result`. Reranker exceptions emit `status="CE_FAILURE"` and reject fake successful pairings. |

---

## 6. Known Limitations & Explicit Deferred Scope

### Current Limitations:
1. **Single-Pool Execution:** `PairedContextSelector` operates on an individual `CandidatePool`. Orchestrating batch runs across large evaluation sets is the responsibility of the forthcoming paired evaluation runner.
2. **Offline Tests Only:** All unit tests operate offline with fake scorers; no neural model weights were downloaded or invoked during test execution.

### Explicitly Deferred Scope:
1. **Downstream Generator Integration:** Connecting selected contexts to LLM generation prompts and collecting completions is strictly deferred.
2. **Paired Answer Quality Evaluation:** Computing generation metrics ($EM$, $F_1$, LLM judge answer accuracy) and full-dataset benchmark comparisons remain unimplemented.
