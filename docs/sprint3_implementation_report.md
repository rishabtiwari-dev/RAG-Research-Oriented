# Sprint 3 — Experimental Controller Implementation Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Sprint:** 3 (Experimental Controller)  
**Date:** 2026-10-13  
**Status:** COMPLETED — ALL 10 EXIT GATES PASS  

---

## 1. Executive Summary

Sprint 3 has fully implemented the **Experimental Controller** substrate for the research project, resolving every gap identified in the forensic architecture audit. The controller acts as the orchestration and auditing engine that bridges first-stage retrieval with downstream multi-hop evaluation, enforcing the frozen research protocol and information boundaries.

Key achievements:
1. **Formal Immutable Schemas (`src/experiment/schema.py`):** Immutable `Candidate` and `CandidatePool` data models with deeply frozen metadata dictionaries, deterministic SHA-256 content hashing, duplicate candidate ID detection, and full JSON round-trip serialization.
2. **Centralized Randomness & Deterministic IDs (`src/experiment/randomness.py`):** Seed utility covering Python, NumPy, and PyTorch; deterministic candidate ID generation (`{doc_id}_c{idx:03d}`); and elimination of process-randomized hashing in Reciprocal Rank Fusion (`src/retrieval/rrf.py`).
3. **Sentence-Aligned Chunking (`src/chunking/sentence_aligned.py`):** Dedicated chunker that groups canonical sentences without splitting atomic boundaries, guaranteeing complete containment ($e_i \subseteq c_j$) and eliminating false-negative retrieval omissions.
4. **Operational Evidence Matching (`src/experiment/evidence_matcher.py`):** Complete containment matcher with approved whitespace normalization, evaluating exact evidence coverage ($k / m$) against the frozen Sprint 2 dataset without token-overlap heuristics.
5. **Dual Distribution Metrics (`src/experiment/distribution.py`):** Computes normalized ranks $r_i'$, Track A rank-region tertiles (Head, Mid, Tail), and Track B evidence span ($\max(r) - \min(r)$) with explicit undefined handling for 0 and 1 hit cases.
6. **Candidate Pool Store (`src/experiment/pool_store.py`):** File-backed persistence (`data/pools/<run_id>/<query_id>.jsonl`) verifying SHA-256 fingerprints on load and catching corruption.
7. **No-CE Selection & Anti-Leakage Firewall (`src/experiment/selection.py`):** Baseline selection of top-$N$ candidates in original retrieval order without mutation, alongside a strict Class A allowlist sanitizer stripping all Class B (gold supervision) and Class C (controller condition) metadata before model exposure.
8. **Experimental Controller Core (`src/experiment/controller.py`):** Orchestrates queries, detects candidate starvation ($|C_q| < K$), supports both Observational (Track 1) and Interventional (Track 2) pools, and generates structured run manifests.

---

## 2. Directory & Module Deliverables

### Core Architecture Modules Created:
- `src/experiment/__init__.py`: Package entry point exporting all schemas and controller classes.
- `src/experiment/schema.py`: `Candidate`, `CandidatePool`, `PoolOrigin` dataclasses.
- `src/experiment/randomness.py`: Centralized seed and deterministic hashing utilities.
- `src/experiment/evidence_matcher.py`: Operational containment matcher and `CoverageResult`.
- `src/experiment/distribution.py`: Track A (tertiles) and Track B (span) distribution calculators.
- `src/experiment/pool_store.py`: `PoolStore`, `RunManifest`, and `PoolCorruptionError`.
- `src/experiment/selection.py`: `NoCESelectionPolicy`, `ContextSelection`, `ModelFacingCandidate`, and leakage sanitizer.
- `src/experiment/config.py`: Pydantic `ControllerConfig` enforcing budget constraints $1 \le N \le K$.
- `src/experiment/controller.py`: `ExperimentalController` core and `QueryResult`.
- `src/chunking/sentence_aligned.py`: `SentenceAlignedChunker` preserving atomic sentences.

### Supporting Configuration & Documentation:
- `config/experiment_config.yaml`: Example research configuration.
- `docs/sprint3_decisions.md`: Formal resolutions for Decisions A, B, C, and D.
- `docs/sprint3_implementation_report.md`: This report.
- `docs/sprint3_validation_report.md`: Complete empirical test and verification audit.
- `tests/test_controller.py`: 21 comprehensive pytest unit and integration tests.

---

## 3. Implementation Details by Task

### Task 1: Formal Candidate and Pool Schemas
`Candidate` and `CandidatePool` enforce immutability at both the top-level dataclass level (`frozen=True`) and nested metadata level using recursive freezing (`freeze_value()`). Candidate metadata cannot be mutated in place. Canonical serialization formats floating-point scores deterministically, and `CandidatePool.compute_content_hash()` calculates a cryptographic SHA-256 fingerprint over the ordered candidate representations. Duplicate candidate IDs trigger an immediate `ValueError`.

### Task 2: Deterministic IDs and Seed Management
`seed_everything(seed)` configures Python `random`, `numpy.random`, and sets `PYTHONHASHSEED`. Candidate IDs are constructed deterministically as `{doc_id}_c{chunk_index:03d}`. In `src/retrieval/rrf.py`, the fallback `hash(doc.page_content)` was replaced with `hashlib.sha256(doc.page_content.encode('utf-8')).hexdigest()[:16]`, ensuring that tie-breaking across dense and sparse rank lists is 100% deterministic across Python process restarts.

### Task 3: Sentence-Aligned Chunking
`SentenceAlignedChunker` groups canonical sentences up to the target length (~500 characters) without ever splitting an atomic sentence boundary. When an individual sentence exceeds the character budget, it remains intact as a single chunk. Offsets (`char_start`, `char_end`) and `sentence_ids` are retained in chunk metadata.

### Task 4: Operational Evidence Matching
`EvidenceMatcher` implements the exact complete containment rule:
$$e_i \subseteq c_j \iff \text{normalize\_whitespace}(e_i.\text{text}) \in \text{normalize\_whitespace}(c_j.\text{text})$$
Partial matches are strictly rejected. Multiple occurrences of the same evidence unit across different candidate chunks do not inflate the numerator $k$. The exact ratio $k / m$ is returned along with detailed diagnostics.

### Task 5: Distribution Metrics
`compute_distribution_metrics` computes normalized ranks $r_i' = \frac{r_i - 1}{K - 1}$ and maps them to tertiles:
- Head: $[0.0, 1/3)$
- Mid: $[1/3, 2/3)$
- Tail: $[2/3, 1.0]$
Evidence span is computed as $\max(r) - \min(r)$. For 0 or 1 matched evidence units, span is explicitly marked as undefined (`span_defined = False`, `evidence_span = None`) with explanatory reason codes.

### Task 6: Pool Snapshot Persistence
`PoolStore` persists candidate pools to canonical JSONL (`data/pools/<run_id>/<query_id>.jsonl`) and creates run manifests (`manifest.json`). Upon loading, `PoolStore.load_pool()` recomputes the SHA-256 fingerprint and asserts identity against the header hash, raising `PoolCorruptionError` if any candidate text or rank was tampered with.

### Task 7: Selection Policy & Leakage Firewall
`NoCESelectionPolicy` extracts the first $N$ candidates in original retrieval order without applying score thresholds or mutating the source pool. `sanitize_candidate_for_model()` passes only allowlisted Class A fields (`candidate_id`, `text`, `retrieval_rank`, `retrieval_score`, `document_id`) into `ModelFacingCandidate`, guaranteeing that gold answers, required evidence annotations, and controller condition tags never reach prompt construction.

### Task 8: Experimental Configuration
`ControllerConfig` validates all experimental parameters, verifying $1 \le N \le K$, valid retriever types, bounded target coverage ($[0.0, 1.0]$), and explicit sampling universes.

### Task 9: Controller Core
`ExperimentalController` orchestrates the complete workflow:
- Normalizes raw retriever outputs into immutable `Candidate` instances.
- Detects candidate starvation ($|C_q| < K$) and logs structured warnings.
- Freezes and fingerprints `CandidatePool` instances.
- Evaluates live evidence coverage and distribution metrics.
- Emits sanitized `ModelFacingCandidate` context for downstream generator consumption.
- Generates structured `RunManifest` metadata tracking all query fingerprints.
