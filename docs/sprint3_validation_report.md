# Sprint 3 — Experimental Controller Validation Report

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Sprint:** 3 (Experimental Controller)  
**Date:** 2026-10-13  
**Status:** PASS — ALL 10 EXIT GATES VERIFIED  

---

## 1. Validation Execution Log

All checks were executed from clean processes within the workspace `c:\Users\Rishab Tiwari\Desktop\rag-research`.

| # | Verification Step | Exact Command Executed | Exit Code | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **V1** | **Python Syntax Compilation** | `python -c "import compileall; compileall.compile_dir('src/experiment', force=True); compileall.compile_file('src/chunking/sentence_aligned.py', force=True); compileall.compile_file('src/retrieval/rrf.py', force=True); compileall.compile_file('tests/test_controller.py', force=True)"` | `0` | **PASS**: All 10 new modules, chunking adapter, RRF update, and test suite compiled with zero syntax errors. |
| **V2** | **Sprint 3 Focused Test Suite** | `pytest tests/test_controller.py` | `0` | **PASS**: 21/21 tests passed in 9.44s. |
| **V3** | **Complete Pytest Suite** | `pytest tests/` | `0` | **PASS**: 30/30 tests passed in 38.10s (9 baseline + 21 new tests). |
| **V4** | **Sprint 2 Dataset Validator** | `python -m src.dataset.validator` | `0` | **PASS WITH WARNINGS**: Exactly 18/18 checks passed, 0 failures, 2 documented raw-dataset warnings. |
| **V5** | **Real Artifact Evidence Ingestion** | `python -c "from src.experiment.evidence_matcher import EvidenceMatcher; m = EvidenceMatcher.from_jsonl('data/dataset_preparation/evidence/required_evidence.jsonl'); print(f'Loaded {sum(len(v) for v in m._evidence_by_query.values())} evidence units across {len(m._evidence_by_query)} questions.')"` | `0` | **PASS**: Successfully loaded 18,005 evidence units across 7,405 questions from the real frozen Sprint 2 file. |
| **V6** | **Git Working Tree Audit** | `git status` | `0` | **PASS**: All frozen artifacts, historical results, and dataset preparation files preserved intact. |

---

## 2. Test Suite Breakdown (`tests/test_controller.py`)

The new test suite in `tests/test_controller.py` exercises 21 focused assertions:

1. `test_candidate_immutability`: Confirms that `Candidate` attributes and deeply nested `metadata` dictionaries reject in-place mutations.
2. `test_pool_immutability`: Confirms that `CandidatePool` container and candidate sequence cannot be modified.
3. `test_duplicate_candidate_ids_rejected`: Asserts that `CandidatePool` raises `ValueError` if duplicate candidate IDs exist.
4. `test_pool_serialization_round_trip`: Verifies bit-for-bit identity after JSON serialization and deserialization.
5. `test_pool_fingerprint_verification`: Asserts that `PoolStore.load_pool()` catches file tampering and raises `PoolCorruptionError`.
6. `test_paired_pool_identity_invariant`: Verifies that paired No-CE and simulated CE branches receive identical candidate sets and identical SHA-256 fingerprints ($C_q^{\text{CE}} \equiv C_q^{\text{NoCE}}$).
7. `test_complete_containment_and_whitespace`: Tests positive complete containment, whitespace variations, and rejection of partial sentence matches.
8. `test_coverage_calculation_and_deduplication`: Verifies exact $k / m$ calculations and asserts that duplicate evidence chunks do not inflate coverage.
9. `test_distribution_metrics_calculations`: Tests normalized ranks $r_i'$, tertile assignments (Head/Mid/Tail), and evidence span ($\max - \min$).
10. `test_distribution_edge_cases`: Verifies undefined handling and reason codes for 0 and 1 matched evidence hits.
11. `test_controller_config_validation`: Tests budget validation ($1 \le N \le K$, rejection of $N > K$, rejection of invalid retrievers).
12. `test_no_ce_selection_policy`: Verifies that No-CE selects the top-$N$ candidates in original retrieval order without pool mutation.
13. `test_leakage_firewall_strips_sensitive_data`: Confirms that `sanitize_candidate_for_model()` removes all Class B and Class C metadata.
14. `test_deterministic_id_generation`: Verifies deterministic candidate ID generation (`doc_Einstein_c003`).
15. `test_seed_reproducibility`: Verifies that identical seeds yield identical random sequences.
16. `test_sentence_aligned_chunking_preserves_sentences`: Tests that `SentenceAlignedChunker` never cuts mid-sentence and preserves oversized sentences.
17. `test_controller_observational_flow`: Tests single-query processing, candidate starvation detection ($|C_q| < K$), and warning logging.
18. `test_controller_interventional_pool_construction`: Tests controlled pool synthesis with exact gold evidence count and TAIL distribution placement.
19. `test_evidence_matcher_from_real_frozen_artifact`: Loads the real frozen `required_evidence.jsonl` file and verifies 18,005 evidence units across 7,405 questions.
20. `test_controller_batch_run_and_manifest`: Verifies batch query processing, manifest generation, and SHA-256 fingerprint auditing.
21. `test_infeasible_intervention_reporting`: Asserts that requesting impossible gold evidence counts raises `ValueError`.

---

## 3. Ten Sprint 3 Exit Gates Evaluation

| Gate | Exit Criterion | Status | Empirical Validation Evidence |
| :--- | :--- | :--- | :--- |
| **E1** | **Formal Candidate Container** | **PASS** | `Candidate` and `CandidatePool` dataclasses are fully implemented in `src/experiment/schema.py` with frozen top-level fields and deeply frozen nested metadata. Verified by `test_candidate_immutability` and `test_duplicate_candidate_ids_rejected`. |
| **E2** | **Pool Identity Invariant** | **PASS** | Candidate pools are serialized with deterministic SHA-256 content hashes. Paired branches receive identical candidate sets and fingerprints ($C_q^{\text{CE}} \equiv C_q^{\text{NoCE}}$). Verified by `test_paired_pool_identity_invariant` and `test_pool_fingerprint_verification`. |
| **E3** | **Dual Budget Separation** | **PASS** | $K$ (candidate depth) and $N$ (context budget) are independently configured and validated with the constraint $1 \le N \le K$. Verified by `test_controller_config_validation`. |
| **E4** | **Sentence Containment** | **PASS** | `SentenceAlignedChunker` groups canonical sentences without splitting atomic boundaries, guaranteeing complete containment ($e_i \subseteq c_j$) and zero false omissions. Verified by `test_sentence_aligned_chunking_preserves_sentences`. |
| **E5** | **Live Coverage Evaluation** | **PASS** | `EvidenceMatcher` matches complete canonical sentence text against candidate text using approved whitespace normalization, computing exact $k / m$ without token overlap. Verified by `test_complete_containment_and_whitespace` and `test_coverage_calculation_and_deduplication`. |
| **E6** | **Distribution Metrics** | **PASS** | Track A (Rank-Region tertiles) and Track B (Spacing/Span) are computed independently on real candidate ranks, with undefined cases handled cleanly. Verified by `test_distribution_metrics_calculations` and `test_distribution_edge_cases`. |
| **E7** | **Leakage Prevention** | **PASS** | Strict Class A allowlist (`ModelFacingCandidate`) filters out all Class B gold supervision and Class C controller conditions before prompt assembly. Verified by `test_leakage_firewall_strips_sensitive_data`. |
| **E8** | **Starvation & Infeasibility** | **PASS** | Pools with $|C_q| < K$ trigger explicit starvation warnings without silent padding. Infeasible interventions raise explicit `ValueError`s. Verified by `test_controller_observational_flow` and `test_infeasible_intervention_reporting`. |
| **E9** | **Seed Reproducibility** | **PASS** | `seed_everything()` configures random state; deterministic candidate IDs and stable SHA-256 hashing guarantee repeatable pool outputs across runs. Verified by `test_seed_reproducibility` and `test_deterministic_id_generation`. |
| **E10** | **Complete Test Suite** | **PASS** | All 30 tests in `pytest tests/` pass (9 baseline + 21 new tests). The Sprint 2 dataset validator executes cleanly with 18/18 checks passed. |

---

## 4. Preservation of Existing Artifacts

- **Sprint 2 Dataset Artifacts:** `data/dataset_preparation/` and `dataset_preparation/` files (`questions.jsonl`, `corpus_documents.jsonl`, `required_evidence.jsonl`, `population.jsonl`, `evidence_to_corpus.jsonl`) remain completely untouched and verified.
- **Raw Benchmark Provenance:** `data/raw/benchmarks/provenance.json` cryptographic hashes remain valid.
- **Historical Evaluations:** `data/evaluation/benchmark_summary.md` and `data/evaluation/evaluation_results.json` were preserved without modification or deletion.
- **Production Application Configuration:** `config/config.yaml` remains at `top_k: 3` for default application usage.
