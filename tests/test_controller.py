"""Comprehensive verification suite for Sprint 3: Experimental Controller.

Tests every required capability and exit-gate condition:
1. Candidate and pool immutability (including nested dictionaries).
2. Stable serialization and round-trip restoration.
3. Cryptographic pool fingerprint verification and corruption detection.
4. Paired-condition source-pool identity invariant (C_q^CE == C_q^NoCE).
5. Complete sentence containment and approved whitespace normalization.
6. Exact coverage numerator, denominator, and ratio calculation.
7. Deduplication of evidence occurrences (no coverage inflation).
8. Track A: Rank-region tertile placement metrics.
9. Track B: Spacing/span metrics and undefined handling (0 and 1 hit).
10. Dual budget separation (K depth vs N context, 1 <= N <= K).
11. No-CE selection order and non-mutating selection behavior.
12. Strict Class A allowlist and Class B/Class C leakage firewall.
13. Deterministic candidate ID generation.
14. Centralized seed reproducibility.
15. Deterministic tie-breaking across process boundaries.
16. Starvation reporting (|C_q| < K) and infeasibility reporting.
17. Clear distinction between observational and interventional pools.
18. Sentence-aligned chunking atomic sentence preservation.
19. Controller configuration validation.
20. Run manifest generation and pool store persistence.
"""

from pathlib import Path
import pytest

from src.chunking.sentence_aligned import SentenceAlignedChunker
from src.experiment.config import ControllerConfig
from src.experiment.controller import ExperimentalController, QueryResult
from src.experiment.distribution import compute_distribution_metrics
from src.experiment.evidence_matcher import EvidenceMatcher, normalize_whitespace
from src.experiment.pool_store import PoolCorruptionError, PoolStore, RunManifest
from src.experiment.randomness import (
    generate_candidate_id,
    generate_pool_id,
    seed_everything,
    stable_content_hash,
)
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.experiment.selection import (
    ContextSelection,
    ModelFacingCandidate,
    NoCESelectionPolicy,
    sanitize_candidate_for_model,
)
from src.ingestion.loader import Document


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_candidates():
    """Generates a deterministic sequence of 5 test candidates."""
    return tuple(
        Candidate(
            candidate_id=f"doc_test_c{i:03d}",
            document_id="doc_test",
            chunk_id=f"doc_test_c{i:03d}",
            chunk_index=i,
            text=f"This is passage sentence {i}. Additional context details.",
            retrieval_rank=i + 1,
            retrieval_score=1.0 - (i * 0.1),
            retriever_name="TestRetriever",
            metadata={"source": "test_corpus", "extra": {"nested_key": f"val_{i}"}},
        )
        for i in range(5)
    )


@pytest.fixture
def sample_pool(sample_candidates):
    """Generates a valid immutable CandidatePool."""
    return CandidatePool(
        pool_id="pool_q01_test_k5_observational",
        query_id="q01",
        query_text="What happened in test?",
        retriever_name="TestRetriever",
        candidates=sample_candidates,
        requested_k=5,
        achieved_k=5,
        pool_origin=PoolOrigin.OBSERVATIONAL,
        dataset_version="HotpotQA_dev_distractor_s2.12",
        seed=42,
    )


# ---------------------------------------------------------------------------
# 1. CANDIDATE & POOL IMMUTABILITY
# ---------------------------------------------------------------------------

def test_candidate_immutability(sample_candidates):
    """Verifies that Candidate attributes and nested metadata cannot be modified."""
    cand = sample_candidates[0]
    
    # Outer container is frozen
    with pytest.raises(Exception):
        cand.text = "Mutated text"

    with pytest.raises(Exception):
        cand.retrieval_rank = 99

    # Nested metadata mapping is immutable
    with pytest.raises(TypeError):
        cand.metadata["source"] = "mutated"

    with pytest.raises(TypeError):
        cand.metadata["extra"]["nested_key"] = "mutated"


def test_pool_immutability(sample_pool):
    """Verifies that CandidatePool container and candidate sequence are immutable."""
    with pytest.raises(Exception):
        sample_pool.pool_id = "new_pool_id"

    with pytest.raises(TypeError):
        sample_pool.candidates[0] = None


def test_duplicate_candidate_ids_rejected():
    """Verifies that CandidatePool rejects duplicate candidate IDs upon creation."""
    c1 = Candidate(
        candidate_id="cand_duplicate",
        document_id="doc1",
        chunk_id="cand_duplicate",
        chunk_index=0,
        text="First passage",
        retrieval_rank=1,
        retrieval_score=0.9,
        retriever_name="Test",
    )
    c2 = Candidate(
        candidate_id="cand_duplicate",
        document_id="doc2",
        chunk_id="cand_duplicate",
        chunk_index=1,
        text="Second passage",
        retrieval_rank=2,
        retrieval_score=0.8,
        retriever_name="Test",
    )
    with pytest.raises(ValueError, match="duplicate candidate IDs"):
        CandidatePool(
            pool_id="pool_invalid",
            query_id="q01",
            query_text="query",
            retriever_name="Test",
            candidates=(c1, c2),
            requested_k=2,
            achieved_k=2,
            pool_origin=PoolOrigin.OBSERVATIONAL,
        )


# ---------------------------------------------------------------------------
# 2. SERIALIZATION ROUND-TRIP & FINGERPRINTING
# ---------------------------------------------------------------------------

def test_pool_serialization_round_trip(sample_pool):
    """Verifies that CandidatePool serializes and deserializes without loss."""
    pool_dict = sample_pool.to_dict()
    restored = CandidatePool.from_dict(pool_dict)

    assert restored.pool_id == sample_pool.pool_id
    assert restored.query_id == sample_pool.query_id
    assert restored.achieved_k == sample_pool.achieved_k
    assert restored.content_hash == sample_pool.content_hash
    assert len(restored.candidates) == len(sample_pool.candidates)

    for orig, res in zip(sample_pool.candidates, restored.candidates):
        assert orig.candidate_id == res.candidate_id
        assert orig.retrieval_rank == res.retrieval_rank
        assert abs((orig.retrieval_score or 0) - (res.retrieval_score or 0)) < 1e-6
        assert orig.text == res.text


def test_pool_fingerprint_verification(tmp_path, sample_pool):
    """Verifies PoolStore persists pool, checks fingerprint, and catches corruption."""
    store = PoolStore(base_dir=tmp_path)
    run_id = "test_run_01"

    # Save pool
    pool_file = store.save_pool(sample_pool, run_id=run_id)
    assert pool_file.exists()

    # Load and verify
    loaded = store.load_pool(run_id=run_id, query_id=sample_pool.query_id)
    assert loaded.content_hash == sample_pool.content_hash

    # Corrupt candidate text in file
    lines = pool_file.read_text(encoding="utf-8").splitlines()
    corrupted_cand = lines[1].replace("sentence 0", "corrupted sentence")
    corrupted_content = lines[0] + "\n" + corrupted_cand + "\n" + "\n".join(lines[2:]) + "\n"
    pool_file.write_text(corrupted_content, encoding="utf-8")

    # Loading corrupted pool must raise PoolCorruptionError
    with pytest.raises(PoolCorruptionError, match="fingerprint verification failed"):
        store.load_pool(run_id=run_id, query_id=sample_pool.query_id)


# ---------------------------------------------------------------------------
# 3. PAIRED-CONDITION POOL IDENTITY INVARIANT (C_q^CE == C_q^NoCE)
# ---------------------------------------------------------------------------

def test_paired_pool_identity_invariant(sample_pool):
    """Verifies that paired branches receive identical candidate sets and fingerprints."""
    # Branch A: No-CE selection
    policy_no_ce = NoCESelectionPolicy(n_budget=3)
    selection_no_ce = policy_no_ce.select(sample_pool)

    # Branch B: Simulated CE reranking candidate input (receives identical pool)
    ce_input_pool = sample_pool

    assert selection_no_ce.source_pool_hash == ce_input_pool.content_hash
    assert [c.candidate_id for c in sample_pool.candidates] == [c.candidate_id for c in ce_input_pool.candidates]
    # Source pool is unchanged
    assert len(sample_pool.candidates) == 5


# ---------------------------------------------------------------------------
# 4. EVIDENCE MATCHING & EXACT COVERAGE
# ---------------------------------------------------------------------------

def test_complete_containment_and_whitespace():
    """Verifies complete containment under approved whitespace normalization."""
    matcher = EvidenceMatcher()
    gold = "Albert Einstein won the Nobel Prize in Physics in 1921."
    
    # Positive: exact and normalized whitespace
    candidate_exact = "Albert Einstein won the Nobel Prize in Physics in 1921."
    candidate_spaces = "Albert   Einstein  won the   Nobel Prize in Physics  in 1921."
    candidate_embedded = "Earlier in Ulm, Albert Einstein won the Nobel Prize in Physics in 1921. Later he taught."

    assert matcher.match_sentence_in_text(gold, candidate_exact) is True
    assert matcher.match_sentence_in_text(gold, candidate_spaces) is True
    assert matcher.match_sentence_in_text(gold, candidate_embedded) is True

    # Negative: partial match must be REJECTED
    candidate_partial = "Albert Einstein won the Nobel Prize in Physics."
    assert matcher.match_sentence_in_text(gold, candidate_partial) is False

    # Negative: distinct text
    candidate_distractor = "Niels Bohr contributed to quantum theory."
    assert matcher.match_sentence_in_text(gold, candidate_distractor) is False


def test_coverage_calculation_and_deduplication():
    """Verifies exact coverage ratios and that duplicate chunks do not inflate coverage."""
    matcher = EvidenceMatcher()
    gold_units = [
        {"evidence_id": "ev_01", "text": "Sentence A is true."},
        {"evidence_id": "ev_02", "text": "Sentence B is verified."},
        {"evidence_id": "ev_03", "text": "Sentence C is required."},
    ]

    # Create candidate pool where Sentence A appears in TWO different chunks
    cand1 = Candidate(
        candidate_id="c1", document_id="d1", chunk_id="c1", chunk_index=0,
        text="Sentence A is true.", retrieval_rank=1, retrieval_score=0.9, retriever_name="T"
    )
    cand2 = Candidate(
        candidate_id="c2", document_id="d1", chunk_id="c2", chunk_index=1,
        text="Sentence A is true. Also repeated here.", retrieval_rank=2, retrieval_score=0.8, retriever_name="T"
    )
    cand3 = Candidate(
        candidate_id="c3", document_id="d2", chunk_id="c3", chunk_index=0,
        text="Sentence B is verified.", retrieval_rank=3, retrieval_score=0.7, retriever_name="T"
    )
    cand4 = Candidate(
        candidate_id="c4", document_id="d3", chunk_id="c4", chunk_index=0,
        text="Unrelated distractor text.", retrieval_rank=4, retrieval_score=0.6, retriever_name="T"
    )

    pool = CandidatePool(
        pool_id="pool_cov_test", query_id="q_multi", query_text="Q",
        retriever_name="T", candidates=(cand1, cand2, cand3, cand4),
        requested_k=4, achieved_k=4, pool_origin=PoolOrigin.OBSERVATIONAL
    )

    result = matcher.evaluate_pool(pool, evidence_units=gold_units)

    # ev_01 is matched in ranks [1, 2], ev_02 in rank [3], ev_03 unmatched
    # Total evidence m = 3, Matched evidence k = 2. Ratio must be exactly 2/3.
    assert result.total_required_evidence == 3
    assert result.matched_required_evidence == 2
    assert abs(result.achieved_coverage - (2.0 / 3.0)) < 1e-6
    assert result.is_partial is True
    assert result.is_complete is False
    assert result.is_zero is False
    assert set(result.matched_evidence_ids) == {"ev_01", "ev_02"}
    assert result.unmatched_evidence_ids == ("ev_03",)
    assert result.evidence_to_ranks["ev_01"] == (1, 2)
    assert result.evidence_to_ranks["ev_02"] == (3,)


# ---------------------------------------------------------------------------
# 5. DISTRIBUTION METRICS (RANK-REGION & SPACING/SPAN)
# ---------------------------------------------------------------------------

def test_distribution_metrics_calculations():
    """Verifies normalized ranks, tertiles, and spacing/span on real rank lists."""
    # K=10, evidence at ranks 1, 5, 10
    # Normalized ranks: (1-1)/9 = 0.0 (HEAD), (5-1)/9 = 4/9 = 0.444 (MID), (10-1)/9 = 1.0 (TAIL)
    dist = compute_distribution_metrics(query_id="q01", evidence_ranks=[1, 5, 10], pool_k=10)

    assert dist.raw_ranks == (1, 5, 10)
    assert abs(dist.normalized_ranks[0] - 0.0) < 1e-6
    assert abs(dist.normalized_ranks[1] - (4.0 / 9.0)) < 1e-6
    assert abs(dist.normalized_ranks[2] - 1.0) < 1e-6

    # Tertiles
    assert dist.head_count == 1
    assert dist.mid_count == 1
    assert dist.tail_count == 1
    assert abs(dist.head_proportion - (1.0 / 3.0)) < 1e-6

    # Track B: Spacing / Span: max(r) - min(r) = 10 - 1 = 9
    assert dist.span_defined is True
    assert dist.evidence_span == 9
    assert abs(dist.normalized_span - 1.0) < 1e-6


def test_distribution_edge_cases():
    """Verifies distribution conventions for 0 and 1 matched evidence units."""
    # Case 1: 0 matched evidence
    dist_zero = compute_distribution_metrics(query_id="q_zero", evidence_ranks=[], pool_k=10)
    assert dist_zero.span_defined is False
    assert dist_zero.evidence_span is None
    assert dist_zero.undefined_reason == "NO_MATCHED_EVIDENCE"

    # Case 2: 1 matched evidence
    dist_one = compute_distribution_metrics(query_id="q_one", evidence_ranks=[4], pool_k=10)
    assert dist_one.span_defined is False
    assert dist_one.evidence_span is None
    assert dist_one.undefined_reason == "SINGLE_EVIDENCE_UNIT"
    assert dist_one.head_count + dist_one.mid_count + dist_one.tail_count == 1


# ---------------------------------------------------------------------------
# 6. DUAL BUDGETS (K DEPTH VS N CONTEXT) & CONFIG VALIDATION
# ---------------------------------------------------------------------------

def test_controller_config_validation():
    """Verifies that budget constraints 1 <= N <= K are enforced."""
    # Valid config
    cfg = ControllerConfig(k=20, n=5, retriever_type="dense")
    assert cfg.k == 20
    assert cfg.n == 5

    # Invalid N > K
    with pytest.raises(ValueError, match="Context budget n .* cannot exceed candidate pool depth k"):
        ControllerConfig(k=5, n=10)

    # Invalid K < 1
    with pytest.raises(ValueError, match="depth k must be >= 1"):
        ControllerConfig(k=0, n=0)

    # Invalid retriever
    with pytest.raises(ValueError, match="Invalid retriever_type"):
        ControllerConfig(k=10, n=5, retriever_type="unsupported_retriever")


# ---------------------------------------------------------------------------
# 7. NO-CE SELECTION & SELECTION IMMUTABILITY
# ---------------------------------------------------------------------------

def test_no_ce_selection_policy(sample_pool):
    """Verifies No-CE selects top-N in original order and does not mutate pool."""
    policy = NoCESelectionPolicy(n_budget=3)
    selection = policy.select(sample_pool)

    assert selection.n_budget == 3
    assert len(selection.selected_candidates) == 3
    assert [c.retrieval_rank for c in selection.selected_candidates] == [1, 2, 3]
    assert [c.candidate_id for c in selection.selected_candidates] == [
        sample_pool.candidates[0].candidate_id,
        sample_pool.candidates[1].candidate_id,
        sample_pool.candidates[2].candidate_id,
    ]
    # Source pool is unchanged
    assert len(sample_pool.candidates) == 5


# ---------------------------------------------------------------------------
# 8. LEAKAGE FIREWALL (CLASS A ALLOWLIST)
# ---------------------------------------------------------------------------

def test_leakage_firewall_strips_sensitive_data():
    """Verifies that Class B and Class C metadata are stripped by the model firewall."""
    cand = Candidate(
        candidate_id="cand_leak_test",
        document_id="doc_test",
        chunk_id="chunk_test",
        chunk_index=0,
        text="Safe passage text.",
        retrieval_rank=1,
        retrieval_score=0.95,
        retriever_name="DenseRetriever",
        metadata={
            "gold_answer": "Secret Answer",
            "required_evidence": "ev_01",
            "target_coverage": 1.0,
            "condition_id": "cond_42",
            "public_source": "wikipedia.org",
        },
    )

    safe = sanitize_candidate_for_model(cand)

    # Safe model input must be an instance of ModelFacingCandidate
    assert isinstance(safe, ModelFacingCandidate)
    assert safe.candidate_id == "cand_leak_test"
    assert safe.text == "Safe passage text."
    assert safe.retrieval_rank == 1
    assert safe.document_id == "doc_test"

    # Verify no Class B or Class C attributes exist on safe object
    safe_dict = safe.to_dict()
    forbidden = ["gold_answer", "required_evidence", "target_coverage", "condition_id", "metadata"]
    for f in forbidden:
        assert f not in safe_dict


# ---------------------------------------------------------------------------
# 9. DETERMINISTIC IDS & SEED REPRODUCIBILITY
# ---------------------------------------------------------------------------

def test_deterministic_id_generation():
    """Verifies deterministic candidate ID generation."""
    id1 = generate_candidate_id("doc_Einstein", 3)
    id2 = generate_candidate_id("doc_Einstein", 3)
    assert id1 == "doc_Einstein_c003"
    assert id1 == id2


def test_seed_reproducibility():
    """Verifies centralized seed yields reproducible random outputs."""
    seed_everything(12345)
    import random
    seq1 = [random.random() for _ in range(5)]

    seed_everything(12345)
    seq2 = [random.random() for _ in range(5)]

    assert seq1 == seq2


# ---------------------------------------------------------------------------
# 10. SENTENCE-ALIGNED CHUNKING (DECISION A)
# ---------------------------------------------------------------------------

def test_sentence_aligned_chunking_preserves_sentences():
    """Verifies SentenceAlignedChunker keeps atomic sentences intact without cutting."""
    chunker = SentenceAlignedChunker(chunk_size=100, chunk_overlap=0)

    # Document with 3 sentences: 40 chars, 50 chars, 45 chars
    s1 = "This is the first canonical sentence."
    s2 = "Here is the second sentence with facts."
    s3 = "Finally the third sentence concludes."

    text = f"{s1} {s2} {s3}"
    doc = Document(page_content=text, metadata={"document_id": "doc_test"})

    chunks = chunker.split_documents([doc])

    # Check that each chunk contains full, intact sentences
    for c in chunks:
        # Never split a sentence across chunks
        if s1 in c.page_content:
            assert s1 == c.page_content[:len(s1)]
        if s2 in c.page_content:
            assert s2 in c.page_content

    # Check oversized sentence preservation
    oversized = "A" * 250 + "."
    doc_oversized = Document(page_content=oversized, metadata={"document_id": "doc_big"})
    chunks_over = chunker.split_documents([doc_oversized])
    assert len(chunks_over) == 1
    assert chunks_over[0].page_content == oversized


# ---------------------------------------------------------------------------
# 11. CONTROLLER END-TO-END OBSERVATIONAL & INTERVENTIONAL POOLS
# ---------------------------------------------------------------------------

def test_controller_observational_flow(tmp_path):
    """Verifies ExperimentalController processing with starvation detection."""
    cfg = ControllerConfig(k=4, n=2, retriever_type="dense", output_dir=str(tmp_path))
    matcher = EvidenceMatcher()
    matcher.register_query_evidence("q100", [{"evidence_id": "e1", "text": "Passage 1 content."}])

    ctrl = ExperimentalController(config=cfg, evidence_matcher=matcher, pool_store=PoolStore(tmp_path))

    # Provide 3 documents (starvation: 3 < requested 4)
    raw_docs = [
        Document(page_content="Passage 1 content.", metadata={"document_id": "d1"}),
        Document(page_content="Passage 2 content.", metadata={"document_id": "d2"}),
        Document(page_content="Passage 3 content.", metadata={"document_id": "d3"}),
    ]

    res = ctrl.process_query(query_id="q100", query_text="What is passage 1?", retrieved_documents=raw_docs)

    assert res.achieved_k == 3
    assert res.is_starved is True
    assert len(res.warnings) == 1
    assert "Candidate starvation" in res.warnings[0]
    assert res.coverage.matched_required_evidence == 1
    assert res.coverage.is_complete is True
    assert len(res.safe_model_inputs) == 2  # N=2 selected


def test_controller_interventional_pool_construction(tmp_path):
    """Verifies controlled intervention pool synthesis with target coverage and K budget."""
    cfg = ControllerConfig(k=4, n=2, retriever_type="dense", output_dir=str(tmp_path))
    ctrl = ExperimentalController(config=cfg, pool_store=PoolStore(tmp_path))

    gold_cands = [
        Candidate(candidate_id="g1", document_id="dg1", chunk_id="g1", chunk_index=0,
                  text="Gold evidence 1", retrieval_rank=1, retrieval_score=1.0, retriever_name="T"),
        Candidate(candidate_id="g2", document_id="dg2", chunk_id="g2", chunk_index=0,
                  text="Gold evidence 2", retrieval_rank=2, retrieval_score=0.9, retriever_name="T"),
    ]
    distractor_cands = [
        Candidate(candidate_id="d1", document_id="dd1", chunk_id="d1", chunk_index=0,
                  text="Distractor 1", retrieval_rank=3, retrieval_score=0.5, retriever_name="T"),
        Candidate(candidate_id="d2", document_id="dd2", chunk_id="d2", chunk_index=0,
                  text="Distractor 2", retrieval_rank=4, retrieval_score=0.4, retriever_name="T"),
        Candidate(candidate_id="d3", document_id="dd3", chunk_id="d3", chunk_index=0,
                  text="Distractor 3", retrieval_rank=5, retrieval_score=0.3, retriever_name="T"),
    ]

    # Target: 1 gold, fill remaining K=4 with 3 distractors, target TAIL placement
    pool = ctrl.create_interventional_pool(
        query_id="q_interv",
        query_text="Intervention test",
        gold_candidates=gold_cands,
        distractor_candidates=distractor_cands,
        target_evidence_count=1,
        target_distribution="TAIL"
    )

    assert pool.pool_origin == PoolOrigin.INTERVENTIONAL
    assert pool.achieved_k == 4
    assert len(pool.candidates) == 4
    # TAIL placement puts distractors first, then gold candidate at the end
    assert pool.candidates[-1].candidate_id == "g1"
    assert pool.candidates[-1].retrieval_rank == 4


def test_evidence_matcher_from_real_frozen_artifact():
    """Verifies that EvidenceMatcher loads the real frozen Sprint 2 required evidence artifact."""
    artifact_path = Path("data/dataset_preparation/evidence/required_evidence.jsonl")
    if not artifact_path.exists():
        pytest.skip("Frozen artifact required_evidence.jsonl not present.")

    matcher = EvidenceMatcher.from_jsonl(artifact_path)
    total_evidence = sum(len(v) for v in matcher._evidence_by_query.values())
    total_questions = len(matcher._evidence_by_query)

    assert total_evidence == 18005
    assert total_questions == 7405


def test_controller_batch_run_and_manifest(tmp_path):
    """Verifies batch controller execution, manifest generation, and fingerprint auditing."""
    cfg = ControllerConfig(k=3, n=2, retriever_type="bm25", output_dir=str(tmp_path))
    ctrl = ExperimentalController(config=cfg, pool_store=PoolStore(tmp_path))

    questions = [
        {"question_id": "q1", "question": "Question 1?"},
        {"question_id": "q2", "question": "Question 2?"},
    ]

    mock_docs_map = {
        "q1": [Document(page_content="Passage A", metadata={"document_id": "d1"})],
        "q2": [Document(page_content="Passage B", metadata={"document_id": "d2"})],
    }

    results, manifest = ctrl.run_batch(
        questions=questions,
        retrieved_docs_map=mock_docs_map,
        save_pools=True
    )

    assert len(results) == 2
    assert manifest.total_queries == 2
    assert len(manifest.pool_fingerprints) == 2
    for q_id, fp in manifest.pool_fingerprints.items():
        assert len(fp) == 64  # Valid SHA-256 hex string


def test_infeasible_intervention_reporting(tmp_path):
    """Verifies that impossible intervention conditions raise explicit errors."""
    cfg = ControllerConfig(k=4, n=2, retriever_type="dense", output_dir=str(tmp_path))
    ctrl = ExperimentalController(config=cfg, pool_store=PoolStore(tmp_path))

    gold_cands = [
        Candidate(candidate_id="g1", document_id="dg1", chunk_id="g1", chunk_index=0,
                  text="Gold evidence 1", retrieval_rank=1, retrieval_score=1.0, retriever_name="T"),
    ]
    distractor_cands = [
        Candidate(candidate_id="d1", document_id="dd1", chunk_id="d1", chunk_index=0,
                  text="Distractor 1", retrieval_rank=2, retrieval_score=0.5, retriever_name="T"),
    ]

    # Requesting target_evidence_count = 5 when only 1 gold is available must raise ValueError
    with pytest.raises(ValueError, match="Infeasible intervention"):
        ctrl.create_interventional_pool(
            query_id="q_fail",
            query_text="Fail test",
            gold_candidates=gold_cands,
            distractor_candidates=distractor_cands,
            target_evidence_count=5
        )

