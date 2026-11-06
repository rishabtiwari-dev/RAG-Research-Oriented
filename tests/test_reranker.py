"""Comprehensive test suite for Sprint 4.1: Cross-Encoder Reranker Interface.

Verifies all contracts:
1. Descending score ordering.
2. Correct association between scores and candidate IDs.
3. Stable tie-breaking using original retrieval rank and candidate ID.
4. Preservation of original ranks and separate reranked positions.
5. Empty-pool behavior.
6. Invalid questions and malformed candidates.
7. Score-count mismatch detection.
8. Non-finite score rejection (NaN and Inf).
9. Source-pool immutability.
10. Candidate membership preservation.
11. Source-pool ID and fingerprint preservation.
12. Lazy loading (no download at import/instantiation).
13. Actionable model-loading error handling.
14. Strict model-input allowlist (Class B/Class C anti-leakage).
15. Optional smoke test for real model (offline by default).
"""

import math
import os
from pathlib import Path
from typing import List, Tuple
import pytest

from src.exceptions import RerankerError, RerankerLoadError, RerankerScoringError
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.retrieval.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    RerankedCandidate,
    RerankResult,
    DEFAULT_CROSS_ENCODER_MODEL,
)


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_candidates():
    """Builds a sequence of 3 candidates with deterministic attributes."""
    return (
        Candidate(
            candidate_id="cand_01",
            document_id="doc_A",
            chunk_id="chunk_01",
            chunk_index=0,
            text="First passage discussing solar energy.",
            retrieval_rank=1,
            retrieval_score=0.95,
            retriever_name="DenseRetriever",
            metadata={"source": "corpus_A"},
        ),
        Candidate(
            candidate_id="cand_02",
            document_id="doc_B",
            chunk_id="chunk_02",
            chunk_index=0,
            text="Second passage detailing wind turbine technology.",
            retrieval_rank=2,
            retrieval_score=0.85,
            retriever_name="DenseRetriever",
            metadata={"source": "corpus_B"},
        ),
        Candidate(
            candidate_id="cand_03",
            document_id="doc_C",
            chunk_id="chunk_03",
            chunk_index=0,
            text="Third passage explaining hydroelectric power plants.",
            retrieval_rank=3,
            retrieval_score=0.75,
            retriever_name="DenseRetriever",
            metadata={"source": "corpus_C"},
        ),
    )


@pytest.fixture
def sample_pool(sample_candidates):
    """Builds a valid immutable CandidatePool."""
    return CandidatePool(
        pool_id="pool_renewable_energy_k3",
        query_id="q_energy",
        query_text="How do wind turbines generate electricity?",
        retriever_name="DenseRetriever",
        candidates=sample_candidates,
        requested_k=3,
        achieved_k=3,
        pool_origin=PoolOrigin.OBSERVATIONAL,
        dataset_version="HotpotQA_dev_distractor_s2.12",
        seed=42,
    )


# ---------------------------------------------------------------------------
# 1. DESCENDING SCORE ORDERING
# ---------------------------------------------------------------------------

def test_descending_score_ordering(sample_pool):
    """Verifies that candidates are sorted in descending order of cross-encoder score."""
    # Assign highest score to cand_02 (0.9), mid to cand_03 (0.6), lowest to cand_01 (0.1)
    score_map = {
        "First passage discussing solar energy.": 0.1,
        "Second passage detailing wind turbine technology.": 0.9,
        "Third passage explaining hydroelectric power plants.": 0.6,
    }
    fake_scorer = lambda pairs: [score_map[p[1]] for p in pairs]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(sample_pool)

    assert isinstance(result, RerankResult)
    assert result.status == "SUCCESS"
    assert result.candidate_count == 3

    # Expected order: cand_02 (0.9), cand_03 (0.6), cand_01 (0.1)
    assert result.get_candidate_ids() == ["cand_02", "cand_03", "cand_01"]
    assert result.get_scores() == [0.9, 0.6, 0.1]
    assert result.get_reranked_ranks() == [1, 2, 3]


# ---------------------------------------------------------------------------
# 2. SCORE & CANDIDATE ASSOCIATION
# ---------------------------------------------------------------------------

def test_score_association_with_candidate_ids(sample_pool):
    """Verifies that scores and candidate IDs map 1-to-1 without transposition."""
    score_map = {
        "First passage discussing solar energy.": 0.45,
        "Second passage detailing wind turbine technology.": 0.85,
        "Third passage explaining hydroelectric power plants.": 0.15,
    }
    fake_scorer = lambda pairs: [score_map[p[1]] for p in pairs]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(sample_pool)

    # Check that each RerankedCandidate holds its exact score and original attributes
    c_map = {c.candidate_id: c for c in result.reranked_candidates}
    assert c_map["cand_01"].reranker_score == 0.45
    assert c_map["cand_02"].reranker_score == 0.85
    assert c_map["cand_03"].reranker_score == 0.15
    assert c_map["cand_01"].original_score == 0.95
    assert c_map["cand_02"].original_score == 0.85
    assert c_map["cand_03"].original_score == 0.75


# ---------------------------------------------------------------------------
# 3. STABLE TIE-BREAKING
# ---------------------------------------------------------------------------

def test_stable_tie_breaking(sample_pool):
    """Verifies deterministic tie-breaking: lower original rank wins, then candidate ID."""
    # cand_01 (orig_rank 1) and cand_02 (orig_rank 2) both receive identical score 0.8
    # cand_03 receives 0.4
    score_map = {
        "First passage discussing solar energy.": 0.8,
        "Second passage detailing wind turbine technology.": 0.8,
        "Third passage explaining hydroelectric power plants.": 0.4,
    }
    fake_scorer = lambda pairs: [score_map[p[1]] for p in pairs]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(sample_pool)

    # cand_01 has original rank 1, cand_02 has original rank 2
    # Tie-breaker must place cand_01 before cand_02
    assert result.get_candidate_ids() == ["cand_01", "cand_02", "cand_03"]
    assert result.get_scores() == [0.8, 0.8, 0.4]
    assert result.diagnostics.get("tie_count") == 1


def test_alphabetical_tie_breaking_fallback():
    """Verifies tertiary tie-breaker falls back to alphabetical candidate_id."""
    c_beta = Candidate(
        candidate_id="cand_b", document_id="doc1", chunk_id="chunk1", chunk_index=0,
        text="Text B", retrieval_rank=1, retrieval_score=0.9, retriever_name="T"
    )
    c_alpha = Candidate(
        candidate_id="cand_a", document_id="doc2", chunk_id="chunk2", chunk_index=0,
        text="Text A", retrieval_rank=1, retrieval_score=0.9, retriever_name="T"
    )
    pool = CandidatePool(
        pool_id="pool_tie_test", query_id="q_tie", query_text="Query",
        retriever_name="T", candidates=(c_beta, c_alpha),
        requested_k=2, achieved_k=2, pool_origin=PoolOrigin.OBSERVATIONAL
    )

    # Identical score 0.5 for both
    fake_scorer = lambda pairs: [0.5, 0.5]
    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(pool)

    # Alphabetical order: cand_a before cand_b
    assert result.get_candidate_ids() == ["cand_a", "cand_b"]


# ---------------------------------------------------------------------------
# 4. PRESERVATION OF ORIGINAL RANKS & SEPARATE POSITIONS
# ---------------------------------------------------------------------------

def test_preservation_of_original_ranks(sample_pool):
    """Verifies original ranks are preserved intact and new reranked positions recorded."""
    # Reverse the order: cand_03 gets 0.9, cand_02 gets 0.5, cand_01 gets 0.1
    fake_scorer = lambda pairs: [0.1, 0.5, 0.9]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(sample_pool)

    top_cand = result.reranked_candidates[0]
    assert top_cand.candidate_id == "cand_03"
    assert top_cand.original_rank == 3       # Preserved original rank
    assert top_cand.reranked_rank == 1       # New position

    last_cand = result.reranked_candidates[2]
    assert last_cand.candidate_id == "cand_01"
    assert last_cand.original_rank == 1      # Preserved original rank
    assert last_cand.reranked_rank == 3      # New position


# ---------------------------------------------------------------------------
# 5. EMPTY POOL BEHAVIOR
# ---------------------------------------------------------------------------

def test_empty_pool_behavior():
    """Verifies that empty candidate pools return an explicit empty RerankResult."""
    empty_pool = CandidatePool(
        pool_id="pool_empty", query_id="q_empty", query_text="Empty query",
        retriever_name="DenseRetriever", candidates=(),
        requested_k=5, achieved_k=0, pool_origin=PoolOrigin.OBSERVATIONAL
    )

    called = False
    def fake_scorer(pairs):
        nonlocal called
        called = True
        return []

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(empty_pool)

    assert result.candidate_count == 0
    assert result.reranked_candidates == ()
    assert result.status == "EMPTY_POOL"
    assert result.source_pool_id == "pool_empty"
    assert result.source_pool_hash == empty_pool.content_hash
    assert called is False  # Scorer should not even be called for empty pool


# ---------------------------------------------------------------------------
# 6. INVALID QUESTIONS & MALFORMED INPUTS
# ---------------------------------------------------------------------------

def test_invalid_query_and_malformed_inputs(sample_pool):
    """Verifies that invalid queries or malformed objects raise helpful errors."""
    reranker = CrossEncoderReranker(scorer=lambda p: [0.5])

    # 1. Empty query text in score_pair / score_batch
    with pytest.raises(ValueError, match="Query string cannot be empty"):
        reranker.score_batch("", ["Some passage"])

    with pytest.raises(ValueError, match="Query string cannot be empty"):
        reranker.score_batch("   ", ["Some passage"])

    # 2. Non-CandidatePool passed to rerank_pool
    with pytest.raises(TypeError, match="Expected CandidatePool"):
        reranker.rerank_pool("not_a_pool")  # type: ignore

    # 3. Invalid model_name in constructor
    with pytest.raises(ValueError, match="model_name must be a non-empty string"):
        CrossEncoderReranker(model_name="")

    # 4. Invalid batch_size
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        CrossEncoderReranker(batch_size=0)


# ---------------------------------------------------------------------------
# 7. SCORE-COUNT MISMATCH DETECTION
# ---------------------------------------------------------------------------

def test_score_count_mismatch(sample_pool):
    """Verifies that score count mismatch with candidate count raises RerankerScoringError."""
    # Model returns 2 scores for 3 candidates
    fake_scorer = lambda pairs: [0.5, 0.8]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    with pytest.raises(RerankerScoringError, match="Score count mismatch"):
        reranker.rerank_pool(sample_pool)


# ---------------------------------------------------------------------------
# 8. NON-FINITE SCORE REJECTION (NaN & INF)
# ---------------------------------------------------------------------------

def test_nan_score_rejection(sample_pool):
    """Verifies that NaN scores from a model are caught and rejected."""
    fake_scorer = lambda pairs: [0.5, float("nan"), 0.8]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    with pytest.raises(RerankerScoringError, match="non-finite score"):
        reranker.rerank_pool(sample_pool)


def test_inf_score_rejection(sample_pool):
    """Verifies that Infinite scores from a model are caught and rejected."""
    fake_scorer = lambda pairs: [float("inf"), 0.5, 0.2]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    with pytest.raises(RerankerScoringError, match="non-finite score"):
        reranker.rerank_pool(sample_pool)


# ---------------------------------------------------------------------------
# 9. SOURCE-POOL IMMUTABILITY
# ---------------------------------------------------------------------------

def test_source_pool_immutability(sample_pool):
    """Verifies that reranking does not mutate the source CandidatePool."""
    original_cands = sample_pool.candidates
    original_hash = sample_pool.content_hash
    original_meta = dict(sample_pool.metadata)

    fake_scorer = lambda pairs: [0.1, 0.9, 0.5]
    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(sample_pool)

    # Source pool must be completely untouched
    assert sample_pool.candidates is original_cands
    assert sample_pool.content_hash == original_hash
    assert dict(sample_pool.metadata) == original_meta
    assert len(sample_pool.candidates) == 3
    assert sample_pool.candidates[0].retrieval_rank == 1


# ---------------------------------------------------------------------------
# 10. CANDIDATE MEMBERSHIP PRESERVATION
# ---------------------------------------------------------------------------

def test_candidate_membership_preservation(sample_pool):
    """Verifies that all candidates are preserved without additions or omissions."""
    fake_scorer = lambda pairs: [0.2, 0.3, 0.1]
    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(sample_pool)

    source_ids = {c.candidate_id for c in sample_pool.candidates}
    reranked_ids = set(result.get_candidate_ids())

    assert source_ids == reranked_ids
    assert len(result.reranked_candidates) == len(sample_pool.candidates)


# ---------------------------------------------------------------------------
# 11. SOURCE-POOL ID & FINGERPRINT PRESERVATION
# ---------------------------------------------------------------------------

def test_source_pool_provenance_preservation(sample_pool):
    """Verifies source pool ID and SHA-256 fingerprint are preserved in RerankResult."""
    fake_scorer = lambda pairs: [0.5, 0.6, 0.7]
    reranker = CrossEncoderReranker(scorer=fake_scorer)
    result = reranker.rerank_pool(sample_pool)

    assert result.source_pool_id == sample_pool.pool_id
    assert result.source_pool_hash == sample_pool.content_hash
    assert result.query_id == sample_pool.query_id
    assert result.diagnostics.get("source_pool_fingerprint") == sample_pool.content_hash


# ---------------------------------------------------------------------------
# 12. LAZY LOADING (NO DOWNLOAD AT IMPORT / INSTANTIATION)
# ---------------------------------------------------------------------------

def test_lazy_loading():
    """Verifies that instantiating CrossEncoderReranker does not trigger model loading."""
    # Pass a non-existent model name; if it loads eagerly, it would crash immediately
    reranker = CrossEncoderReranker(model_name="non_existent_model_id_for_lazy_test")

    # Model is None upon instantiation
    assert reranker._model is None


# ---------------------------------------------------------------------------
# 13. ACTIONABLE MODEL-LOADING ERROR HANDLING
# ---------------------------------------------------------------------------

def test_actionable_model_loading_error():
    """Verifies that load_model surfaces an explicit RerankerLoadError when model cannot load."""
    reranker = CrossEncoderReranker(model_name="non_existent_unreachable_model_path_12345")

    with pytest.raises(RerankerLoadError, match="Failed to load cross-encoder model"):
        reranker.load_model()


# ---------------------------------------------------------------------------
# 14. STRICT MODEL-INPUT ALLOWLIST (ANTI-LEAKAGE)
# ---------------------------------------------------------------------------

def test_strict_model_input_allowlist_anti_leakage():
    """Verifies that gold annotations and controller conditions never reach the model scorer."""
    cand_with_secrets = Candidate(
        candidate_id="cand_secret",
        document_id="doc_secret",
        chunk_id="chunk_secret",
        chunk_index=0,
        text="Public text about physics.",
        retrieval_rank=1,
        retrieval_score=0.9,
        retriever_name="DenseRetriever",
        metadata={
            "gold_answer": "TopSecretAnswer",
            "required_evidence": "ev_01",
            "target_coverage": 1.0,
            "condition_id": "cond_interventional_42",
            "supporting_fact": True,
        },
    )
    pool = CandidatePool(
        pool_id="pool_secret_test", query_id="q_secret", query_text="What is physics?",
        retriever_name="T", candidates=(cand_with_secrets,),
        requested_k=1, achieved_k=1, pool_origin=PoolOrigin.OBSERVATIONAL
    )

    captured_pairs: List[Tuple[str, str]] = []
    def spy_scorer(pairs):
        captured_pairs.extend(pairs)
        return [0.75]

    reranker = CrossEncoderReranker(scorer=spy_scorer)
    result = reranker.rerank_pool(pool)

    assert len(captured_pairs) == 1
    query, passage = captured_pairs[0]

    assert query == "What is physics?"
    assert passage == "Public text about physics."

    # Verify that NONE of the forbidden secrets are in the scored passage string
    forbidden_terms = ["TopSecretAnswer", "ev_01", "target_coverage", "cond_interventional_42", "supporting_fact"]
    for term in forbidden_terms:
        assert term not in passage
        assert term not in query


# ---------------------------------------------------------------------------
# 15. OPTIONAL SMOKE TEST FOR REAL MODEL (OFFLINE BY DEFAULT)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not os.getenv("RUN_REAL_RERANKER_TEST"),
    reason="Optional real model smoke test skipped by default. Set RUN_REAL_RERANKER_TEST=1 to execute."
)
def test_real_model_smoke_test(sample_pool):
    """Optional smoke test executing real cross-encoder weights."""
    reranker = CrossEncoderReranker(model_name=DEFAULT_CROSS_ENCODER_MODEL)
    result = reranker.rerank_pool(sample_pool)

    assert result.status == "SUCCESS"
    assert result.candidate_count == 3
    for s in result.get_scores():
        assert isinstance(s, float)
        assert not math.isnan(s)
        assert not math.isinf(s)
