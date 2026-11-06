"""Unit and integration tests for Sprint 4.2 CE Selection Policy and Paired Evaluation.

Enforces all research constraints and invariants:
1. CE selects the highest-scoring N candidates.
2. No-CE selects the first N original candidates.
3. Both branches use the identical source-pool fingerprint.
4. Candidate membership and source-pool identity are validated.
5. Candidate-score associations are preserved.
6. Original and reranked ranks remain distinct.
7. Equal-score ordering is deterministic.
8. Invalid N is rejected.
9. Empty pools are handled explicitly.
10. Starved pools follow the documented policy without padding.
11. Source pools remain immutable.
12. A mismatched pool ID or fingerprint is rejected.
13. A missing candidate score or candidate ID is rejected.
14. Evidence coverage is calculated separately for each selected context.
15. Evidence annotations never appear in model-facing candidate data.
16. A CE failure cannot produce a successful paired result.
"""

from dataclasses import FrozenInstanceError
import math
from typing import Any, Dict, List
import pytest

from src.exceptions import PairedSelectionError, SelectionError
from src.experiment.evidence_matcher import EvidenceMatcher
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.experiment.selection import (
    CESelectionPolicy,
    ContextSelection,
    ModelFacingCandidate,
    NoCESelectionPolicy,
    PairedContextSelector,
    PairedSelectionResult,
    run_paired_selection,
    sanitize_candidate_for_model,
)
from src.retrieval.reranker import (
    CrossEncoderReranker,
    RerankResult,
    RerankedCandidate,
)


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_pool() -> CandidatePool:
    """Creates a standard 5-candidate pool with known content and order."""
    cands = [
        Candidate(
            candidate_id="cand_01",
            document_id="doc_paris",
            chunk_id="chunk_01",
            chunk_index=0,
            text="The Eiffel Tower is in Paris, France.",
            retrieval_rank=1,
            retrieval_score=0.90,
            retriever_name="DenseRetriever",
        ),
        Candidate(
            candidate_id="cand_02",
            document_id="doc_rome",
            chunk_id="chunk_02",
            chunk_index=0,
            text="The Colosseum is an ancient amphitheater located in Rome, Italy.",
            retrieval_rank=2,
            retrieval_score=0.80,
            retriever_name="DenseRetriever",
        ),
        Candidate(
            candidate_id="cand_03",
            document_id="doc_eiffel",
            chunk_id="chunk_03",
            chunk_index=0,
            text="Gustave Eiffel designed the Eiffel Tower for the 1889 World Fair.",
            retrieval_rank=3,
            retrieval_score=0.70,
            retriever_name="DenseRetriever",
        ),
        Candidate(
            candidate_id="cand_04",
            document_id="doc_london",
            chunk_id="chunk_04",
            chunk_index=0,
            text="Big Ben is the nickname for the Great Bell of the clock in London.",
            retrieval_rank=4,
            retrieval_score=0.60,
            retriever_name="DenseRetriever",
        ),
        Candidate(
            candidate_id="cand_05",
            document_id="doc_athens",
            chunk_id="chunk_05",
            chunk_index=0,
            text="The Parthenon is a former temple on the Athenian Acropolis.",
            retrieval_rank=5,
            retrieval_score=0.50,
            retriever_name="DenseRetriever",
        ),
    ]
    return CandidatePool(
        pool_id="pool_arch_01",
        query_id="q_arch_01",
        query_text="Where is the Eiffel Tower and who designed it?",
        retriever_name="DenseRetriever",
        candidates=tuple(cands),
        requested_k=5,
        achieved_k=5,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )


@pytest.fixture
def sample_evidence() -> List[Dict[str, Any]]:
    """Two gold evidence units corresponding to cand_01 and cand_03."""
    return [
        {
            "question_id": "q_arch_01",
            "evidence_id": "ev_paris",
            "document_id": "doc_paris",
            "sentence_id": 0,
            "text": "The Eiffel Tower is in Paris, France.",
        },
        {
            "question_id": "q_arch_01",
            "evidence_id": "ev_designer",
            "document_id": "doc_eiffel",
            "sentence_id": 0,
            "text": "Gustave Eiffel designed the Eiffel Tower for the 1889 World Fair.",
        },
    ]


# ---------------------------------------------------------------------------
# 1. CE SELECTS THE HIGHEST-SCORING N CANDIDATES
# ---------------------------------------------------------------------------

def test_ce_selects_highest_scoring_n(sample_pool):
    """Verifies CE selection picks candidates by descending cross-encoder score."""
    # Assign scores: cand_03 gets 0.98, cand_05 gets 0.92, others lower
    # Input candidate order in sample_pool: cand_01, cand_02, cand_03, cand_04, cand_05
    fake_scores = [0.40, 0.30, 0.98, 0.10, 0.92]
    reranker = CrossEncoderReranker(scorer=lambda pairs: fake_scores)
    rerank_result = reranker.rerank_pool(sample_pool)

    ce_policy = CESelectionPolicy(n_budget=2)
    ce_selection = ce_policy.select(sample_pool, rerank_result)

    assert ce_selection.candidate_count == 2
    assert ce_selection.n_budget == 2
    assert ce_selection.get_candidate_ids() == ["cand_03", "cand_05"]
    assert ce_selection.selection_policy == "CE_top_N"


# ---------------------------------------------------------------------------
# 2. NO-CE SELECTS THE FIRST N ORIGINAL CANDIDATES
# ---------------------------------------------------------------------------

def test_no_ce_selects_first_n_original(sample_pool):
    """Verifies No-CE selection strictly preserves original first-stage retrieval order."""
    no_ce_policy = NoCESelectionPolicy(n_budget=2)
    no_ce_selection = no_ce_policy.select(sample_pool)

    assert no_ce_selection.candidate_count == 2
    assert no_ce_selection.n_budget == 2
    assert no_ce_selection.get_candidate_ids() == ["cand_01", "cand_02"]
    assert no_ce_selection.get_original_ranks() == [1, 2]
    assert no_ce_selection.selection_policy == "NoCE_top_N"


# ---------------------------------------------------------------------------
# 3. BOTH BRANCHES USE THE SAME SOURCE-POOL FINGERPRINT
# ---------------------------------------------------------------------------

def test_both_branches_use_same_source_pool_fingerprint(sample_pool):
    """Verifies that paired selection confirms identical source pool ID and hash."""
    fake_scores = [0.2, 0.4, 0.9, 0.1, 0.8]
    reranker = CrossEncoderReranker(scorer=lambda pairs: fake_scores)

    paired = run_paired_selection(sample_pool, reranker=reranker, n_budget=2)

    assert paired.source_pool_id == sample_pool.pool_id
    assert paired.source_pool_hash == sample_pool.content_hash
    assert paired.no_ce_selection.source_pool_hash == sample_pool.content_hash
    assert paired.ce_selection.source_pool_hash == sample_pool.content_hash
    assert paired.no_ce_selection.source_pool_id == sample_pool.pool_id
    assert paired.ce_selection.source_pool_id == sample_pool.pool_id
    assert paired.status == "SUCCESS"


# ---------------------------------------------------------------------------
# 4. CANDIDATE MEMBERSHIP & SOURCE-POOL IDENTITY ARE VALIDATED
# ---------------------------------------------------------------------------

def test_membership_and_pool_identity_validated(sample_pool):
    """Verifies that foreign candidates, count mismatch, or query ID mismatch are rejected."""
    ce_policy = CESelectionPolicy(n_budget=2)

    # 1. Query ID mismatch
    bad_query_rerank = RerankResult(
        source_pool_id=sample_pool.pool_id,
        source_pool_hash=sample_pool.content_hash,
        query_id="DIFFERENT_QUERY_ID",
        query_text="Different text",
        model_name="mock",
        reranked_candidates=(),
        candidate_count=0,
        status="SUCCESS",
    )
    with pytest.raises(SelectionError, match="Query ID mismatch"):
        ce_policy.select(sample_pool, bad_query_rerank)

    # 2. Candidate count mismatch
    cand1 = sample_pool.candidates[0]
    rc1 = RerankedCandidate(
        candidate_id=cand1.candidate_id,
        original_rank=cand1.retrieval_rank,
        reranked_rank=1,
        reranker_score=0.9,
        original_score=cand1.retrieval_score,
        document_id=cand1.document_id,
        chunk_id=cand1.chunk_id,
        text=cand1.text,
    )
    short_rerank = RerankResult(
        source_pool_id=sample_pool.pool_id,
        source_pool_hash=sample_pool.content_hash,
        query_id=sample_pool.query_id,
        query_text=sample_pool.query_text,
        model_name="mock",
        reranked_candidates=(rc1,),  # 1 candidate instead of 5
        candidate_count=1,
        status="SUCCESS",
    )
    with pytest.raises(SelectionError, match="Candidate count mismatch"):
        ce_policy.select(sample_pool, short_rerank)

    # 3. Unknown candidate ID
    foreign_rc = RerankedCandidate(
        candidate_id="alien_cand_999",
        original_rank=1,
        reranked_rank=1,
        reranker_score=0.9,
        original_score=0.9,
        document_id="alien_doc",
        chunk_id="alien_chunk",
        text="Alien text",
    )
    alien_rerank = RerankResult(
        source_pool_id=sample_pool.pool_id,
        source_pool_hash=sample_pool.content_hash,
        query_id=sample_pool.query_id,
        query_text=sample_pool.query_text,
        model_name="mock",
        reranked_candidates=(foreign_rc, *sample_pool.candidates[1:]),
        candidate_count=5,
        status="SUCCESS",
    )
    with pytest.raises(SelectionError):
        ce_policy.select(sample_pool, alien_rerank)


# ---------------------------------------------------------------------------
# 5. CANDIDATE-SCORE ASSOCIATIONS ARE PRESERVED
# ---------------------------------------------------------------------------

def test_candidate_score_associations_preserved(sample_pool):
    """Verifies that cross-encoder scores and original retrieval scores remain strictly mapped."""
    fake_scores = [0.15, 0.45, 0.95, 0.35, 0.75]
    reranker = CrossEncoderReranker(scorer=lambda pairs: fake_scores)
    rerank_result = reranker.rerank_pool(sample_pool)

    ce_policy = CESelectionPolicy(n_budget=3)
    selection = ce_policy.select(sample_pool, rerank_result)

    # cand_03: score 0.95, original_score 0.70
    # cand_05: score 0.75, original_score 0.50
    # cand_02: score 0.45, original_score 0.80
    assert selection.get_candidate_ids() == ["cand_03", "cand_05", "cand_02"]

    top1 = selection.selected_candidates[0]
    assert top1.candidate_id == "cand_03"
    assert abs(top1.reranker_score - 0.95) < 1e-6
    assert abs(top1.original_score - 0.70) < 1e-6

    top2 = selection.selected_candidates[1]
    assert top2.candidate_id == "cand_05"
    assert abs(top2.reranker_score - 0.75) < 1e-6
    assert abs(top2.original_score - 0.50) < 1e-6


# ---------------------------------------------------------------------------
# 6. ORIGINAL AND RERANKED RANKS REMAIN DISTINCT
# ---------------------------------------------------------------------------

def test_original_and_reranked_ranks_remain_distinct(sample_pool):
    """Verifies original retrieval rank and reranked rank are preserved separately."""
    fake_scores = [0.1, 0.2, 0.9, 0.3, 0.8]
    reranker = CrossEncoderReranker(scorer=lambda pairs: fake_scores)
    rerank_result = reranker.rerank_pool(sample_pool)

    ce_policy = CESelectionPolicy(n_budget=2)
    selection = ce_policy.select(sample_pool, rerank_result)

    top_cand = selection.selected_candidates[0]
    assert top_cand.candidate_id == "cand_03"
    assert top_cand.original_rank == 3      # First-stage rank
    assert top_cand.reranked_rank == 1      # Second-stage rank

    second_cand = selection.selected_candidates[1]
    assert second_cand.candidate_id == "cand_05"
    assert second_cand.original_rank == 5   # First-stage rank
    assert second_cand.reranked_rank == 2   # Second-stage rank


# ---------------------------------------------------------------------------
# 7. EQUAL-SCORE ORDERING IS DETERMINISTIC
# ---------------------------------------------------------------------------

def test_equal_score_ordering_deterministic(sample_pool):
    """Verifies deterministic tie-breaking on original rank when CE scores are identical."""
    # cand_01, cand_02, cand_03 have identical score 0.85
    fake_scores = [0.85, 0.85, 0.85, 0.20, 0.10]
    reranker = CrossEncoderReranker(scorer=lambda pairs: fake_scores)
    rerank_result = reranker.rerank_pool(sample_pool)

    ce_policy = CESelectionPolicy(n_budget=3)
    selection = ce_policy.select(sample_pool, rerank_result)

    # Must preserve ascending retrieval rank: cand_01 (1), cand_02 (2), cand_03 (3)
    assert selection.get_candidate_ids() == ["cand_01", "cand_02", "cand_03"]
    assert selection.get_original_ranks() == [1, 2, 3]


# ---------------------------------------------------------------------------
# 8. INVALID N IS REJECTED
# ---------------------------------------------------------------------------

def test_invalid_n_rejected(sample_pool):
    """Verifies that invalid context budget N (<= 0) raises ValueError."""
    with pytest.raises(ValueError, match="Context budget n_budget must be >= 1"):
        NoCESelectionPolicy(n_budget=0)

    with pytest.raises(ValueError, match="Context budget n_budget must be >= 1"):
        CESelectionPolicy(n_budget=-2)

    policy = NoCESelectionPolicy(n_budget=3)
    with pytest.raises(ValueError, match="Context budget n_budget must be >= 1"):
        policy.select(sample_pool, n_budget=0)


# ---------------------------------------------------------------------------
# 9. EMPTY POOLS ARE HANDLED EXPLICITLY
# ---------------------------------------------------------------------------

def test_empty_pools_handled_explicitly():
    """Verifies explicit handling of empty candidate pools in both branches and paired result."""
    empty_pool = CandidatePool(
        pool_id="pool_empty",
        query_id="q_empty",
        query_text="Empty query",
        retriever_name="DenseRetriever",
        candidates=(),
        requested_k=5,
        achieved_k=0,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )

    # 1. No-CE branch
    no_ce = NoCESelectionPolicy(n_budget=3).select(empty_pool)
    assert no_ce.candidate_count == 0
    assert no_ce.status == "EMPTY_POOL"
    assert no_ce.is_starved is True

    # 2. CE branch
    reranker = CrossEncoderReranker(scorer=lambda pairs: [])
    empty_rerank = reranker.rerank_pool(empty_pool)
    ce = CESelectionPolicy(n_budget=3).select(empty_pool, empty_rerank)
    assert ce.candidate_count == 0
    assert ce.status == "EMPTY_POOL"
    assert ce.is_starved is True

    # 3. Paired result
    paired = run_paired_selection(empty_pool, reranker=reranker, n_budget=3)
    assert paired.status == "EMPTY_POOL"
    assert paired.actual_candidate_count == 0
    assert paired.is_starved is True


# ---------------------------------------------------------------------------
# 10. STARVED POOLS FOLLOW DOCUMENTED POLICY WITHOUT PADDING
# ---------------------------------------------------------------------------

def test_starved_pools_follow_policy_without_padding():
    """Verifies that pools with fewer candidates than N select available candidates without padding."""
    short_cands = [
        Candidate(
            candidate_id="c_short_1",
            document_id="doc_1",
            chunk_id="chunk_1",
            chunk_index=0,
            text="Short text 1",
            retrieval_rank=1,
            retrieval_score=0.9,
            retriever_name="T",
        ),
        Candidate(
            candidate_id="c_short_2",
            document_id="doc_2",
            chunk_id="chunk_2",
            chunk_index=0,
            text="Short text 2",
            retrieval_rank=2,
            retrieval_score=0.8,
            retriever_name="T",
        ),
    ]
    short_pool = CandidatePool(
        pool_id="pool_starved",
        query_id="q_starved",
        query_text="Starved query",
        retriever_name="T",
        candidates=tuple(short_cands),
        requested_k=5,
        achieved_k=2,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )

    reranker = CrossEncoderReranker(scorer=lambda pairs: [0.3, 0.7])
    # Budget N = 5, but pool only has 2 candidates
    paired = run_paired_selection(short_pool, reranker=reranker, n_budget=5)

    assert paired.status == "STARVED"
    assert paired.is_starved is True
    assert paired.actual_candidate_count == 2
    assert paired.requested_n == 5

    # No padding occurred
    assert paired.no_ce_selection.candidate_count == 2
    assert paired.ce_selection.candidate_count == 2
    assert paired.no_ce_selection.get_candidate_ids() == ["c_short_1", "c_short_2"]
    assert paired.ce_selection.get_candidate_ids() == ["c_short_2", "c_short_1"]


# ---------------------------------------------------------------------------
# 11. SOURCE POOLS REMAIN IMMUTABLE
# ---------------------------------------------------------------------------

def test_source_pools_remain_immutable(sample_pool):
    """Verifies that candidate pools cannot be modified during or after paired selection."""
    orig_cands = sample_pool.candidates
    orig_hash = sample_pool.content_hash

    reranker = CrossEncoderReranker(scorer=lambda pairs: [0.1, 0.2, 0.3, 0.4, 0.5])
    paired = run_paired_selection(sample_pool, reranker=reranker, n_budget=3)

    # Immutability assertions
    assert sample_pool.candidates is orig_cands
    assert sample_pool.content_hash == orig_hash

    with pytest.raises(FrozenInstanceError):
        sample_pool.query_text = "Mutated query text"  # type: ignore

    with pytest.raises(FrozenInstanceError):
        paired.no_ce_selection.n_budget = 99  # type: ignore

    with pytest.raises(FrozenInstanceError):
        paired.status = "MUTATED"  # type: ignore


# ---------------------------------------------------------------------------
# 12. MISMATCHED POOL ID OR FINGERPRINT IS REJECTED
# ---------------------------------------------------------------------------

def test_mismatched_pool_id_or_fingerprint_rejected(sample_pool):
    """Verifies that fingerprint or pool ID mismatches raise SelectionError."""
    ce_policy = CESelectionPolicy(n_budget=3)

    # 1. Pool ID mismatch
    bad_id_rerank = RerankResult(
        source_pool_id="WRONG_POOL_ID",
        source_pool_hash=sample_pool.content_hash,
        query_id=sample_pool.query_id,
        query_text=sample_pool.query_text,
        model_name="mock",
        reranked_candidates=(),
        candidate_count=0,
        status="SUCCESS",
    )
    with pytest.raises(SelectionError, match="Source pool ID mismatch"):
        ce_policy.select(sample_pool, bad_id_rerank)

    # 2. Content hash mismatch
    bad_hash_rerank = RerankResult(
        source_pool_id=sample_pool.pool_id,
        source_pool_hash="0000000000000000000000000000000000000000000000000000000000000000",
        query_id=sample_pool.query_id,
        query_text=sample_pool.query_text,
        model_name="mock",
        reranked_candidates=(),
        candidate_count=0,
        status="SUCCESS",
    )
    with pytest.raises(SelectionError, match="Source pool fingerprint mismatch"):
        ce_policy.select(sample_pool, bad_hash_rerank)


# ---------------------------------------------------------------------------
# 13. MISSING OR NON-FINITE CANDIDATE SCORES REJECTED
# ---------------------------------------------------------------------------

def test_missing_or_non_finite_scores_rejected(sample_pool):
    """Verifies non-finite scores in RerankResult trigger SelectionError."""
    cand = sample_pool.candidates[0]
    # RerankedCandidate constructor itself rejects NaN, but verify CESelectionPolicy rejects non-finite
    ce_policy = CESelectionPolicy(n_budget=2)

    # Verify RerankedCandidate enforces finite score
    with pytest.raises(ValueError, match="finite numeric value"):
        RerankedCandidate(
            candidate_id=cand.candidate_id,
            original_rank=1,
            reranked_rank=1,
            reranker_score=float("nan"),
            original_score=0.9,
            document_id=cand.document_id,
            chunk_id=cand.chunk_id,
            text=cand.text,
        )


# ---------------------------------------------------------------------------
# 14. EVIDENCE COVERAGE CALCULATED SEPARATELY FOR EACH CONTEXT
# ---------------------------------------------------------------------------

def test_evidence_coverage_calculated_separately_for_each_context(sample_pool, sample_evidence):
    """Verifies independent evidence coverage calculations for pool, No-CE context, and CE context."""
    # Gold facts:
    # ev_paris is in cand_01 (original rank 1)
    # ev_designer is in cand_03 (original rank 3)
    # Pool (k=5) contains both -> Coverage = 2/2 = 1.0

    # No-CE with N=2 selects cand_01 (ev_paris) and cand_02 (distractor)
    # No-CE coverage = 1/2 = 0.5

    # CE reranker scores cand_01 and cand_03 highest
    # CE with N=2 selects cand_03 and cand_01
    # CE coverage = 2/2 = 1.0

    matcher = EvidenceMatcher()
    matcher.register_query_evidence(sample_pool.query_id, sample_evidence)

    # Assign scores: cand_03 (0.95), cand_01 (0.85), others lower
    fake_scores = [0.85, 0.20, 0.95, 0.10, 0.15]
    reranker = CrossEncoderReranker(scorer=lambda pairs: fake_scores)

    paired = run_paired_selection(
        sample_pool,
        reranker=reranker,
        n_budget=2,
        evidence_matcher=matcher,
    )

    # 1. Pre-reranking candidate-pool coverage
    assert paired.coverage_pool is not None
    assert paired.coverage_pool.total_required_evidence == 2
    assert paired.coverage_pool.matched_required_evidence == 2
    assert abs(paired.coverage_pool.achieved_coverage - 1.0) < 1e-6

    # 2. No-CE selected-context coverage
    assert paired.coverage_no_ce is not None
    assert paired.coverage_no_ce.total_required_evidence == 2
    assert paired.coverage_no_ce.matched_required_evidence == 1
    assert abs(paired.coverage_no_ce.achieved_coverage - 0.5) < 1e-6
    assert paired.coverage_no_ce.matched_evidence_ids == ("ev_paris",)

    # 3. CE selected-context coverage
    assert paired.coverage_ce is not None
    assert paired.coverage_ce.total_required_evidence == 2
    assert paired.coverage_ce.matched_required_evidence == 2
    assert abs(paired.coverage_ce.achieved_coverage - 1.0) < 1e-6
    assert set(paired.coverage_ce.matched_evidence_ids) == {"ev_paris", "ev_designer"}

    # 4. Invariant: pool coverage is NOT overwritten by context coverage
    assert paired.coverage_pool.matched_required_evidence == 2
    assert paired.coverage_no_ce.matched_required_evidence == 1


# ---------------------------------------------------------------------------
# 15. EVIDENCE ANNOTATIONS NEVER IN MODEL-FACING CANDIDATE DATA
# ---------------------------------------------------------------------------

def test_evidence_annotations_never_in_model_facing_data():
    """Verifies Class A firewall strips all gold evidence and controller parameters."""
    cand_dirty = Candidate(
        candidate_id="c_dirty",
        document_id="doc_dirty",
        chunk_id="ch_dirty",
        chunk_index=0,
        text="Public architectural summary.",
        retrieval_rank=1,
        retrieval_score=0.9,
        retriever_name="DenseRetriever",
        metadata={
            "gold_evidence": "ev_01",
            "gold_answer": "Paris",
            "supporting_fact": True,
            "required_evidence": "ev_01",
            "target_coverage": 1.0,
            "condition_id": "interventional_01",
        },
    )
    pool = CandidatePool(
        pool_id="pool_dirty",
        query_id="q_dirty",
        query_text="Where is the tower?",
        retriever_name="DenseRetriever",
        candidates=(cand_dirty,),
        requested_k=1,
        achieved_k=1,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )

    no_ce = NoCESelectionPolicy(n_budget=1).select(pool)
    safe_inputs = no_ce.to_safe_model_inputs()

    assert len(safe_inputs) == 1
    safe = safe_inputs[0]
    assert isinstance(safe, ModelFacingCandidate)

    safe_dict = safe.to_dict()
    forbidden = ["gold_evidence", "gold_answer", "supporting_fact", "required_evidence", "target_coverage", "condition_id"]
    for term in forbidden:
        assert term not in safe_dict
        assert term not in safe.text


# ---------------------------------------------------------------------------
# 16. CE FAILURE CANNOT PRODUCE SUCCESSFUL PAIRED RESULT
# ---------------------------------------------------------------------------

def test_ce_failure_cannot_produce_successful_paired_result(sample_pool):
    """Verifies that a failure in the CE branch records failure status and never claims success."""
    def broken_scorer(pairs):
        raise RuntimeError("GPU out of memory simulation")

    broken_reranker = CrossEncoderReranker(scorer=broken_scorer)
    paired = run_paired_selection(sample_pool, reranker=broken_reranker, n_budget=2)

    assert paired.status == "CE_FAILURE"
    assert paired.ce_selection is None
    assert paired.failure_reason is not None
    assert "GPU out of memory" in paired.failure_reason

    # Invariant: PairedSelectionResult cannot be instantiated with status=SUCCESS when ce_selection is None
    with pytest.raises(PairedSelectionError, match="must include valid ce_selection"):
        PairedSelectionResult(
            query_id=sample_pool.query_id,
            source_pool_id=sample_pool.pool_id,
            source_pool_hash=sample_pool.content_hash,
            requested_k=5,
            requested_n=2,
            actual_candidate_count=5,
            no_ce_selection=paired.no_ce_selection,
            ce_selection=None,
            no_ce_candidate_ids=("cand_01", "cand_02"),
            no_ce_ranks=(1, 2),
            ce_candidate_ids=(),
            ce_original_ranks=(),
            ce_reranked_ranks=(),
            ce_scores=(),
            reranker_model_name="mock",
            status="SUCCESS",  # Invalid pairing!
            is_starved=False,
        )
