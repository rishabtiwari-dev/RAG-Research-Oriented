"""Unit and integration tests for Sprint 4.3 Generation and Evaluation Integration.

Enforces all research constraints and invariants:
1. Correct construction of generation inputs from each context selection.
2. Identical generation configuration across paired branches.
3. Gold-answer and evidence-label leakage prevention.
4. Preservation of source-pool identity and selected candidate order.
5. Correct Exact Match (EM) calculations.
6. Correct token-level F1 calculations.
7. Empty prediction and reference behavior.
8. Missing or malformed reference handling.
9. Provider error and timeout handling.
10. Failed generation invalidates the paired comparison.
11. Both branches use the same evaluator and normalization rules.
12. Incomplete pairs are not silently included in paired metrics.
13. Per-query records preserve provenance and configuration fingerprints.
14. Aggregation excludes invalid pairs and reports their counts.
"""

from typing import Any, Dict, List
import pytest

from src.exceptions import PairedSelectionError
from src.experiment.evidence_matcher import EvidenceMatcher
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.experiment.selection import (
    PairedSelectionResult,
    run_paired_selection,
)
from src.retrieval.reranker import CrossEncoderReranker
from src.generation.paired import (
    BranchID,
    GenerationConfig,
    GenerationResult,
    PairedGenerator,
    build_generation_prompt,
    format_evidence_passages,
)
from src.evaluation.answer_metrics import (
    compute_exact_match,
    compute_token_f1,
    evaluate_answer,
    normalize_answer,
)
from src.evaluation.paired_evaluator import (
    PairedEvaluationRecord,
    PairedEvaluationSummary,
    PairedEvaluator,
    aggregate_paired_records,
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
            text="The Eiffel Tower is located on the Champ de Mars in Paris.",
            retrieval_rank=1,
            retrieval_score=0.90,
            retriever_name="DenseRetriever",
        ),
        Candidate(
            candidate_id="cand_02",
            document_id="doc_rome",
            chunk_id="chunk_02",
            chunk_index=0,
            text="The Colosseum is an ancient amphitheatre in the centre of Rome.",
            retrieval_rank=2,
            retrieval_score=0.80,
            retriever_name="DenseRetriever",
        ),
        Candidate(
            candidate_id="cand_03",
            document_id="doc_eiffel",
            chunk_id="chunk_03",
            chunk_index=0,
            text="Gustave Eiffel designed the Eiffel Tower for the 1889 Exposition Universelle.",
            retrieval_rank=3,
            retrieval_score=0.70,
            retriever_name="DenseRetriever",
        ),
        Candidate(
            candidate_id="cand_04",
            document_id="doc_london",
            chunk_id="chunk_04",
            chunk_index=0,
            text="Big Ben is the nickname for the Great Bell of the clock tower in London.",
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
        query_text="Where is the Eiffel Tower located and who designed it?",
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
            "text": "The Eiffel Tower is located on the Champ de Mars in Paris.",
        },
        {
            "question_id": "q_arch_01",
            "evidence_id": "ev_designer",
            "document_id": "doc_eiffel",
            "sentence_id": 0,
            "text": "Gustave Eiffel designed the Eiffel Tower for the 1889 Exposition Universelle.",
        },
    ]


@pytest.fixture
def paired_selection(sample_pool, sample_evidence) -> PairedSelectionResult:
    """Precomputed PairedSelectionResult with N=2 and known scoring."""
    matcher = EvidenceMatcher()
    matcher.register_query_evidence(sample_pool.query_id, sample_evidence)

    # Scorer assigns cand_03 (0.95), cand_01 (0.85), others lower
    fake_scores = [0.85, 0.20, 0.95, 0.10, 0.15]
    reranker = CrossEncoderReranker(scorer=lambda pairs: fake_scores)

    return run_paired_selection(
        sample_pool,
        reranker=reranker,
        n_budget=2,
        evidence_matcher=matcher,
    )


# ---------------------------------------------------------------------------
# 1. CORRECT CONSTRUCTION OF GENERATION INPUTS
# ---------------------------------------------------------------------------

def test_generation_input_construction(paired_selection):
    """Verifies that generation prompt is correctly assembled in context order."""
    config = GenerationConfig(temperature=0.0, max_tokens=128)
    no_ce_prompt = build_generation_prompt("Where is the Eiffel Tower?", paired_selection.no_ce_selection, config)

    # Passages must appear in No-CE context order (cand_01, cand_02)
    assert "[Passage 1 (Doc: doc_paris)]" in no_ce_prompt
    assert "[Passage 2 (Doc: doc_rome)]" in no_ce_prompt
    assert "Where is the Eiffel Tower?" in no_ce_prompt
    assert config.system_prompt in no_ce_prompt

    # CE prompt has cand_03 then cand_01
    ce_prompt = build_generation_prompt("Where is the Eiffel Tower?", paired_selection.ce_selection, config)
    assert "[Passage 1 (Doc: doc_eiffel)]" in ce_prompt
    assert "[Passage 2 (Doc: doc_paris)]" in ce_prompt


# ---------------------------------------------------------------------------
# 2. IDENTICAL GENERATION CONFIGURATION ACROSS BRANCHES
# ---------------------------------------------------------------------------

def test_identical_generation_config_across_branches(paired_selection):
    """Verifies both branches execute under identical configuration fingerprint."""
    config = GenerationConfig(model_name="gemini-3.8-flash", temperature=0.0, max_tokens=128)
    generator = PairedGenerator(fake_generator=lambda prompt, cfg: "Paris, Gustave Eiffel")
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="Where is the tower?",
        gold_answers="Paris, Gustave Eiffel",
    )

    assert record.generation_config_fingerprint_no_ce == config.compute_fingerprint()
    assert record.generation_config_fingerprint_ce == config.compute_fingerprint()
    assert record.generation_config_fingerprint_no_ce == record.generation_config_fingerprint_ce


# ---------------------------------------------------------------------------
# 3. GOLD-ANSWER & EVIDENCE-LABEL LEAKAGE PREVENTION
# ---------------------------------------------------------------------------

def test_leakage_prevention_in_prompts():
    """Verifies that gold annotations and controller conditions never enter prompts."""
    cand = Candidate(
        candidate_id="c_leak",
        document_id="doc_leak",
        chunk_id="ch_leak",
        chunk_index=0,
        text="Public safe text about biology.",
        retrieval_rank=1,
        retrieval_score=0.9,
        retriever_name="T",
        metadata={
            "gold_answer": "TopSecretAnswer",
            "gold_evidence": "ev_secret",
            "supporting_fact": True,
            "required_evidence": "ev_secret",
            "target_coverage": 1.0,
            "condition_id": "interventional_01",
        },
    )
    pool = CandidatePool(
        pool_id="p_leak",
        query_id="q_leak",
        query_text="Question?",
        retriever_name="T",
        candidates=(cand,),
        requested_k=1,
        achieved_k=1,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )
    reranker = CrossEncoderReranker(scorer=lambda p: [0.9])
    paired = run_paired_selection(pool, reranker=reranker, n_budget=1)

    config = GenerationConfig()
    prompt = build_generation_prompt("Question?", paired.ce_selection, config)

    forbidden = ["TopSecretAnswer", "ev_secret", "supporting_fact", "target_coverage", "interventional_01"]
    for term in forbidden:
        assert term not in prompt


# ---------------------------------------------------------------------------
# 4. PRESERVATION OF SOURCE-POOL IDENTITY AND CANDIDATE ORDER
# ---------------------------------------------------------------------------

def test_preservation_of_source_pool_and_order(paired_selection):
    """Verifies that GenerationResult preserves source pool provenance and candidate IDs."""
    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=lambda prompt, cfg: "Paris")

    res_no_ce = generator.generate_branch(
        query="Where?",
        selection=paired_selection.no_ce_selection,
        config=config,
        branch_id=BranchID.NO_CE,
    )
    assert res_no_ce.source_pool_id == paired_selection.source_pool_id
    assert res_no_ce.source_pool_hash == paired_selection.source_pool_hash
    assert res_no_ce.selected_candidate_ids == ("cand_01", "cand_02")

    res_ce = generator.generate_branch(
        query="Where?",
        selection=paired_selection.ce_selection,
        config=config,
        branch_id=BranchID.CE,
    )
    assert res_ce.source_pool_id == paired_selection.source_pool_id
    assert res_ce.source_pool_hash == paired_selection.source_pool_hash
    assert res_ce.selected_candidate_ids == ("cand_03", "cand_01")


# ---------------------------------------------------------------------------
# 5. EXACT MATCH CALCULATIONS
# ---------------------------------------------------------------------------

def test_exact_match_calculations():
    """Verifies Exact Match normalization and binary score assignment."""
    assert compute_exact_match("Paris", "Paris") == 1.0
    assert compute_exact_match("paris", "PARIS") == 1.0
    assert compute_exact_match("Paris.", "Paris") == 1.0
    assert compute_exact_match("The Eiffel Tower", "Eiffel Tower") == 1.0
    assert compute_exact_match("an amphitheatre", "amphitheatre") == 1.0
    assert compute_exact_match("Rome", "Paris") == 0.0


# ---------------------------------------------------------------------------
# 6. TOKEN-LEVEL F1 CALCULATIONS
# ---------------------------------------------------------------------------

def test_token_f1_calculations():
    """Verifies token-level F1, precision, and recall using multiset token overlap."""
    f1, prec, rec = compute_token_f1("Gustave Eiffel", "Gustave Eiffel")
    assert f1 == 1.0 and prec == 1.0 and rec == 1.0

    # Prediction: "Gustave Eiffel designed it" (3 non-article words)
    # Ground truth: "Gustave Eiffel" (2 words)
    # Common: "gustave", "eiffel" (2 words)
    # Precision = 2/4 = 0.5; Recall = 2/2 = 1.0; F1 = 2 * (0.5 * 1.0) / 1.5 = 2/3 ≈ 0.6667
    f1, prec, rec = compute_token_f1("Gustave Eiffel designed it", "Gustave Eiffel")
    assert abs(f1 - (2 / 3)) < 1e-4
    assert abs(prec - 0.5) < 1e-4
    assert abs(rec - 1.0) < 1e-4

    # Disjoint tokens
    f1, prec, rec = compute_token_f1("Rome Italy", "Paris France")
    assert f1 == 0.0 and prec == 0.0 and rec == 0.0


# ---------------------------------------------------------------------------
# 7. EMPTY PREDICTION AND REFERENCE BEHAVIOR
# ---------------------------------------------------------------------------

def test_empty_prediction_and_reference_behavior():
    """Verifies edge case behavior when predictions or references are empty strings."""
    assert compute_exact_match("", "") == 1.0
    assert compute_token_f1("", "") == (1.0, 1.0, 1.0)

    assert compute_exact_match("Paris", "") == 0.0
    assert compute_exact_match("", "Paris") == 0.0

    res_empty_pred = evaluate_answer("", "Paris")
    assert res_empty_pred.exact_match == 0.0
    assert res_empty_pred.token_f1 == 0.0
    assert res_empty_pred.is_valid is True


# ---------------------------------------------------------------------------
# 8. MISSING OR MALFORMED REFERENCE HANDLING
# ---------------------------------------------------------------------------

def test_missing_or_malformed_reference_handling(paired_selection):
    """Verifies missing reference handling flags invalid records without crashing."""
    eval_res = evaluate_answer("Paris", "")
    assert eval_res.is_valid is False
    assert eval_res.warning == "MISSING_OR_EMPTY_REFERENCE"

    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=lambda prompt, cfg: "Paris")
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="Where?",
        gold_answers="",  # Missing reference
    )
    assert record.is_valid_pair is False
    assert record.status == "MISSING_REFERENCE"
    assert record.delta_em is None
    assert record.delta_f1 is None


# ---------------------------------------------------------------------------
# 9. PROVIDER ERROR HANDLING
# ---------------------------------------------------------------------------

def test_provider_error_handling(paired_selection):
    """Verifies provider exceptions are caught and recorded as GENERATOR_ERROR."""
    def error_generator(prompt, cfg):
        raise RuntimeError("Simulated API rate limit error 429")

    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=error_generator)

    res = generator.generate_branch(
        query="Where?",
        selection=paired_selection.no_ce_selection,
        config=config,
        branch_id=BranchID.NO_CE,
    )
    assert res.status == "GENERATOR_ERROR"
    assert "Simulated API rate limit error" in (res.error_message or "")


# ---------------------------------------------------------------------------
# 10. FAILED GENERATION INVALIDATES PAIRED COMPARISON
# ---------------------------------------------------------------------------

def test_failed_generation_invalidates_paired_comparison(paired_selection):
    """Verifies that an error in generation produces is_valid_pair=False."""
    def error_generator(prompt, cfg):
        raise RuntimeError("Simulated network timeout")

    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=error_generator)
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="Where?",
        gold_answers="Paris",
    )
    assert record.is_valid_pair is False
    assert record.status == "GENERATION_ERROR"
    assert record.delta_em is None
    assert record.delta_f1 is None
    assert record.failure_reason is not None


# ---------------------------------------------------------------------------
# 11. BOTH BRANCHES USE SAME EVALUATOR AND NORMALIZATION
# ---------------------------------------------------------------------------

def test_both_branches_use_same_evaluator_and_normalization(paired_selection):
    """Verifies identical normalization rules applied to both No-CE and CE answers."""
    # Branch answers differing only by punctuation, articles, and capitalization
    def branch_specific_generator(prompt, cfg):
        if "doc_eiffel" in prompt:
            return "gustave eiffel."  # CE branch
        return "The Gustave Eiffel"   # No-CE branch

    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=branch_specific_generator)
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="Who designed it?",
        gold_answers="Gustave Eiffel",
    )
    assert record.is_valid_pair is True
    assert record.no_ce_em == 1.0
    assert record.ce_em == 1.0
    assert record.delta_em == 0.0
    assert record.delta_f1 == 0.0


# ---------------------------------------------------------------------------
# 12. INCOMPLETE PAIRS ARE EXCLUDED FROM PAIRED METRICS
# ---------------------------------------------------------------------------

def test_incomplete_pairs_excluded_from_paired_metrics(paired_selection):
    """Verifies that aggregation strictly excludes invalid pairs from mean calculations."""
    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=lambda prompt, cfg: "Paris")
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    # 1. Valid record (delta_em = 0.0)
    rec_valid = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="Where?",
        gold_answers="Paris",
    )

    # 2. Failed record
    rec_failed = PairedEvaluationRecord(
        query_id="q_failed",
        source_pool_id="pool_failed",
        source_pool_hash="hash_failed",
        retriever_name="Dense",
        requested_k=5,
        requested_n=2,
        actual_candidate_count=5,
        pool_origin="observational",
        coverage_pool=None,
        coverage_no_ce=None,
        coverage_ce=None,
        no_ce_candidate_ids=(),
        no_ce_original_ranks=(),
        ce_candidate_ids=(),
        ce_original_ranks=(),
        ce_reranked_ranks=(),
        ce_scores=(),
        reranker_model_name="mock",
        generation_config_fingerprint_no_ce="",
        generation_config_fingerprint_ce="",
        no_ce_generation=None,
        ce_generation=None,
        no_ce_answer="",
        ce_answer="",
        gold_answers=("Paris",),
        no_ce_em=None,
        no_ce_f1=None,
        ce_em=None,
        ce_f1=None,
        delta_em=None,
        delta_f1=None,
        is_valid_pair=False,
        status="CE_FAILURE",
        failure_reason="CE failed",
    )

    summary = aggregate_paired_records([rec_valid, rec_failed], is_synthetic=True)

    assert summary.total_records == 2
    assert summary.valid_pairs == 1
    assert summary.failed_pairs == 1
    assert summary.mean_delta_em == 0.0
    assert summary.is_synthetic is True


# ---------------------------------------------------------------------------
# 13. PER-QUERY RECORDS PRESERVE PROVENANCE AND FINGERPRINTS
# ---------------------------------------------------------------------------

def test_per_query_records_preserve_provenance(paired_selection):
    """Verifies that PairedEvaluationRecord retains complete provenance."""
    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=lambda prompt, cfg: "Paris")
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="Where?",
        gold_answers="Paris",
        retriever_name="DenseRetriever",
        pool_origin="observational",
    )

    assert record.source_pool_id == paired_selection.source_pool_id
    assert record.source_pool_hash == paired_selection.source_pool_hash
    assert record.no_ce_candidate_ids == ("cand_01", "cand_02")
    assert record.ce_candidate_ids == ("cand_03", "cand_01")
    assert record.coverage_pool == paired_selection.coverage_pool
    assert record.coverage_no_ce == paired_selection.coverage_no_ce
    assert record.coverage_ce == paired_selection.coverage_ce


# ---------------------------------------------------------------------------
# 14. AGGREGATION STRATIFIES BY PRE-RERANKING COVERAGE
# ---------------------------------------------------------------------------

def test_aggregation_stratifies_by_pre_reranking_coverage(paired_selection):
    """Verifies that aggregate_paired_records stratifies results by evidence coverage."""
    config = GenerationConfig()
    generator = PairedGenerator(fake_generator=lambda prompt, cfg: "Paris")
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    rec = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="Where?",
        gold_answers="Paris",
    )

    summary = aggregate_paired_records([rec], is_synthetic=True)
    assert summary.valid_pairs == 1
    # paired_selection has coverage 2/2
    assert "2/2" in summary.stratified_by_coverage
    strata = summary.stratified_by_coverage["2/2"]
    assert strata["count"] == 1
    assert strata["mean_delta_em"] == 0.0
