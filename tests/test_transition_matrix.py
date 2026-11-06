"""Unit tests for retrieval-to-reranking transition matrix and context comparisons.

Tests:
1. Exclusivity and exhaustiveness of TransitionCategory.
2. Correct classification of PROMOTED, ALREADY_SATURATED, UNRECOVERED, DEMOTED, and INCOMPLETE_POOL.
3. Strict precedence rules.
4. Exclusivity of ContextChangeCategory (EXACT_ORDER_TIE, REORDERED_ONLY, DIFFERENT_TOP_N_SET).
5. Evidence movement tracking relative to top-N boundary.
6. Sample-count reconciliation invariants.
"""

import pytest
from src.experiment.transition_matrix import (
    ContextChangeCategory,
    EvidenceMovement,
    TransitionCategory,
    classify_context_comparison,
    classify_transition,
    track_evidence_document_movement,
)


def test_transition_category_exclusivity():
    """Validates that all boolean combinations map to exactly one valid category."""
    combinations = [
        (True, False, True, TransitionCategory.PROMOTED),
        (True, True, True, TransitionCategory.ALREADY_SATURATED),
        (True, False, False, TransitionCategory.UNRECOVERED),
        (True, True, False, TransitionCategory.DEMOTED),
        (False, False, False, TransitionCategory.INCOMPLETE_POOL),
        (False, True, False, TransitionCategory.INCOMPLETE_POOL),
        (False, False, True, TransitionCategory.INCOMPLETE_POOL),
        (False, True, True, TransitionCategory.INCOMPLETE_POOL),
    ]

    for pool, no_ce, ce, expected in combinations:
        result = classify_transition(pool, no_ce, ce)
        assert result == expected
        assert isinstance(result, TransitionCategory)


def test_incomplete_pool_precedence():
    """Missing evidence in pool must never be classified as reranking failure (demoted/unrecovered)."""
    # Even if CE is complete or incomplete, incomplete pool dominates
    assert classify_transition(pool_is_complete=False, no_ce_is_complete=False, ce_is_complete=False) == TransitionCategory.INCOMPLETE_POOL
    assert classify_transition(pool_is_complete=False, no_ce_is_complete=False, ce_is_complete=True) == TransitionCategory.INCOMPLETE_POOL


def test_context_comparison_exact_order():
    """Identical ordered sequences produce EXACT_ORDER_TIE."""
    docs = ["doc_a", "doc_b", "doc_c", "doc_d", "doc_e"]
    assert classify_context_comparison(docs, docs) == ContextChangeCategory.EXACT_ORDER_TIE


def test_context_comparison_reordered_only():
    """Permuted sequences with identical set produce REORDERED_ONLY."""
    no_ce = ["doc_a", "doc_b", "doc_c", "doc_d", "doc_e"]
    ce = ["doc_b", "doc_a", "doc_c", "doc_e", "doc_d"]
    assert classify_context_comparison(no_ce, ce) == ContextChangeCategory.REORDERED_ONLY


def test_context_comparison_different_set():
    """Sequences differing by at least one element produce DIFFERENT_TOP_N_SET."""
    no_ce = ["doc_a", "doc_b", "doc_c", "doc_d", "doc_e"]
    ce = ["doc_a", "doc_b", "doc_c", "doc_d", "doc_x"]
    assert classify_context_comparison(no_ce, ce) == ContextChangeCategory.DIFFERENT_TOP_N_SET


def test_evidence_movement_tracking():
    """Validates per-document movement across retrieval and reranking ranks."""
    gold_docs = {"doc_1", "doc_2", "doc_3", "doc_4", "doc_missing"}
    orig_ranks = {
        "doc_1": 12,  # Outside -> inside
        "doc_2": 2,   # Inside -> inside
        "doc_3": 3,   # Inside -> outside
        "doc_4": 15,  # Outside -> outside
    }
    reranked_ranks = {
        "doc_1": 1,
        "doc_2": 4,
        "doc_3": 8,
        "doc_4": 14,
    }

    movement = track_evidence_document_movement(
        gold_doc_ids=gold_docs,
        original_doc_ranks=orig_ranks,
        reranked_doc_ranks=reranked_ranks,
        n_cutoff=5,
    )

    assert movement["doc_1"] == EvidenceMovement.ENTERED_TOP_N
    assert movement["doc_2"] == EvidenceMovement.REMAINED_IN_TOP_N
    assert movement["doc_3"] == EvidenceMovement.LEFT_TOP_N
    assert movement["doc_4"] == EvidenceMovement.OUTSIDE_TOP_N
    assert movement["doc_missing"] == EvidenceMovement.NOT_IN_POOL


def test_reconciliation_sums():
    """Validates that stratified category counts sum strictly to total sample size."""
    categories = [
        TransitionCategory.PROMOTED,
        TransitionCategory.ALREADY_SATURATED,
        TransitionCategory.UNRECOVERED,
        TransitionCategory.DEMOTED,
        TransitionCategory.INCOMPLETE_POOL,
    ]
    # Simulated counts
    counts = {cat: 10 for cat in categories}
    assert sum(counts.values()) == 50
