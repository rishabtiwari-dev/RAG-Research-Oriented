"""Transition matrix and context difference classification models for Sprint 5.10.

Implements pure, validated domain logic for:
1. Retrieval-to-reranking evidence coverage transitions.
2. Top-N context set and ordering comparisons.
3. Gold evidence document rank tracking across stages.
"""

from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple


class TransitionCategory(str, Enum):
    """Mutually exclusive transition categories for evidence coverage."""
    # Complete pre-reranking pool coverage categories
    PROMOTED = "PROMOTED"                    # No-CE incomplete -> CE complete (Rank Recovery)
    ALREADY_SATURATED = "ALREADY_SATURATED"  # No-CE complete -> CE complete
    UNRECOVERED = "UNRECOVERED"              # No-CE incomplete -> CE incomplete
    DEMOTED = "DEMOTED"                      # No-CE complete -> CE incomplete
    
    # Incomplete pre-reranking pool coverage
    INCOMPLETE_POOL = "INCOMPLETE_POOL"      # Pool itself lacked complete gold evidence


class ContextChangeCategory(str, Enum):
    """Mutually exclusive top-N context difference categories."""
    EXACT_ORDER_TIE = "EXACT_ORDER_TIE"      # Same N documents in exact same order
    REORDERED_ONLY = "REORDERED_ONLY"        # Same N documents, different order
    DIFFERENT_TOP_N_SET = "DIFFERENT_TOP_N_SET"  # At least one document differs in top N


class EvidenceMovement(str, Enum):
    """Movement status of an individual gold evidence document relative to top N cutoff."""
    ENTERED_TOP_N = "ENTERED_TOP_N"          # Orig rank > N, Reranked rank <= N
    REMAINED_IN_TOP_N = "REMAINED_IN_TOP_N"  # Orig rank <= N, Reranked rank <= N
    LEFT_TOP_N = "LEFT_TOP_N"                # Orig rank <= N, Reranked rank > N
    OUTSIDE_TOP_N = "OUTSIDE_TOP_N"          # Orig rank > N, Reranked rank > N
    NOT_IN_POOL = "NOT_IN_POOL"              # Never retrieved in pre-reranking candidate pool


def classify_transition(
    pool_is_complete: bool,
    no_ce_is_complete: bool,
    ce_is_complete: bool,
) -> TransitionCategory:
    """Classifies the retrieval-to-reranking evidence transition.

    Precedence and exclusivity rules:
    1. If the pre-reranking candidate pool is incomplete, the category is INCOMPLETE_POOL.
       (Missing evidence is not treated as a reranking failure).
    2. If pool is complete:
       a. If No-CE is incomplete and CE is complete -> PROMOTED (Rank Recovery).
       b. If No-CE is complete and CE is complete -> ALREADY_SATURATED.
       c. If No-CE is incomplete and CE is incomplete -> UNRECOVERED.
       d. If No-CE is complete and CE is incomplete -> DEMOTED.

    Args:
        pool_is_complete: Whether top-K candidate pool contains 100% of gold evidence.
        no_ce_is_complete: Whether top-N No-CE context contains 100% of gold evidence.
        ce_is_complete: Whether top-N CE context contains 100% of gold evidence.

    Returns:
        TransitionCategory: Mutually exclusive classification.
    """
    if not pool_is_complete:
        return TransitionCategory.INCOMPLETE_POOL

    if not no_ce_is_complete and ce_is_complete:
        return TransitionCategory.PROMOTED
    elif no_ce_is_complete and ce_is_complete:
        return TransitionCategory.ALREADY_SATURATED
    elif not no_ce_is_complete and not ce_is_complete:
        return TransitionCategory.UNRECOVERED
    elif no_ce_is_complete and not ce_is_complete:
        return TransitionCategory.DEMOTED
    else:
        raise ValueError(
            f"Unreachable transition state: pool={pool_is_complete}, no_ce={no_ce_is_complete}, ce={ce_is_complete}"
        )


def classify_context_comparison(
    no_ce_doc_ids: Sequence[str],
    ce_doc_ids: Sequence[str],
) -> ContextChangeCategory:
    """Compares No-CE and CE top-N candidate document contexts.

    Precedence rules:
    1. If sequences are identical element-by-element -> EXACT_ORDER_TIE.
    2. Else if multisets of document IDs are identical -> REORDERED_ONLY.
    3. Else (sets differ) -> DIFFERENT_TOP_N_SET.

    Args:
        no_ce_doc_ids: Ordered sequence of document IDs in No-CE context.
        ce_doc_ids: Ordered sequence of document IDs in CE context.

    Returns:
        ContextChangeCategory: Mutually exclusive classification.
    """
    if list(no_ce_doc_ids) == list(ce_doc_ids):
        return ContextChangeCategory.EXACT_ORDER_TIE
    elif sorted(no_ce_doc_ids) == sorted(ce_doc_ids):
        return ContextChangeCategory.REORDERED_ONLY
    else:
        return ContextChangeCategory.DIFFERENT_TOP_N_SET


def track_evidence_document_movement(
    gold_doc_ids: Set[str],
    original_doc_ranks: Dict[str, int],
    reranked_doc_ranks: Dict[str, int],
    n_cutoff: int = 5,
) -> Dict[str, EvidenceMovement]:
    """Tracks rank movement of gold evidence documents relative to the top-N boundary.

    Args:
        gold_doc_ids: Set of required gold evidence document IDs.
        original_doc_ranks: Mapping from document_id to 1-based original retrieval rank.
        reranked_doc_ranks: Mapping from document_id to 1-based cross-encoder rank.
        n_cutoff: Top-N context cutoff budget (default 5).

    Returns:
        Dict[str, EvidenceMovement]: Per-document movement classification.
    """
    movement: Dict[str, EvidenceMovement] = {}
    for doc_id in gold_doc_ids:
        orig_rank = original_doc_ranks.get(doc_id)
        new_rank = reranked_doc_ranks.get(doc_id)

        if orig_rank is None or new_rank is None:
            movement[doc_id] = EvidenceMovement.NOT_IN_POOL
        elif orig_rank > n_cutoff and new_rank <= n_cutoff:
            movement[doc_id] = EvidenceMovement.ENTERED_TOP_N
        elif orig_rank <= n_cutoff and new_rank <= n_cutoff:
            movement[doc_id] = EvidenceMovement.REMAINED_IN_TOP_N
        elif orig_rank <= n_cutoff and new_rank > n_cutoff:
            movement[doc_id] = EvidenceMovement.LEFT_TOP_N
        else:
            movement[doc_id] = EvidenceMovement.OUTSIDE_TOP_N

    return movement
