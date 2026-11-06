"""Independent distribution analysis engine for Sprint 3.

Adheres strictly to the frozen Sprint 1 and Sprint 2 research specifications:
- Retains both candidate formulations: Track A (Rank-Region Placement) and Track B (Spacing/Span).
- Computes both raw 1-based ranks and normalized ranks r_i' in [0.0, 1.0].
- Explicitly handles boundary cases and undefined distributions (0 or 1 matched evidence).
- Does not designate either metric as primary (decision deferred to feasibility audit).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DistributionResult:
    """Immutable distribution metrics for evidence placement within a candidate pool."""
    query_id: str
    pool_k: int
    raw_ranks: Tuple[int, ...]
    normalized_ranks: Tuple[float, ...]

    # Track A: Rank-Region Placement (Tertiles: Head [0, 1/3), Mid [1/3, 2/3), Tail [2/3, 1])
    tertile_assignments: Mapping[int, str]        # Maps rank -> region label ('HEAD', 'MID', 'TAIL')
    head_count: int
    mid_count: int
    tail_count: int
    head_proportion: float
    mid_proportion: float
    tail_proportion: float

    # Track B: Spacing / Span (max(r) - min(r))
    span_defined: bool
    evidence_span: Optional[int]                  # max(ranks) - min(ranks) if defined
    normalized_span: Optional[float]              # span / (K - 1) if defined
    undefined_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes distribution result to a dictionary."""
        return {
            "query_id": self.query_id,
            "pool_k": self.pool_k,
            "raw_ranks": list(self.raw_ranks),
            "normalized_ranks": [round(x, 6) for x in self.normalized_ranks],
            "tertile_assignments": {str(k): v for k, v in self.tertile_assignments.items()},
            "head_count": self.head_count,
            "mid_count": self.mid_count,
            "tail_count": self.tail_count,
            "head_proportion": round(self.head_proportion, 6),
            "mid_proportion": round(self.mid_proportion, 6),
            "tail_proportion": round(self.tail_proportion, 6),
            "span_defined": self.span_defined,
            "evidence_span": self.evidence_span,
            "normalized_span": round(self.normalized_span, 6) if self.normalized_span is not None else None,
            "undefined_reason": self.undefined_reason,
        }


def assign_tertile(norm_rank: float) -> str:
    """Assigns a normalized rank in [0.0, 1.0] to a tertile region.

    Boundaries:
        HEAD: [0.0, 1/3)
        MID:  [1/3, 2/3)
        TAIL: [2/3, 1.0]
    """
    if norm_rank < (1.0 / 3.0):
        return "HEAD"
    elif norm_rank < (2.0 / 3.0):
        return "MID"
    else:
        return "TAIL"


def compute_distribution_metrics(
    query_id: str,
    evidence_ranks: Sequence[int],
    pool_k: int
) -> DistributionResult:
    """Calculates both Track A (Rank-Region) and Track B (Spacing/Span) distribution metrics.

    Args:
        query_id: Unique query identifier.
        evidence_ranks: Sequence of 1-based ranks where evidence units appear.
        pool_k: Total number of candidates in the pre-reranking candidate pool.

    Returns:
        DistributionResult dataclass containing normalized ranks, region counts, and span.
    """
    if pool_k < 1:
        raise ValueError(f"Pool size pool_k must be >= 1, got {pool_k}.")

    unique_ranks = tuple(sorted(set(evidence_ranks)))
    n_hits = len(unique_ranks)

    # 1. Normalized ranks: r_i' = (r_i - 1) / (K - 1)
    if pool_k > 1:
        norm_ranks = tuple((r - 1) / (pool_k - 1) for r in unique_ranks)
    else:
        norm_ranks = tuple(0.0 for _ in unique_ranks)

    # 2. Track A: Rank-Region Tertile Assignment
    tertile_assignments: Dict[int, str] = {}
    head_c = 0
    mid_c = 0
    tail_c = 0

    for r, r_prime in zip(unique_ranks, norm_ranks):
        region = assign_tertile(r_prime)
        tertile_assignments[r] = region
        if region == "HEAD":
            head_c += 1
        elif region == "MID":
            mid_c += 1
        else:
            tail_c += 1

    head_prop = (head_c / n_hits) if n_hits > 0 else 0.0
    mid_prop = (mid_c / n_hits) if n_hits > 0 else 0.0
    tail_prop = (tail_c / n_hits) if n_hits > 0 else 0.0

    # 3. Track B: Spacing / Span
    if n_hits >= 2:
        span_defined = True
        span_val = max(unique_ranks) - min(unique_ranks)
        norm_span = (span_val / (pool_k - 1)) if pool_k > 1 else 0.0
        undef_reason = None
    elif n_hits == 1:
        span_defined = False
        span_val = None
        norm_span = None
        undef_reason = "SINGLE_EVIDENCE_UNIT"
    else:
        span_defined = False
        span_val = None
        norm_span = None
        undef_reason = "NO_MATCHED_EVIDENCE"

    return DistributionResult(
        query_id=query_id,
        pool_k=pool_k,
        raw_ranks=unique_ranks,
        normalized_ranks=norm_ranks,
        tertile_assignments=tertile_assignments,
        head_count=head_c,
        mid_count=mid_c,
        tail_count=tail_c,
        head_proportion=head_prop,
        mid_proportion=mid_prop,
        tail_proportion=tail_prop,
        span_defined=span_defined,
        evidence_span=span_val,
        normalized_span=norm_span,
        undefined_reason=undef_reason,
    )
