"""Context selection policies and model-input anti-leakage firewall for Sprint 3 & 4.2.

Adheres strictly to the frozen information boundary architecture:
- Class A (Public model inputs): passage text, candidate ID, retrieval rank, retrieval score, document ID.
- Class B (Gold supervision): gold answers, required evidence units, supporting fact flags. (FIREWALLED)
- Class C (Controller parameters): target coverage, distribution labels, intervention flags. (FIREWALLED)

Implements:
- Baseline No-CE selection policy (NoCESelectionPolicy): selects first N candidates in original retrieval order.
- Cross-Encoder selection policy (CESelectionPolicy): selects highest-scoring N candidates from validated RerankResult.
- Paired context selection container (PairedSelectionResult) and coordinator (PairedContextSelector).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
import math
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from src.exceptions import PairedSelectionError, SelectionError
from src.experiment.schema import Candidate, CandidatePool, freeze_value, unfreeze_value

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Class B and Class C forbidden keys regex / set
# ---------------------------------------------------------------------------
FORBIDDEN_KEY_PATTERNS = {
    "gold_evidence",
    "gold_answer",
    "supporting_fact",
    "required_evidence",
    "target_coverage",
    "target_distribution",
    "intervention",
    "condition_id",
    "evidence_ids",
    "annotation",
    "is_gold",
}


@dataclass(frozen=True)
class ModelFacingCandidate:
    """Strictly allowlisted model-facing candidate passage.

    Contains only permitted Class A public attributes. Guarantees that neither
    Class B gold supervision nor Class C controller conditions can leak into LLM prompts.
    """
    candidate_id: str
    text: str
    retrieval_rank: int
    retrieval_score: Optional[float]
    document_id: str
    reranked_rank: Optional[int] = None
    reranker_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes safe candidate to a dictionary."""
        d: Dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "text": self.text,
            "retrieval_rank": self.retrieval_rank,
            "retrieval_score": self.retrieval_score,
            "document_id": self.document_id,
        }
        if self.reranked_rank is not None:
            d["reranked_rank"] = self.reranked_rank
        if self.reranker_score is not None:
            d["reranker_score"] = self.reranker_score
        return d


def sanitize_candidate_for_model(candidate: Any) -> ModelFacingCandidate:
    """Sanitizes a Candidate or RerankedCandidate object through the Class A strict allowlist.

    Any unapproved or sensitive metadata attributes are stripped.

    Args:
        candidate: Source Candidate or RerankedCandidate object.

    Returns:
        ModelFacingCandidate containing strictly public model-facing fields.
    """
    retrieval_rank = getattr(candidate, "original_rank", getattr(candidate, "retrieval_rank", 1))
    retrieval_score = getattr(candidate, "original_score", getattr(candidate, "retrieval_score", None))
    reranked_rank = getattr(candidate, "reranked_rank", None)
    reranker_score = getattr(candidate, "reranker_score", None)

    return ModelFacingCandidate(
        candidate_id=candidate.candidate_id,
        text=candidate.text,
        retrieval_rank=retrieval_rank,
        retrieval_score=retrieval_score,
        document_id=candidate.document_id,
        reranked_rank=reranked_rank,
        reranker_score=reranker_score,
    )


@dataclass(frozen=True)
class ContextSelection:
    """Immutable final context selection drawn from a pre-reranking candidate pool."""
    query_id: str
    n_budget: int
    selected_candidates: Tuple[Union[Candidate, Any], ...]
    selection_policy: str
    source_pool_id: str
    source_pool_hash: str
    is_starved: bool = False
    status: str = "SUCCESS"
    coverage: Optional[Any] = None
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        cands_tuple = tuple(self.selected_candidates)
        object.__setattr__(self, "selected_candidates", cands_tuple)
        frozen_diag = freeze_value(dict(self.diagnostics) if isinstance(self.diagnostics, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "diagnostics", frozen_diag)

    @property
    def candidate_count(self) -> int:
        return len(self.selected_candidates)

    def get_candidate_ids(self) -> List[str]:
        """Returns ordered list of candidate IDs in the selection."""
        return [c.candidate_id for c in self.selected_candidates]

    def get_original_ranks(self) -> List[int]:
        """Returns ordered list of first-stage retrieval ranks."""
        return [getattr(c, "original_rank", getattr(c, "retrieval_rank", 0)) for c in self.selected_candidates]

    def get_reranked_ranks(self) -> List[Optional[int]]:
        """Returns ordered list of reranked positions (if CE reranked)."""
        return [getattr(c, "reranked_rank", None) for c in self.selected_candidates]

    def get_scores(self) -> List[Optional[float]]:
        """Returns ordered list of relevance scores."""
        return [getattr(c, "reranker_score", getattr(c, "retrieval_score", None)) for c in self.selected_candidates]

    def to_safe_model_inputs(self) -> Tuple[ModelFacingCandidate, ...]:
        """Sanitizes all selected candidates through the Class A allowlist firewall."""
        return tuple(sanitize_candidate_for_model(c) for c in self.selected_candidates)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes selection to a plain dictionary representation."""
        return {
            "query_id": self.query_id,
            "n_budget": self.n_budget,
            "candidate_count": self.candidate_count,
            "selection_policy": self.selection_policy,
            "source_pool_id": self.source_pool_id,
            "source_pool_hash": self.source_pool_hash,
            "is_starved": self.is_starved,
            "status": self.status,
            "selected_candidates": [
                c.to_dict() if hasattr(c, "to_dict") else str(c)
                for c in self.selected_candidates
            ],
            "coverage": self.coverage.to_dict() if hasattr(self.coverage, "to_dict") else self.coverage,
            "diagnostics": unfreeze_value(self.diagnostics),
        }


class BaseSelectionPolicy(ABC):
    """Abstract interface defining context selection from a candidate pool."""

    @abstractmethod
    def select(self, pool: CandidatePool, *args: Any, **kwargs: Any) -> ContextSelection:
        """Selects context candidates from a candidate pool without mutating the pool."""
        pass


class NoCESelectionPolicy(BaseSelectionPolicy):
    """Baseline No-CE selection policy.

    Selects the first N candidates in original retrieval order without secondary reranking
    or post-hoc score-threshold filtering.
    """

    def __init__(self, n_budget: int):
        """Initializes NoCESelectionPolicy.

        Args:
            n_budget: Maximum number of candidates to select for generator context.
        """
        if n_budget < 1:
            raise ValueError(f"Context budget n_budget must be >= 1, got {n_budget}.")
        self.n_budget = n_budget

    def select(self, pool: CandidatePool, n_budget: Optional[int] = None) -> ContextSelection:
        """Extracts the first N candidates from the pool in original retrieval order."""
        if not isinstance(pool, CandidatePool):
            raise TypeError(f"Expected CandidatePool, got {type(pool).__name__}.")

        effective_n = n_budget if n_budget is not None else self.n_budget
        if effective_n < 1:
            raise ValueError(f"Context budget n_budget must be >= 1, got {effective_n}.")

        if not pool.candidates:
            return ContextSelection(
                query_id=pool.query_id,
                n_budget=effective_n,
                selected_candidates=(),
                selection_policy="NoCE_top_N",
                source_pool_id=pool.pool_id,
                source_pool_hash=pool.content_hash,
                is_starved=True,
                status="EMPTY_POOL",
                diagnostics=freeze_value({"reason": "EMPTY_SOURCE_POOL"}),
            )

        selected = pool.candidates[:effective_n]
        is_starved = len(pool.candidates) < effective_n
        status = "STARVED" if is_starved else "SUCCESS"

        diagnostics = {
            "requested_n": effective_n,
            "selected_count": len(selected),
            "is_starved": is_starved,
            "pool_candidate_count": len(pool.candidates),
        }

        return ContextSelection(
            query_id=pool.query_id,
            n_budget=effective_n,
            selected_candidates=selected,
            selection_policy="NoCE_top_N",
            source_pool_id=pool.pool_id,
            source_pool_hash=pool.content_hash,
            is_starved=is_starved,
            status=status,
            diagnostics=freeze_value(diagnostics),
        )


class CESelectionPolicy(BaseSelectionPolicy):
    """Cross-Encoder top-N context selection policy.

    Selects the highest-scoring N candidates from a validated RerankResult
    derived from a frozen CandidatePool.
    """

    def __init__(self, n_budget: int):
        """Initializes CESelectionPolicy.

        Args:
            n_budget: Maximum number of candidates to select for generator context.
        """
        if n_budget < 1:
            raise ValueError(f"Context budget n_budget must be >= 1, got {n_budget}.")
        self.n_budget = n_budget

    def select(
        self,
        pool: CandidatePool,
        rerank_result: Any,
        n_budget: Optional[int] = None,
    ) -> ContextSelection:
        """Selects top-N candidates from the validated RerankResult.

        Verifies:
        - Source pool ID and SHA-256 fingerprint alignment.
        - Candidate membership identity between pool and rerank result.
        - Accurate 1:1 mapping of candidate ID, text, and ranks.
        - Finite numeric scores on all candidates.
        - Non-empty / valid status.

        Args:
            pool: Immutable CandidatePool from first-stage retrieval.
            rerank_result: Immutable RerankResult from CrossEncoderReranker.
            n_budget: Optional override for context budget N.

        Returns:
            ContextSelection containing top-N reranked candidates.
        """
        if not isinstance(pool, CandidatePool):
            raise TypeError(f"Expected CandidatePool, got {type(pool).__name__}.")

        from src.retrieval.reranker import RerankResult
        if not isinstance(rerank_result, RerankResult):
            raise TypeError(f"Expected RerankResult, got {type(rerank_result).__name__}.")

        effective_n = n_budget if n_budget is not None else self.n_budget
        if effective_n < 1:
            raise ValueError(f"Context budget n_budget must be >= 1, got {effective_n}.")

        # 1. Pool identity and fingerprint verification
        if rerank_result.source_pool_id != pool.pool_id:
            raise SelectionError(
                f"Source pool ID mismatch: RerankResult references '{rerank_result.source_pool_id}', "
                f"but CandidatePool has ID '{pool.pool_id}'."
            )
        if rerank_result.source_pool_hash != pool.content_hash:
            raise SelectionError(
                f"Source pool fingerprint mismatch: RerankResult has hash '{rerank_result.source_pool_hash}', "
                f"but CandidatePool has hash '{pool.content_hash}'."
            )
        if rerank_result.query_id != pool.query_id:
            raise SelectionError(
                f"Query ID mismatch: RerankResult has query_id '{rerank_result.query_id}', "
                f"but CandidatePool has '{pool.query_id}'."
            )

        # 2. Check for empty pool
        if not pool.candidates:
            if rerank_result.candidate_count != 0:
                raise SelectionError("RerankResult has candidates for an empty CandidatePool.")
            return ContextSelection(
                query_id=pool.query_id,
                n_budget=effective_n,
                selected_candidates=(),
                selection_policy="CE_top_N",
                source_pool_id=pool.pool_id,
                source_pool_hash=pool.content_hash,
                is_starved=True,
                status="EMPTY_POOL",
                diagnostics=freeze_value({
                    "reason": "EMPTY_SOURCE_POOL",
                    "model_name": rerank_result.model_name,
                }),
            )

        # 3. Status verification
        if rerank_result.status != "SUCCESS":
            raise SelectionError(
                f"Cannot select from failed RerankResult with status '{rerank_result.status}'."
            )

        # 4. Candidate membership verification
        pool_by_id: Dict[str, Candidate] = {c.candidate_id: c for c in pool.candidates}
        rerank_cands = rerank_result.reranked_candidates

        if len(rerank_cands) != len(pool.candidates):
            raise SelectionError(
                f"Candidate count mismatch: CandidatePool has {len(pool.candidates)} candidates, "
                f"but RerankResult has {len(rerank_cands)}."
            )

        seen_rerank_ids: Set[str] = set()
        for rc in rerank_cands:
            if not rc.candidate_id or not rc.candidate_id.strip():
                raise SelectionError("RerankedCandidate has empty candidate_id.")
            if rc.candidate_id in seen_rerank_ids:
                raise SelectionError(f"Duplicate candidate_id '{rc.candidate_id}' in RerankResult.")
            seen_rerank_ids.add(rc.candidate_id)

            if rc.candidate_id not in pool_by_id:
                raise SelectionError(
                    f"RerankResult contains unknown candidate '{rc.candidate_id}' not present in CandidatePool."
                )

            orig_cand = pool_by_id[rc.candidate_id]

            # Invariant checks: text, original rank, document_id, chunk_id
            if rc.original_rank != orig_cand.retrieval_rank:
                raise SelectionError(
                    f"Candidate '{rc.candidate_id}' original_rank {rc.original_rank} does not match "
                    f"retrieval_rank {orig_cand.retrieval_rank} in CandidatePool."
                )
            if rc.text != orig_cand.text:
                raise SelectionError(
                    f"Candidate '{rc.candidate_id}' text modified between CandidatePool and RerankResult."
                )
            if rc.document_id != orig_cand.document_id:
                raise SelectionError(
                    f"Candidate '{rc.candidate_id}' document_id mismatch between CandidatePool and RerankResult."
                )
            if rc.chunk_id != orig_cand.chunk_id:
                raise SelectionError(
                    f"Candidate '{rc.candidate_id}' chunk_id mismatch between CandidatePool and RerankResult."
                )
            if not isinstance(rc.reranker_score, (int, float)) or math.isnan(rc.reranker_score) or math.isinf(rc.reranker_score):
                raise SelectionError(
                    f"Candidate '{rc.candidate_id}' has non-finite reranker score {rc.reranker_score}."
                )

        # 5. Deterministic tie-breaking selection
        # (-reranker_score, original_rank, candidate_id)
        sorted_reranked = sorted(
            rerank_cands,
            key=lambda c: (-float(c.reranker_score), c.original_rank, c.candidate_id),
        )

        selected = sorted_reranked[:effective_n]
        is_starved = len(sorted_reranked) < effective_n
        status = "STARVED" if is_starved else "SUCCESS"

        diagnostics = {
            "requested_n": effective_n,
            "selected_count": len(selected),
            "is_starved": is_starved,
            "pool_candidate_count": len(pool.candidates),
            "model_name": rerank_result.model_name,
            "source_pool_fingerprint": pool.content_hash,
        }

        return ContextSelection(
            query_id=pool.query_id,
            n_budget=effective_n,
            selected_candidates=tuple(selected),
            selection_policy="CE_top_N",
            source_pool_id=pool.pool_id,
            source_pool_hash=pool.content_hash,
            is_starved=is_starved,
            status=status,
            diagnostics=freeze_value(diagnostics),
        )


@dataclass(frozen=True)
class PairedSelectionResult:
    """Immutable result representing a paired No-CE and CE context selection comparison.

    Enforces that both branches consume the identical source CandidatePool and budget N,
    preserving all source-pool and reranking metadata.
    """
    query_id: str
    source_pool_id: str
    source_pool_hash: str
    requested_k: int
    requested_n: int
    actual_candidate_count: int
    no_ce_selection: ContextSelection
    ce_selection: Optional[ContextSelection]
    no_ce_candidate_ids: Tuple[str, ...]
    no_ce_ranks: Tuple[int, ...]
    ce_candidate_ids: Tuple[str, ...]
    ce_original_ranks: Tuple[int, ...]
    ce_reranked_ranks: Tuple[int, ...]
    ce_scores: Tuple[float, ...]
    reranker_model_name: str
    status: str
    is_starved: bool
    failure_reason: Optional[str] = None
    config_fingerprint: str = ""
    coverage_pool: Optional[Any] = None
    coverage_no_ce: Optional[Any] = None
    coverage_ce: Optional[Any] = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "no_ce_candidate_ids", tuple(self.no_ce_candidate_ids))
        object.__setattr__(self, "no_ce_ranks", tuple(self.no_ce_ranks))
        object.__setattr__(self, "ce_candidate_ids", tuple(self.ce_candidate_ids))
        object.__setattr__(self, "ce_original_ranks", tuple(self.ce_original_ranks))
        object.__setattr__(self, "ce_reranked_ranks", tuple(self.ce_reranked_ranks))
        object.__setattr__(self, "ce_scores", tuple(self.ce_scores))
        frozen_meta = freeze_value(dict(self.metadata) if isinstance(self.metadata, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "metadata", frozen_meta)

        # Invariant checks for successful pairings
        if self.status in ("SUCCESS", "STARVED", "EMPTY_POOL"):
            if self.ce_selection is None:
                raise PairedSelectionError("Successful paired result must include valid ce_selection.")
            if self.no_ce_selection.source_pool_id != self.source_pool_id:
                raise PairedSelectionError(
                    f"No-CE selection pool ID '{self.no_ce_selection.source_pool_id}' does not match "
                    f"paired result '{self.source_pool_id}'."
                )
            if self.ce_selection.source_pool_id != self.source_pool_id:
                raise PairedSelectionError(
                    f"CE selection pool ID '{self.ce_selection.source_pool_id}' does not match "
                    f"paired result '{self.source_pool_id}'."
                )
            if self.no_ce_selection.source_pool_hash != self.source_pool_hash:
                raise PairedSelectionError(
                    f"No-CE selection fingerprint '{self.no_ce_selection.source_pool_hash}' does not match "
                    f"paired result '{self.source_pool_hash}'."
                )
            if self.ce_selection.source_pool_hash != self.source_pool_hash:
                raise PairedSelectionError(
                    f"CE selection fingerprint '{self.ce_selection.source_pool_hash}' does not match "
                    f"paired result '{self.source_pool_hash}'."
                )
            if self.no_ce_selection.n_budget != self.requested_n:
                raise PairedSelectionError(
                    f"No-CE selection budget {self.no_ce_selection.n_budget} does not match requested N {self.requested_n}."
                )
            if self.ce_selection.n_budget != self.requested_n:
                raise PairedSelectionError(
                    f"CE selection budget {self.ce_selection.n_budget} does not match requested N {self.requested_n}."
                )
        elif self.status == "CE_FAILURE":
            if self.failure_reason is None:
                object.__setattr__(self, "failure_reason", "Cross-encoder execution failed.")

    def to_dict(self) -> Dict[str, Any]:
        """Serializes paired selection result to dictionary."""
        return {
            "query_id": self.query_id,
            "source_pool_id": self.source_pool_id,
            "source_pool_hash": self.source_pool_hash,
            "requested_k": self.requested_k,
            "requested_n": self.requested_n,
            "actual_candidate_count": self.actual_candidate_count,
            "status": self.status,
            "is_starved": self.is_starved,
            "failure_reason": self.failure_reason,
            "reranker_model_name": self.reranker_model_name,
            "config_fingerprint": self.config_fingerprint,
            "no_ce_candidate_ids": list(self.no_ce_candidate_ids),
            "no_ce_ranks": list(self.no_ce_ranks),
            "ce_candidate_ids": list(self.ce_candidate_ids),
            "ce_original_ranks": list(self.ce_original_ranks),
            "ce_reranked_ranks": list(self.ce_reranked_ranks),
            "ce_scores": list(self.ce_scores),
            "no_ce_selection": self.no_ce_selection.to_dict(),
            "ce_selection": self.ce_selection.to_dict() if self.ce_selection else None,
            "coverage_pool": self.coverage_pool.to_dict() if hasattr(self.coverage_pool, "to_dict") else self.coverage_pool,
            "coverage_no_ce": self.coverage_no_ce.to_dict() if hasattr(self.coverage_no_ce, "to_dict") else self.coverage_no_ce,
            "coverage_ce": self.coverage_ce.to_dict() if hasattr(self.coverage_ce, "to_dict") else self.coverage_ce,
            "metadata": unfreeze_value(self.metadata),
        }


class PairedContextSelector:
    """Coordinates paired No-CE and CE context selection over identical frozen candidate pools."""

    def __init__(
        self,
        n_budget: int = 5,
        reranker: Optional[Any] = None,
        evidence_matcher: Optional[Any] = None,
        config_fingerprint: str = "",
    ):
        if n_budget < 1:
            raise ValueError(f"Context budget n_budget must be >= 1, got {n_budget}.")
        self.n_budget = n_budget
        self.reranker = reranker
        self.evidence_matcher = evidence_matcher
        self.config_fingerprint = config_fingerprint
        self.no_ce_policy = NoCESelectionPolicy(n_budget=n_budget)
        self.ce_policy = CESelectionPolicy(n_budget=n_budget)

    def select_paired(
        self,
        pool: CandidatePool,
        rerank_result: Optional[Any] = None,
        evidence_units: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> PairedSelectionResult:
        """Executes paired selection on a single CandidatePool.

        Args:
            pool: Immutable CandidatePool.
            rerank_result: Optional precomputed RerankResult. If None, runs self.reranker.
            evidence_units: Optional gold evidence units for coverage calculation.

        Returns:
            Immutable PairedSelectionResult.
        """
        if not isinstance(pool, CandidatePool):
            raise TypeError(f"Expected CandidatePool, got {type(pool).__name__}.")

        # Snapshot source pool hash before any operations
        pool_hash_before = pool.compute_content_hash(pool.candidates)
        if pool_hash_before != pool.content_hash:
            raise PairedSelectionError(
                f"Source pool '{pool.pool_id}' content hash mismatch before selection: "
                f"expected '{pool.content_hash}', computed '{pool_hash_before}'."
            )

        # 1. Run No-CE selection
        no_ce_selection = self.no_ce_policy.select(pool, n_budget=self.n_budget)

        # 2. Handle empty pool
        if not pool.candidates:
            cov_pool = self.evidence_matcher.evaluate_pool(pool, evidence_units) if self.evidence_matcher else None
            cov_no_ce = self.evidence_matcher.evaluate_context(no_ce_selection, evidence_units) if self.evidence_matcher else None
            ce_selection = ContextSelection(
                query_id=pool.query_id,
                n_budget=self.n_budget,
                selected_candidates=(),
                selection_policy="CE_top_N",
                source_pool_id=pool.pool_id,
                source_pool_hash=pool.content_hash,
                is_starved=True,
                status="EMPTY_POOL",
                diagnostics=freeze_value({"reason": "EMPTY_SOURCE_POOL"}),
            )
            cov_ce = self.evidence_matcher.evaluate_context(ce_selection, evidence_units) if self.evidence_matcher else None

            model_name = getattr(self.reranker, "model_name", "none")
            if rerank_result is not None:
                model_name = getattr(rerank_result, "model_name", model_name)

            return PairedSelectionResult(
                query_id=pool.query_id,
                source_pool_id=pool.pool_id,
                source_pool_hash=pool.content_hash,
                requested_k=pool.requested_k,
                requested_n=self.n_budget,
                actual_candidate_count=0,
                no_ce_selection=no_ce_selection,
                ce_selection=ce_selection,
                no_ce_candidate_ids=(),
                no_ce_ranks=(),
                ce_candidate_ids=(),
                ce_original_ranks=(),
                ce_reranked_ranks=(),
                ce_scores=(),
                reranker_model_name=model_name,
                status="EMPTY_POOL",
                is_starved=True,
                config_fingerprint=self.config_fingerprint,
                coverage_pool=cov_pool,
                coverage_no_ce=cov_no_ce,
                coverage_ce=cov_ce,
            )

        # 3. Obtain RerankResult
        active_rerank_result = rerank_result
        if active_rerank_result is None:
            if self.reranker is None:
                raise ValueError("Neither rerank_result nor reranker was provided to PairedContextSelector.")
            try:
                active_rerank_result = self.reranker.rerank_pool(pool)
            except Exception as e:
                logger.error(f"Cross-encoder reranking failed for pool '{pool.pool_id}': {e}")
                return PairedSelectionResult(
                    query_id=pool.query_id,
                    source_pool_id=pool.pool_id,
                    source_pool_hash=pool.content_hash,
                    requested_k=pool.requested_k,
                    requested_n=self.n_budget,
                    actual_candidate_count=len(pool.candidates),
                    no_ce_selection=no_ce_selection,
                    ce_selection=None,
                    no_ce_candidate_ids=tuple(no_ce_selection.get_candidate_ids()),
                    no_ce_ranks=tuple(no_ce_selection.get_original_ranks()),
                    ce_candidate_ids=(),
                    ce_original_ranks=(),
                    ce_reranked_ranks=(),
                    ce_scores=(),
                    reranker_model_name=getattr(self.reranker, "model_name", "unknown"),
                    status="CE_FAILURE",
                    is_starved=len(pool.candidates) < self.n_budget,
                    failure_reason=f"Cross-encoder inference failed: {e}",
                    config_fingerprint=self.config_fingerprint,
                )

        if active_rerank_result.status != "SUCCESS":
            return PairedSelectionResult(
                query_id=pool.query_id,
                source_pool_id=pool.pool_id,
                source_pool_hash=pool.content_hash,
                requested_k=pool.requested_k,
                requested_n=self.n_budget,
                actual_candidate_count=len(pool.candidates),
                no_ce_selection=no_ce_selection,
                ce_selection=None,
                no_ce_candidate_ids=tuple(no_ce_selection.get_candidate_ids()),
                no_ce_ranks=tuple(no_ce_selection.get_original_ranks()),
                ce_candidate_ids=(),
                ce_original_ranks=(),
                ce_reranked_ranks=(),
                ce_scores=(),
                reranker_model_name=active_rerank_result.model_name,
                status="CE_FAILURE",
                is_starved=len(pool.candidates) < self.n_budget,
                failure_reason=f"RerankResult returned failure status '{active_rerank_result.status}'",
                config_fingerprint=self.config_fingerprint,
            )

        # 4. Run CE Selection
        try:
            ce_selection = self.ce_policy.select(pool, active_rerank_result, n_budget=self.n_budget)
        except Exception as e:
            logger.error(f"CE selection failed for pool '{pool.pool_id}': {e}")
            return PairedSelectionResult(
                query_id=pool.query_id,
                source_pool_id=pool.pool_id,
                source_pool_hash=pool.content_hash,
                requested_k=pool.requested_k,
                requested_n=self.n_budget,
                actual_candidate_count=len(pool.candidates),
                no_ce_selection=no_ce_selection,
                ce_selection=None,
                no_ce_candidate_ids=tuple(no_ce_selection.get_candidate_ids()),
                no_ce_ranks=tuple(no_ce_selection.get_original_ranks()),
                ce_candidate_ids=(),
                ce_original_ranks=(),
                ce_reranked_ranks=(),
                ce_scores=(),
                reranker_model_name=active_rerank_result.model_name,
                status="CE_FAILURE",
                is_starved=len(pool.candidates) < self.n_budget,
                failure_reason=f"CESelectionPolicy failed: {e}",
                config_fingerprint=self.config_fingerprint,
            )

        # 5. Verify post-execution source pool immutability
        pool_hash_after = pool.compute_content_hash(pool.candidates)
        if pool_hash_after != pool_hash_before:
            raise PairedSelectionError("CRITICAL INVARIANT VIOLATION: Source CandidatePool was mutated!")

        # 6. Selected context evidence coverage
        cov_pool = self.evidence_matcher.evaluate_pool(pool, evidence_units) if self.evidence_matcher else None
        cov_no_ce = self.evidence_matcher.evaluate_context(no_ce_selection, evidence_units) if self.evidence_matcher else None
        cov_ce = self.evidence_matcher.evaluate_context(ce_selection, evidence_units) if self.evidence_matcher else None

        # 7. Overall status
        is_starved = len(pool.candidates) < self.n_budget
        status = "STARVED" if is_starved else "SUCCESS"

        return PairedSelectionResult(
            query_id=pool.query_id,
            source_pool_id=pool.pool_id,
            source_pool_hash=pool.content_hash,
            requested_k=pool.requested_k,
            requested_n=self.n_budget,
            actual_candidate_count=len(pool.candidates),
            no_ce_selection=no_ce_selection,
            ce_selection=ce_selection,
            no_ce_candidate_ids=tuple(no_ce_selection.get_candidate_ids()),
            no_ce_ranks=tuple(no_ce_selection.get_original_ranks()),
            ce_candidate_ids=tuple(ce_selection.get_candidate_ids()),
            ce_original_ranks=tuple(ce_selection.get_original_ranks()),
            ce_reranked_ranks=tuple(r for r in ce_selection.get_reranked_ranks() if r is not None),
            ce_scores=tuple(float(s) for s in ce_selection.get_scores() if s is not None),
            reranker_model_name=active_rerank_result.model_name,
            status=status,
            is_starved=is_starved,
            config_fingerprint=self.config_fingerprint,
            coverage_pool=cov_pool,
            coverage_no_ce=cov_no_ce,
            coverage_ce=cov_ce,
        )


def run_paired_selection(
    pool: CandidatePool,
    reranker: Optional[Any] = None,
    rerank_result: Optional[Any] = None,
    n_budget: int = 5,
    evidence_matcher: Optional[Any] = None,
    config_fingerprint: str = "",
    evidence_units: Optional[Sequence[Dict[str, Any]]] = None,
) -> PairedSelectionResult:
    """Convenience functional wrapper to execute paired context selection on a CandidatePool."""
    selector = PairedContextSelector(
        n_budget=n_budget,
        reranker=reranker,
        evidence_matcher=evidence_matcher,
        config_fingerprint=config_fingerprint,
    )
    return selector.select_paired(pool, rerank_result=rerank_result, evidence_units=evidence_units)
