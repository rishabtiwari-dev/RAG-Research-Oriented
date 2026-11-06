"""Cross-encoder reranking interface and implementation for Sprint 4.1.

Adheres strictly to research specifications:
- Typed cross-encoder reranker wrapping sentence-transformers CrossEncoder.
- Lazy model loading (never downloads weights at module import time).
- Injected mock/fake scorer support for 100% offline unit testing.
- Input contract: enforces strict Class A model allowlist via sanitize_candidate_for_model.
- Scoring contract: validates finite numeric scores (rejects NaN/Inf) and candidate-score mapping.
- Ranking contract: sorts by descending score, tie-breaking on original retrieval rank, then candidate ID.
- Source-pool immutability: never mutates CandidatePool or its candidates.
- Returns typed immutable RerankResult with source pool provenance.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
import math
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.exceptions import RerankerError, RerankerLoadError, RerankerScoringError
from src.experiment.schema import Candidate, CandidatePool, freeze_value, unfreeze_value
from src.experiment.selection import sanitize_candidate_for_model

logger = logging.getLogger(__name__)

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RerankedCandidate:
    """Immutable representation of a candidate after cross-encoder reranking.

    Preserves original retrieval rank and score as immutable provenance, while
    recording the new reranked position and cross-encoder relevance score.
    """
    candidate_id: str
    original_rank: int            # 1-based original first-stage retrieval rank
    reranked_rank: int            # 1-based new rank after cross-encoder scoring
    reranker_score: float         # Cross-encoder relevance score
    original_score: Optional[float]
    document_id: str
    chunk_id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.candidate_id.strip():
            raise ValueError("RerankedCandidate 'candidate_id' must be non-empty.")
        if self.original_rank < 1:
            raise ValueError(f"original_rank must be >= 1, got {self.original_rank}.")
        if self.reranked_rank < 1:
            raise ValueError(f"reranked_rank must be >= 1, got {self.reranked_rank}.")
        if not isinstance(self.reranker_score, (int, float)) or math.isnan(self.reranker_score) or math.isinf(self.reranker_score):
            raise ValueError(f"reranker_score must be a finite numeric value, got {self.reranker_score}.")

        frozen_meta = freeze_value(dict(self.metadata) if isinstance(self.metadata, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "metadata", frozen_meta)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes reranked candidate to dictionary representation."""
        return {
            "candidate_id": self.candidate_id,
            "original_rank": self.original_rank,
            "reranked_rank": self.reranked_rank,
            "reranker_score": self.reranker_score,
            "original_score": self.original_score,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": unfreeze_value(self.metadata),
        }


@dataclass(frozen=True)
class RerankResult:
    """Immutable result container representing a reranked candidate pool.

    Maintains complete provenance back to the source candidate pool without mutating it.
    """
    source_pool_id: str
    source_pool_hash: str
    query_id: str
    query_text: str
    model_name: str
    reranked_candidates: Tuple[RerankedCandidate, ...]
    candidate_count: int
    status: str
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        cands_tuple = tuple(self.reranked_candidates)
        object.__setattr__(self, "reranked_candidates", cands_tuple)
        object.__setattr__(self, "candidate_count", len(cands_tuple))
        frozen_diag = freeze_value(dict(self.diagnostics) if isinstance(self.diagnostics, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "diagnostics", frozen_diag)

    def get_candidate_ids(self) -> List[str]:
        """Returns candidate IDs in reranked order."""
        return [c.candidate_id for c in self.reranked_candidates]

    def get_scores(self) -> List[float]:
        """Returns cross-encoder scores in reranked order."""
        return [c.reranker_score for c in self.reranked_candidates]

    def get_original_ranks(self) -> List[int]:
        """Returns original retrieval ranks in reranked order."""
        return [c.original_rank for c in self.reranked_candidates]

    def get_reranked_ranks(self) -> List[int]:
        """Returns new reranked rank positions (1, 2, ..., K)."""
        return [c.reranked_rank for c in self.reranked_candidates]

    def to_dict(self) -> Dict[str, Any]:
        """Serializes rerank result to dictionary representation."""
        return {
            "source_pool_id": self.source_pool_id,
            "source_pool_hash": self.source_pool_hash,
            "query_id": self.query_id,
            "query_text": self.query_text,
            "model_name": self.model_name,
            "candidate_count": self.candidate_count,
            "status": self.status,
            "diagnostics": unfreeze_value(self.diagnostics),
            "reranked_candidates": [c.to_dict() for c in self.reranked_candidates],
        }


class BaseReranker(ABC):
    """Abstract Base Class for all reranker implementations."""

    @abstractmethod
    def score_pair(self, query: str, passage: str) -> float:
        """Scores a single query-passage pair."""
        pass

    @abstractmethod
    def score_batch(self, query: str, passages: Sequence[str]) -> List[float]:
        """Scores a batch of passages against a query."""
        pass

    @abstractmethod
    def rerank_pool(self, pool: CandidatePool) -> RerankResult:
        """Reranks all candidates in a CandidatePool, returning an immutable RerankResult."""
        pass


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker wrapping sentence-transformers CrossEncoder.

    Features:
    - Lazy model loading: model weights are loaded only on first inference.
    - Pluggable scorer: accepts an injected scoring function for offline unit tests.
    - Class A input allowlist: sanitizes candidates before passing text to the model.
    - Strict score validation: rejects non-finite scores (NaN, Inf) and dimension mismatches.
    - Deterministic tie-breaking: sorts on (-score, original_rank, candidate_id).
    - Source pool immutability: never mutates input CandidatePool or Candidate instances.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: Optional[int] = None,
        scorer: Optional[Callable[[List[Tuple[str, str]]], Union[List[float], Any]]] = None,
    ):
        """Initializes the CrossEncoderReranker.

        Args:
            model_name: Identifier or local path of the cross-encoder model.
            device: Compute device ('cpu', 'cuda', etc.). None selects default.
            batch_size: Batch size for cross-encoder inference.
            max_length: Optional maximum sequence length cap for tokenizer.
            scorer: Optional injected scoring function `(pairs) -> scores` for testing.
        """
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.scorer = scorer
        self._model: Optional[Any] = None

    def load_model(self) -> None:
        """Explicitly loads the model into memory.

        If a fake scorer is provided, loading is a no-op.
        Raises RerankerLoadError with actionable context on failure.
        """
        if self.scorer is not None:
            return  # Fake scorer active; do not load weights

        if self._model is not None:
            return  # Already loaded

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise RerankerLoadError(
                f"Failed to import 'CrossEncoder' from 'sentence_transformers'. "
                f"Please install sentence-transformers: {e}"
            ) from e

        try:
            logger.info(
                f"[{self.__class__.__name__}] Lazily loading cross-encoder '{self.model_name}' "
                f"on device '{self.device or 'default'}'..."
            )
            try:
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    max_length=self.max_length,
                )
            except Exception as net_err:
                logger.warning(
                    f"[{self.__class__.__name__}] Online load failed ({net_err}); "
                    "attempting fallback to local cache (local_files_only=True)..."
                )
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    max_length=self.max_length,
                    local_files_only=True,
                )
            logger.info(f"[{self.__class__.__name__}] Cross-encoder '{self.model_name}' loaded successfully.")
        except Exception as e:
            raise RerankerLoadError(
                f"Failed to load cross-encoder model '{self.model_name}' on device '{self.device}': {e}. "
                "Verify model identifier, weight availability, and network/hardware environment."
            ) from e

    def score_pair(self, query: str, passage: str) -> float:
        """Scores a single (query, passage) pair.

        Args:
            query: Question text.
            passage: Candidate passage text.

        Returns:
            float: Cross-encoder relevance score.
        """
        scores = self.score_batch(query, [passage])
        return scores[0]

    def score_batch(self, query: str, passages: Sequence[str]) -> List[float]:
        """Scores a batch of passages against a query.

        Args:
            query: Question text.
            passages: Sequence of passage text strings.

        Returns:
            List[float]: Relevance scores matching passage count.
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty or whitespace-only.")

        if not passages:
            return []

        pairs = [(query, p) for p in passages]

        if self.scorer is not None:
            try:
                raw_scores = self.scorer(pairs)
            except Exception as e:
                raise RerankerScoringError(f"Injected scorer failed: {e}") from e
        else:
            self.load_model()
            try:
                raw_scores = self._model.predict(pairs, batch_size=self.batch_size)
            except Exception as e:
                raise RerankerScoringError(
                    f"Cross-encoder inference failed for query '{query[:30]}...' with {len(pairs)} pairs: {e}"
                ) from e

        # Normalize output to list of Python floats
        if isinstance(raw_scores, (int, float)):
            scores = [float(raw_scores)]
        elif hasattr(raw_scores, "tolist"):
            scores = [float(s) for s in raw_scores.tolist()]
        else:
            scores = [float(s) for s in raw_scores]

        # Validate score count
        if len(scores) != len(passages):
            raise RerankerScoringError(
                f"Score count mismatch: model returned {len(scores)} scores for {len(passages)} input passages."
            )

        # Validate finite numeric values
        for idx, score in enumerate(scores):
            if math.isnan(score) or math.isinf(score):
                raise RerankerScoringError(
                    f"Cross-encoder produced non-finite score '{score}' at passage index {idx}."
                )

        return scores

    def rerank_pool(self, pool: CandidatePool) -> RerankResult:
        """Reranks all candidates in a CandidatePool.

        Preserves source candidate identity, original ranks, and source-pool provenance.
        Guarantees source pool immutability.

        Args:
            pool: Immutable CandidatePool from Sprint 3.

        Returns:
            Immutable RerankResult containing reranked candidates and provenance.
        """
        if not isinstance(pool, CandidatePool):
            raise TypeError(f"Expected CandidatePool, got {type(pool).__name__}.")

        query_text = pool.query_text
        if not query_text or not query_text.strip():
            raise ValueError(f"CandidatePool '{pool.pool_id}' has empty query_text.")

        # Handle empty candidate pool explicitly
        if not pool.candidates:
            diagnostics = {
                "model_name": self.model_name,
                "input_candidate_count": 0,
                "reason": "EMPTY_SOURCE_POOL",
            }
            return RerankResult(
                source_pool_id=pool.pool_id,
                source_pool_hash=pool.content_hash,
                query_id=pool.query_id,
                query_text=query_text,
                model_name=self.model_name,
                reranked_candidates=(),
                candidate_count=0,
                status="EMPTY_POOL",
                diagnostics=freeze_value(diagnostics),
            )

        # Apply strict Class A allowlist sanitizer before scoring
        safe_candidates = [sanitize_candidate_for_model(c) for c in pool.candidates]
        passages = [c.text for c in safe_candidates]

        # Score all candidates
        scores = self.score_batch(query_text, passages)

        if len(scores) != len(pool.candidates):
            raise RerankerScoringError(
                f"Score count mismatch: got {len(scores)} scores for {len(pool.candidates)} candidates."
            )

        # Deterministic ranking contract:
        # 1. Primary: descending cross-encoder score (-scores[i])
        # 2. Secondary tie-breaker: ascending original retrieval rank (pool.candidates[i].retrieval_rank)
        # 3. Tertiary tie-breaker: alphabetical candidate ID (pool.candidates[i].candidate_id)
        sorted_indices = sorted(
            range(len(pool.candidates)),
            key=lambda i: (
                -float(scores[i]),
                pool.candidates[i].retrieval_rank,
                pool.candidates[i].candidate_id,
            ),
        )

        # Construct new RerankedCandidate sequence
        reranked_list: List[RerankedCandidate] = []
        for new_rank, orig_idx in enumerate(sorted_indices, start=1):
            orig_cand = pool.candidates[orig_idx]
            reranked_cand = RerankedCandidate(
                candidate_id=orig_cand.candidate_id,
                original_rank=orig_cand.retrieval_rank,
                reranked_rank=new_rank,
                reranker_score=scores[orig_idx],
                original_score=orig_cand.retrieval_score,
                document_id=orig_cand.document_id,
                chunk_id=orig_cand.chunk_id,
                text=orig_cand.text,
                metadata=orig_cand.metadata,
            )
            reranked_list.append(reranked_cand)

        diagnostics = {
            "model_name": self.model_name,
            "device": self.device or "default",
            "batch_size": self.batch_size,
            "input_candidate_count": len(pool.candidates),
            "reranked_candidate_count": len(reranked_list),
            "source_pool_fingerprint": pool.content_hash,
            "tie_count": sum(1 for i in range(len(scores) - 1) if scores[i] == scores[i + 1]),
        }

        return RerankResult(
            source_pool_id=pool.pool_id,
            source_pool_hash=pool.content_hash,
            query_id=pool.query_id,
            query_text=query_text,
            model_name=self.model_name,
            reranked_candidates=tuple(reranked_list),
            candidate_count=len(reranked_list),
            status="SUCCESS",
            diagnostics=freeze_value(diagnostics),
        )
