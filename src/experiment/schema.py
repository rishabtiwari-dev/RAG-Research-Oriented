"""Formal candidate and candidate pool data models for Sprint 3.

Adheres strictly to the frozen Sprint 1 and Sprint 2 research contracts:
- Immutable container architecture (outer containers and nested metadata).
- Deterministic canonical serialization and SHA-256 fingerprinting.
- Detection and rejection of duplicate candidate IDs.
- Separation of model-facing fields from controller-only annotations.
"""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


class PoolOrigin(str, Enum):
    """Categorical origin of a pre-reranking candidate pool."""
    OBSERVATIONAL = "observational"      # Naturally returned by first-stage retriever
    INTERVENTIONAL = "interventional"    # Deliberately manipulated or synthesized by controller


def freeze_value(val: Any) -> Any:
    """Recursively freezes mutable data structures into immutable proxies/tuples."""
    if isinstance(val, dict):
        return MappingProxyType({k: freeze_value(v) for k, v in val.items()})
    elif isinstance(val, (list, tuple)):
        return tuple(freeze_value(v) for v in val)
    elif isinstance(val, (set, frozenset)):
        return frozenset(freeze_value(v) for v in val)
    return val


def unfreeze_value(val: Any) -> Any:
    """Recursively converts immutable proxies and tuples back to plain JSON-serializable types."""
    if isinstance(val, (MappingProxyType, dict)):
        return {k: unfreeze_value(v) for k, v in val.items()}
    elif isinstance(val, tuple):
        return [unfreeze_value(v) for v in val]
    elif isinstance(val, frozenset):
        return sorted([unfreeze_value(v) for v in val])
    return val


@dataclass(frozen=True)
class Candidate:
    """Immutable representation of a single retrieval candidate chunk."""
    candidate_id: str
    document_id: str
    chunk_id: str
    chunk_index: int
    text: str
    retrieval_rank: int
    retrieval_score: Optional[float]
    retriever_name: str
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.candidate_id.strip():
            raise ValueError("Candidate 'candidate_id' must be a non-empty string.")
        if not self.document_id or not self.document_id.strip():
            raise ValueError("Candidate 'document_id' must be a non-empty string.")
        if self.retrieval_rank < 1:
            raise ValueError(f"Candidate 'retrieval_rank' must be >= 1 (1-based), got {self.retrieval_rank}.")
        
        # Ensure metadata is deeply immutable
        frozen_meta = freeze_value(dict(self.metadata) if isinstance(self.metadata, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "metadata", frozen_meta)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes candidate to a plain dictionary representation."""
        return {
            "candidate_id": self.candidate_id,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "retrieval_rank": self.retrieval_rank,
            "retrieval_score": self.retrieval_score,
            "retriever_name": self.retriever_name,
            "metadata": unfreeze_value(self.metadata),
        }

    def to_canonical_dict(self) -> Dict[str, Any]:
        """Produces a deterministic canonical representation for hashing."""
        score_repr = f"{self.retrieval_score:.6f}" if self.retrieval_score is not None else None
        return {
            "candidate_id": self.candidate_id,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "retrieval_rank": self.retrieval_rank,
            "retrieval_score": score_repr,
            "retriever_name": self.retriever_name,
            "metadata": unfreeze_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Candidate":
        """Instantiates Candidate from a dictionary record."""
        return cls(
            candidate_id=data["candidate_id"],
            document_id=data["document_id"],
            chunk_id=data.get("chunk_id", data["candidate_id"]),
            chunk_index=data.get("chunk_index", 0),
            text=data["text"],
            retrieval_rank=data["retrieval_rank"],
            retrieval_score=data.get("retrieval_score"),
            retriever_name=data.get("retriever_name", "Unknown"),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class CandidatePool:
    """Immutable snapshot of a pre-reranking candidate pool for a single query."""
    pool_id: str
    query_id: str
    query_text: str
    retriever_name: str
    candidates: Tuple[Candidate, ...]
    requested_k: int
    achieved_k: int
    pool_origin: PoolOrigin
    dataset_version: str = "HotpotQA_dev_distractor_s2.12"
    seed: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.pool_id or not self.pool_id.strip():
            raise ValueError("CandidatePool 'pool_id' must be a non-empty string.")
        if not self.query_id or not self.query_id.strip():
            raise ValueError("CandidatePool 'query_id' must be a non-empty string.")
        if self.requested_k < 1:
            raise ValueError(f"CandidatePool 'requested_k' must be >= 1, got {self.requested_k}.")

        # Convert candidates to tuple if passed as list
        cand_tuple = tuple(self.candidates)
        object.__setattr__(self, "candidates", cand_tuple)
        
        # Verify achieved_k matches actual candidates count
        object.__setattr__(self, "achieved_k", len(cand_tuple))

        # Check for duplicate candidate IDs
        seen_ids = set()
        duplicates = []
        for c in cand_tuple:
            if c.candidate_id in seen_ids:
                duplicates.append(c.candidate_id)
            seen_ids.add(c.candidate_id)
        if duplicates:
            raise ValueError(
                f"CandidatePool contains duplicate candidate IDs: {duplicates}. "
                "Candidate pools must have unique candidate membership."
            )

        # Freeze metadata
        frozen_meta = freeze_value(dict(self.metadata) if isinstance(self.metadata, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "metadata", frozen_meta)

        # Calculate or verify deterministic content hash
        computed_hash = self.compute_content_hash(cand_tuple)
        if self.content_hash and self.content_hash != computed_hash:
            raise ValueError(
                f"Content hash mismatch for pool '{self.pool_id}'. "
                f"Provided: '{self.content_hash}', Computed: '{computed_hash}'."
            )
        object.__setattr__(self, "content_hash", computed_hash)

    @staticmethod
    def compute_content_hash(candidates: Sequence[Candidate]) -> str:
        """Computes deterministic SHA-256 fingerprint over ordered candidate representations."""
        canonical_payload = [c.to_canonical_dict() for c in candidates]
        serialized = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serializes candidate pool to a plain dictionary representation."""
        return {
            "pool_id": self.pool_id,
            "query_id": self.query_id,
            "query_text": self.query_text,
            "retriever_name": self.retriever_name,
            "requested_k": self.requested_k,
            "achieved_k": self.achieved_k,
            "pool_origin": self.pool_origin.value if isinstance(self.pool_origin, PoolOrigin) else str(self.pool_origin),
            "dataset_version": self.dataset_version,
            "seed": self.seed,
            "content_hash": self.content_hash,
            "metadata": unfreeze_value(self.metadata),
            "candidates": [c.to_dict() for c in self.candidates],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidatePool":
        """Reconstructs CandidatePool from a serialized dictionary record."""
        candidates = tuple(Candidate.from_dict(c) for c in data.get("candidates", []))
        origin_val = data.get("pool_origin", PoolOrigin.OBSERVATIONAL.value)
        pool_origin = PoolOrigin(origin_val) if origin_val in (p.value for p in PoolOrigin) else PoolOrigin.OBSERVATIONAL
        return cls(
            pool_id=data["pool_id"],
            query_id=data["query_id"],
            query_text=data.get("query_text", ""),
            retriever_name=data.get("retriever_name", "Unknown"),
            candidates=candidates,
            requested_k=data.get("requested_k", len(candidates)),
            achieved_k=data.get("achieved_k", len(candidates)),
            pool_origin=pool_origin,
            dataset_version=data.get("dataset_version", "HotpotQA_dev_distractor_s2.12"),
            seed=data.get("seed"),
            metadata=data.get("metadata", {}),
            content_hash=data.get("content_hash", ""),
        )
