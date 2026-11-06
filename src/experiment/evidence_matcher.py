"""Operational evidence matching and coverage evaluation engine for Sprint 3.

Adheres strictly to the frozen Sprint 2 evidence contract:
- Evidence unit is (document_id, sentence_id).
- Matching requires complete containment under approved whitespace normalization (e_i ⊆ c_j).
- Partial sentence matches do NOT count as complete matches.
- Duplicate evidence occurrences across multiple candidate chunks do NOT inflate coverage.
- Operates on exact integer counts and exact ratios (k / m).
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from src.experiment.schema import Candidate, CandidatePool


def normalize_whitespace(text: str) -> str:
    """Applies the approved Sprint 2 whitespace normalization to text."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class CoverageResult:
    """Exact evidence coverage result for a pre-reranking candidate pool."""
    query_id: str
    total_required_evidence: int             # Denominator m
    matched_required_evidence: int           # Numerator k
    achieved_coverage: float                 # Exact ratio k / m
    matched_evidence_ids: Tuple[str, ...]
    unmatched_evidence_ids: Tuple[str, ...]
    evidence_to_ranks: Mapping[str, Tuple[int, ...]]  # Maps evidence_id -> tuple of 1-based ranks
    is_complete: bool                        # k == m and m > 0
    is_zero: bool                            # k == 0
    is_partial: bool                         # 0 < k < m
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes coverage result to a dictionary."""
        return {
            "query_id": self.query_id,
            "total_required_evidence": self.total_required_evidence,
            "matched_required_evidence": self.matched_required_evidence,
            "achieved_coverage": round(self.achieved_coverage, 6),
            "matched_evidence_ids": list(self.matched_evidence_ids),
            "unmatched_evidence_ids": list(self.unmatched_evidence_ids),
            "evidence_to_ranks": {k: list(v) for k, v in self.evidence_to_ranks.items()},
            "is_complete": self.is_complete,
            "is_zero": self.is_zero,
            "is_partial": self.is_partial,
            "diagnostics": dict(self.diagnostics),
        }


class EvidenceMatcher:
    """Matches gold evidence units against candidate passages and calculates exact coverage."""

    def __init__(self, evidence_lookup: Optional[Dict[str, List[Dict[str, Any]]]] = None):
        """Initializes EvidenceMatcher with an optional pre-loaded evidence lookup.

        Args:
            evidence_lookup: Dict mapping question_id -> list of gold evidence unit dicts.
        """
        self._evidence_by_query: Dict[str, List[Dict[str, Any]]] = evidence_lookup or {}

    @classmethod
    def from_jsonl(cls, required_evidence_path: Union[str, Path]) -> "EvidenceMatcher":
        """Loads required evidence units from required_evidence.jsonl into memory.

        Args:
            required_evidence_path: Path to required_evidence.jsonl artifact.

        Returns:
            EvidenceMatcher instance indexed by question_id.
        """
        p = Path(required_evidence_path)
        if not p.exists():
            raise FileNotFoundError(f"Required evidence file not found at: {p}")

        lookup: Dict[str, List[Dict[str, Any]]] = {}
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                record = json.loads(line_str)
                q_id = record["question_id"]
                if q_id not in lookup:
                    lookup[q_id] = []
                lookup[q_id].append(record)

        return cls(evidence_lookup=lookup)

    def register_query_evidence(self, query_id: str, evidence_units: List[Dict[str, Any]]) -> None:
        """Dynamically registers gold evidence units for a specific query."""
        self._evidence_by_query[query_id] = evidence_units

    @staticmethod
    def match_sentence_in_text(gold_sentence: str, candidate_text: str) -> bool:
        """Tests complete containment of a canonical sentence in candidate text.

        Uses approved whitespace normalization. Partial matches do not count.

        Args:
            gold_sentence: Canonical sentence text from required evidence.
            candidate_text: Text chunk of the candidate passage.

        Returns:
            bool: True if and only if normalized gold_sentence is completely contained.
        """
        norm_gold = normalize_whitespace(gold_sentence)
        norm_cand = normalize_whitespace(candidate_text)

        if not norm_gold or not norm_cand:
            return False

        return norm_gold in norm_cand

    def evaluate_candidates(
        self,
        query_id: str,
        candidates: Sequence[Any],
        evidence_units: Optional[Sequence[Dict[str, Any]]] = None
    ) -> CoverageResult:
        """Evaluates exact evidence coverage for a specific sequence of candidates.

        Supports evaluating pre-reranking pools as well as selected contexts (No-CE and CE).

        Args:
            query_id: ID of the query being evaluated.
            candidates: Sequence of Candidate, RerankedCandidate, or compatible objects.
            evidence_units: Optional explicit list of evidence units. If None,
                            fetches from internal lookup for query_id.

        Returns:
            CoverageResult containing exact numerator, denominator, and diagnostics.
        """
        # Resolve required evidence units
        if evidence_units is None:
            gold_units = self._evidence_by_query.get(query_id, [])
        else:
            gold_units = list(evidence_units)

        total_m = len(gold_units)
        if total_m == 0:
            # Degenerate case: no required evidence units annotated
            return CoverageResult(
                query_id=query_id,
                total_required_evidence=0,
                matched_required_evidence=0,
                achieved_coverage=0.0,
                matched_evidence_ids=(),
                unmatched_evidence_ids=(),
                evidence_to_ranks={},
                is_complete=False,
                is_zero=True,
                is_partial=False,
                diagnostics={"warning": "ZERO_EVIDENCE_DENOMINATOR"},
            )

        matched_evidence_ids: Set[str] = set()
        unmatched_evidence_ids: Set[str] = set()
        evidence_to_ranks: Dict[str, List[int]] = {}
        candidate_match_counts: Dict[str, int] = {c.candidate_id: 0 for c in candidates}

        for ev in gold_units:
            ev_id = ev.get("evidence_id") or f"{query_id}_s{ev.get('sentence_id')}"
            ev_text = ev.get("text", "")

            matched_in_ranks: List[int] = []

            for cand in candidates:
                # Complete containment check under whitespace normalization
                if self.match_sentence_in_text(ev_text, cand.text):
                    rank = getattr(
                        cand,
                        "reranked_rank",
                        getattr(cand, "retrieval_rank", getattr(cand, "original_rank", 1)),
                    )
                    matched_in_ranks.append(rank)
                    candidate_match_counts[cand.candidate_id] += 1

            if matched_in_ranks:
                matched_evidence_ids.add(ev_id)
                evidence_to_ranks[ev_id] = sorted(matched_in_ranks)
            else:
                unmatched_evidence_ids.add(ev_id)

        matched_k = len(matched_evidence_ids)
        coverage_ratio = matched_k / total_m

        is_complete = (matched_k == total_m)
        is_zero = (matched_k == 0)
        is_partial = (0 < matched_k < total_m)

        diagnostics = {
            "duplicate_match_occurrences": sum(len(ranks) - 1 for ranks in evidence_to_ranks.values()),
            "candidate_match_counts": candidate_match_counts,
        }

        return CoverageResult(
            query_id=query_id,
            total_required_evidence=total_m,
            matched_required_evidence=matched_k,
            achieved_coverage=coverage_ratio,
            matched_evidence_ids=tuple(sorted(matched_evidence_ids)),
            unmatched_evidence_ids=tuple(sorted(unmatched_evidence_ids)),
            evidence_to_ranks={k: tuple(v) for k, v in evidence_to_ranks.items()},
            is_complete=is_complete,
            is_zero=is_zero,
            is_partial=is_partial,
            diagnostics=diagnostics,
        )

    def evaluate_context(
        self,
        selection: Any,
        evidence_units: Optional[Sequence[Dict[str, Any]]] = None
    ) -> CoverageResult:
        """Evaluates exact evidence coverage for a ContextSelection."""
        return self.evaluate_candidates(
            query_id=selection.query_id,
            candidates=selection.selected_candidates,
            evidence_units=evidence_units,
        )

    def evaluate_pool(
        self,
        pool: CandidatePool,
        evidence_units: Optional[Sequence[Dict[str, Any]]] = None
    ) -> CoverageResult:
        """Evaluates exact evidence coverage for a candidate pool.

        Args:
            pool: The CandidatePool to evaluate.
            evidence_units: Optional explicit list of evidence units. If None,
                            fetches from internal lookup for pool.query_id.

        Returns:
            CoverageResult containing exact numerator, denominator, and diagnostics.
        """
        return self.evaluate_candidates(
            query_id=pool.query_id,
            candidates=pool.candidates,
            evidence_units=evidence_units,
        )

