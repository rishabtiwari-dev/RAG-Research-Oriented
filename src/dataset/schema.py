"""Canonical data models and schemas for Sprint 2: Dataset + Evidence Model.

Strictly adheres to frozen Sprint 1 and Sprint 2 research specifications.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CanonicalSentence:
    """Represents a single sentence within a corpus document."""
    sentence_id: int
    text: str
    char_start: Optional[int] = None
    char_end: Optional[int] = None


@dataclass
class CanonicalCorpusDocument:
    """Represents a normalized document/article in the retrieval corpus."""
    document_id: str
    title: str
    sentences: List[CanonicalSentence]
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RequiredEvidenceUnit:
    """Represents an atomic gold evidence unit (document_id, sentence_id)."""
    evidence_id: str
    question_id: str
    document_id: str
    document_title: str
    sentence_id: int
    text: str
    source_annotation: str = "supporting_fact"


@dataclass
class CanonicalQuestion:
    """Canonical question record."""
    question_id: str
    question: str
    answer: str
    dataset: str
    split: str
    question_type: str
    difficulty_level: str
    evidence_count: int
    evidence_ids: List[str]
    eligibility_status: str


@dataclass
class EvidenceToCorpusMapping:
    """Deterministic mapping record from gold evidence to corpus text."""
    question_id: str
    evidence_id: str
    document_id: str
    sentence_id: int
    canonical_text: str
    char_start: int
    char_end: int
    mapping_status: str  # EXACT_MATCH, NORMALIZED_MATCH, MISMATCH


@dataclass
class EligibilityRecord:
    """Eligibility record defining population inclusion per S2.10."""
    question_id: str
    eligible: bool
    reason_codes: List[str]
    evidence_count: int
    mapping_valid: bool
    candidate_feasibility: str
    annotation_flags: List[str]
    feasible_coverage_levels: List[float]


@dataclass
class AnnotationAuditRecord:
    """Audit record evaluating annotation completeness and ambiguity per S2.9."""
    question_id: str
    evidence_count: int
    evidence_documents: int
    flags: List[str]
    manual_review_required: bool
    notes: Optional[str] = None


@dataclass
class DistractorAuditRecord:
    """Audit record evaluating non-gold candidate properties per S2.7."""
    question_id: str
    num_context_documents: int
    num_gold_documents: int
    num_distractor_documents: int
    num_context_sentences: int
    num_gold_sentences: int
    num_distractor_sentences: int
    distractor_sentence_rate: float
    distractor_document_titles: List[str]


@dataclass
class LeakageAuditRecord:
    """Audit record verifying information boundary compliance per S2.11."""
    question_id: str
    class_a_public_input_clean: bool
    class_b_gold_supervision_isolated: bool
    model_facing_id_safe: bool
    no_answer_in_prompts: bool
    leakage_level: str = "L0"
