"""Paired No-CE vs. CE evaluation orchestration and aggregation for Sprint 4.3.

Produces auditable per-query evaluation records and aggregate summaries:
- Consumes verified PairedSelectionResult instances from Sprint 4.2.
- Executes fair paired generation via BasePairedGenerator using identical GenerationConfig.
- Evaluates Exact Match (EM) and token-level F1 against gold reference answers.
- Guarantees strict provenance tracking and distinguishes valid vs. failed/incomplete pairs.
- Provides stratification by pre-reranking evidence coverage.
"""

from dataclasses import dataclass, field
import logging
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.exceptions import PairedSelectionError
from src.experiment.schema import freeze_value, unfreeze_value
from src.experiment.selection import PairedSelectionResult
from src.evaluation.answer_metrics import AnswerMetricResult, evaluate_answer
from src.evaluation.statistics import (
    compute_mcnemar_test,
    compute_paired_bootstrap_ci,
    compute_wilcoxon_signed_rank,
)
from src.generation.paired import BasePairedGenerator, BranchID, GenerationConfig, GenerationResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PairedEvaluationRecord:
    """Immutable audit record representing end-to-end paired evaluation for a single query."""
    query_id: str
    source_pool_id: str
    source_pool_hash: str
    retriever_name: str
    requested_k: int
    requested_n: int
    actual_candidate_count: int
    pool_origin: str
    coverage_pool: Optional[Any]
    coverage_no_ce: Optional[Any]
    coverage_ce: Optional[Any]
    no_ce_candidate_ids: Tuple[str, ...]
    no_ce_original_ranks: Tuple[int, ...]
    ce_candidate_ids: Tuple[str, ...]
    ce_original_ranks: Tuple[int, ...]
    ce_reranked_ranks: Tuple[int, ...]
    ce_scores: Tuple[float, ...]
    reranker_model_name: str
    generation_config_fingerprint_no_ce: str
    generation_config_fingerprint_ce: str
    no_ce_generation: Optional[GenerationResult]
    ce_generation: Optional[GenerationResult]
    no_ce_answer: str
    ce_answer: str
    gold_answers: Tuple[str, ...]
    no_ce_em: Optional[float]
    no_ce_f1: Optional[float]
    ce_em: Optional[float]
    ce_f1: Optional[float]
    delta_em: Optional[float]
    delta_f1: Optional[float]
    is_valid_pair: bool
    status: str
    failure_reason: Optional[str] = None
    warnings: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "no_ce_candidate_ids", tuple(self.no_ce_candidate_ids))
        object.__setattr__(self, "no_ce_original_ranks", tuple(self.no_ce_original_ranks))
        object.__setattr__(self, "ce_candidate_ids", tuple(self.ce_candidate_ids))
        object.__setattr__(self, "ce_original_ranks", tuple(self.ce_original_ranks))
        object.__setattr__(self, "ce_reranked_ranks", tuple(self.ce_reranked_ranks))
        object.__setattr__(self, "ce_scores", tuple(self.ce_scores))
        object.__setattr__(self, "gold_answers", tuple(self.gold_answers))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        frozen_meta = freeze_value(dict(self.metadata) if isinstance(self.metadata, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "metadata", frozen_meta)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes record to dictionary representation."""
        return {
            "query_id": self.query_id,
            "source_pool_id": self.source_pool_id,
            "source_pool_hash": self.source_pool_hash,
            "retriever_name": self.retriever_name,
            "requested_k": self.requested_k,
            "requested_n": self.requested_n,
            "actual_candidate_count": self.actual_candidate_count,
            "pool_origin": self.pool_origin,
            "coverage_pool": self.coverage_pool.to_dict() if hasattr(self.coverage_pool, "to_dict") else self.coverage_pool,
            "coverage_no_ce": self.coverage_no_ce.to_dict() if hasattr(self.coverage_no_ce, "to_dict") else self.coverage_no_ce,
            "coverage_ce": self.coverage_ce.to_dict() if hasattr(self.coverage_ce, "to_dict") else self.coverage_ce,
            "no_ce_candidate_ids": list(self.no_ce_candidate_ids),
            "no_ce_original_ranks": list(self.no_ce_original_ranks),
            "ce_candidate_ids": list(self.ce_candidate_ids),
            "ce_original_ranks": list(self.ce_original_ranks),
            "ce_reranked_ranks": list(self.ce_reranked_ranks),
            "ce_scores": list(self.ce_scores),
            "reranker_model_name": self.reranker_model_name,
            "generation_config_fingerprint_no_ce": self.generation_config_fingerprint_no_ce,
            "generation_config_fingerprint_ce": self.generation_config_fingerprint_ce,
            "no_ce_generation": self.no_ce_generation.to_dict() if self.no_ce_generation else None,
            "ce_generation": self.ce_generation.to_dict() if self.ce_generation else None,
            "no_ce_answer": self.no_ce_answer,
            "ce_answer": self.ce_answer,
            "gold_answers": list(self.gold_answers),
            "no_ce_em": round(self.no_ce_em, 4) if self.no_ce_em is not None else None,
            "no_ce_f1": round(self.no_ce_f1, 4) if self.no_ce_f1 is not None else None,
            "ce_em": round(self.ce_em, 4) if self.ce_em is not None else None,
            "ce_f1": round(self.ce_f1, 4) if self.ce_f1 is not None else None,
            "delta_em": round(self.delta_em, 4) if self.delta_em is not None else None,
            "delta_f1": round(self.delta_f1, 4) if self.delta_f1 is not None else None,
            "is_valid_pair": self.is_valid_pair,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "warnings": list(self.warnings),
            "metadata": unfreeze_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PairedEvaluationRecord":
        """Deserializes a record dictionary back into an immutable PairedEvaluationRecord."""
        return cls(
            query_id=data["query_id"],
            source_pool_id=data.get("source_pool_id", ""),
            source_pool_hash=data.get("source_pool_hash", ""),
            retriever_name=data.get("retriever_name", ""),
            requested_k=int(data.get("requested_k", 20)),
            requested_n=int(data.get("requested_n", 5)),
            actual_candidate_count=int(data.get("actual_candidate_count", 0)),
            pool_origin=data.get("pool_origin", "observational"),
            coverage_pool=data.get("coverage_pool"),
            coverage_no_ce=data.get("coverage_no_ce"),
            coverage_ce=data.get("coverage_ce"),
            no_ce_candidate_ids=tuple(data.get("no_ce_candidate_ids", ())),
            no_ce_original_ranks=tuple(data.get("no_ce_original_ranks", ())),
            ce_candidate_ids=tuple(data.get("ce_candidate_ids", ())),
            ce_original_ranks=tuple(data.get("ce_original_ranks", ())),
            ce_reranked_ranks=tuple(data.get("ce_reranked_ranks", ())),
            ce_scores=tuple(data.get("ce_scores", ())),
            reranker_model_name=data.get("reranker_model_name", ""),
            generation_config_fingerprint_no_ce=data.get("generation_config_fingerprint_no_ce", ""),
            generation_config_fingerprint_ce=data.get("generation_config_fingerprint_ce", ""),
            no_ce_generation=None,
            ce_generation=None,
            no_ce_answer=data.get("no_ce_answer", ""),
            ce_answer=data.get("ce_answer", ""),
            gold_answers=tuple(data.get("gold_answers", ())),
            no_ce_em=data.get("no_ce_em"),
            no_ce_f1=data.get("no_ce_f1"),
            ce_em=data.get("ce_em"),
            ce_f1=data.get("ce_f1"),
            delta_em=data.get("delta_em"),
            delta_f1=data.get("delta_f1"),
            is_valid_pair=bool(data.get("is_valid_pair", False)),
            status=data.get("status", "UNKNOWN"),
            failure_reason=data.get("failure_reason"),
            warnings=tuple(data.get("warnings", ())),
            metadata=data.get("metadata", {}),
        )


class PairedEvaluator:
    """Evaluates paired context selections by orchestrating generation and EM/F1 metrics."""

    def __init__(
        self,
        generator: BasePairedGenerator,
        generation_config: GenerationConfig,
    ):
        """Initializes PairedEvaluator.

        Args:
            generator: Concrete or injected BasePairedGenerator.
            generation_config: Standard GenerationConfig applied to both branches.
        """
        self.generator = generator
        self.config = generation_config
        self.config_fingerprint = generation_config.compute_fingerprint()

    def evaluate_paired_query(
        self,
        paired_selection: PairedSelectionResult,
        query_text: str,
        gold_answers: Union[str, Sequence[str]],
        run_id: Optional[str] = None,
        retriever_name: str = "Unknown",
        pool_origin: str = "observational",
        existing_no_ce_generation: Optional[GenerationResult] = None,
        existing_ce_generation: Optional[GenerationResult] = None,
    ) -> PairedEvaluationRecord:
        """Executes paired generation and evaluation for a single query.

        Args:
            paired_selection: Verified PairedSelectionResult from Sprint 4.2.
            query_text: Question text.
            gold_answers: Ground truth reference answer(s).
            run_id: Optional run identifier.
            retriever_name: First-stage retriever identifier.
            pool_origin: Provenance tag ('observational' or 'interventional').
            existing_no_ce_generation: Optional pre-existing successful No-CE GenerationResult to reuse.
            existing_ce_generation: Optional pre-existing successful CE GenerationResult to reuse.

        Returns:
            Immutable PairedEvaluationRecord.
        """
        # Normalize gold answers
        if isinstance(gold_answers, str):
            gold_tuple = (gold_answers,) if gold_answers.strip() else ()
        elif isinstance(gold_answers, (list, tuple, set)):
            gold_tuple = tuple(str(g).strip() for g in gold_answers if g is not None and str(g).strip())
        else:
            gold_tuple = ()

        # 1. Guard against pre-existing selection / CE failure
        if paired_selection.status == "CE_FAILURE" or paired_selection.ce_selection is None:
            return PairedEvaluationRecord(
                query_id=paired_selection.query_id,
                source_pool_id=paired_selection.source_pool_id,
                source_pool_hash=paired_selection.source_pool_hash,
                retriever_name=retriever_name,
                requested_k=paired_selection.requested_k,
                requested_n=paired_selection.requested_n,
                actual_candidate_count=paired_selection.actual_candidate_count,
                pool_origin=pool_origin,
                coverage_pool=paired_selection.coverage_pool,
                coverage_no_ce=paired_selection.coverage_no_ce,
                coverage_ce=paired_selection.coverage_ce,
                no_ce_candidate_ids=paired_selection.no_ce_candidate_ids,
                no_ce_original_ranks=paired_selection.no_ce_ranks,
                ce_candidate_ids=(),
                ce_original_ranks=(),
                ce_reranked_ranks=(),
                ce_scores=(),
                reranker_model_name=paired_selection.reranker_model_name,
                generation_config_fingerprint_no_ce="",
                generation_config_fingerprint_ce="",
                no_ce_generation=None,
                ce_generation=None,
                no_ce_answer="",
                ce_answer="",
                gold_answers=gold_tuple,
                no_ce_em=None,
                no_ce_f1=None,
                ce_em=None,
                ce_f1=None,
                delta_em=None,
                delta_f1=None,
                is_valid_pair=False,
                status="CE_FAILURE",
                failure_reason=paired_selection.failure_reason or "Cross-encoder selection failed prior to generation.",
            )

        # 2. Execute or reuse No-CE Generation
        can_reuse_no_ce = (
            existing_no_ce_generation is not None
            and existing_no_ce_generation.status == "SUCCESS"
            and existing_no_ce_generation.query_id == paired_selection.query_id
            and existing_no_ce_generation.config_fingerprint == self.config_fingerprint
            and (
                existing_no_ce_generation.source_pool_hash == paired_selection.source_pool_hash
                or existing_no_ce_generation.source_pool_id == paired_selection.source_pool_id
            )
            and tuple(existing_no_ce_generation.selected_candidate_ids) == tuple(paired_selection.no_ce_selection.get_candidate_ids())
        )
        if can_reuse_no_ce:
            logger.info(
                "[PairedEvaluator] Reusing pre-existing No-CE generation for query '%s' to conserve quota.",
                paired_selection.query_id,
            )
            no_ce_gen = existing_no_ce_generation
        else:
            no_ce_gen = self.generator.generate_branch(
                query=query_text,
                selection=paired_selection.no_ce_selection,
                config=self.config,
                branch_id=BranchID.NO_CE,
                run_id=run_id,
            )

        # 3. Execute or reuse CE Generation (short-circuit if No-CE failed to prevent wasting quota)
        can_reuse_ce = (
            existing_ce_generation is not None
            and existing_ce_generation.status == "SUCCESS"
            and existing_ce_generation.query_id == paired_selection.query_id
            and existing_ce_generation.config_fingerprint == self.config_fingerprint
            and (
                existing_ce_generation.source_pool_hash == paired_selection.source_pool_hash
                or existing_ce_generation.source_pool_id == paired_selection.source_pool_id
            )
            and tuple(existing_ce_generation.selected_candidate_ids) == tuple(paired_selection.ce_selection.get_candidate_ids())
        )
        if can_reuse_ce:
            logger.info(
                "[PairedEvaluator] Reusing pre-existing CE generation for query '%s' to conserve quota.",
                paired_selection.query_id,
            )
            ce_gen = existing_ce_generation
        elif no_ce_gen.status != "SUCCESS":
            ce_gen = GenerationResult(
                query_id=paired_selection.query_id,
                branch_id=BranchID.CE,
                generated_answer="",
                model_name=self.config.model_name,
                config_fingerprint=no_ce_gen.config_fingerprint,
                prompt_fingerprint="",
                source_pool_id=paired_selection.source_pool_id,
                source_pool_hash=paired_selection.source_pool_hash,
                selected_candidate_ids=tuple(paired_selection.ce_selection.get_candidate_ids()) if paired_selection.ce_selection else (),
                status="SKIPPED_DUE_TO_NO_CE_FAILURE",
                error_message=f"Branch CE skipped because No-CE branch failed with status '{no_ce_gen.status}'.",
            )
        else:
            ce_gen = self.generator.generate_branch(
                query=query_text,
                selection=paired_selection.ce_selection,
                config=self.config,
                branch_id=BranchID.CE,
                run_id=run_id,
            )

        # 4. Invariant: Identical generation configuration fingerprint
        if no_ce_gen.config_fingerprint != ce_gen.config_fingerprint:
            raise PairedSelectionError(
                f"Generation configuration divergence: No-CE has '{no_ce_gen.config_fingerprint}', "
                f"but CE has '{ce_gen.config_fingerprint}'."
            )

        # 5. Check generation statuses
        gen_failed = (no_ce_gen.status != "SUCCESS") or (ce_gen.status != "SUCCESS")
        failure_msg = None
        if gen_failed:
            errs = []
            if no_ce_gen.status != "SUCCESS":
                errs.append(f"No-CE: {no_ce_gen.status} ({no_ce_gen.error_message})")
            if ce_gen.status != "SUCCESS":
                errs.append(f"CE: {ce_gen.status} ({ce_gen.error_message})")
            failure_msg = "; ".join(errs)

        # 6. Check gold references presence
        if not gold_tuple:
            return PairedEvaluationRecord(
                query_id=paired_selection.query_id,
                source_pool_id=paired_selection.source_pool_id,
                source_pool_hash=paired_selection.source_pool_hash,
                retriever_name=retriever_name,
                requested_k=paired_selection.requested_k,
                requested_n=paired_selection.requested_n,
                actual_candidate_count=paired_selection.actual_candidate_count,
                pool_origin=pool_origin,
                coverage_pool=paired_selection.coverage_pool,
                coverage_no_ce=paired_selection.coverage_no_ce,
                coverage_ce=paired_selection.coverage_ce,
                no_ce_candidate_ids=paired_selection.no_ce_candidate_ids,
                no_ce_original_ranks=paired_selection.no_ce_ranks,
                ce_candidate_ids=paired_selection.ce_candidate_ids,
                ce_original_ranks=paired_selection.ce_original_ranks,
                ce_reranked_ranks=paired_selection.ce_reranked_ranks,
                ce_scores=paired_selection.ce_scores,
                reranker_model_name=paired_selection.reranker_model_name,
                generation_config_fingerprint_no_ce=no_ce_gen.config_fingerprint,
                generation_config_fingerprint_ce=ce_gen.config_fingerprint,
                no_ce_generation=no_ce_gen,
                ce_generation=ce_gen,
                no_ce_answer=no_ce_gen.generated_answer,
                ce_answer=ce_gen.generated_answer,
                gold_answers=(),
                no_ce_em=None,
                no_ce_f1=None,
                ce_em=None,
                ce_f1=None,
                delta_em=None,
                delta_f1=None,
                is_valid_pair=False,
                status="MISSING_REFERENCE",
                failure_reason="No gold reference answers provided for evaluation.",
            )

        if gen_failed:
            if no_ce_gen.status == "QUOTA_EXHAUSTED" or (ce_gen and ce_gen.status == "QUOTA_EXHAUSTED"):
                record_failure_status = "QUOTA_EXHAUSTED"
            elif no_ce_gen.status == "ATTEMPT_CEILING_EXCEEDED" or (ce_gen and ce_gen.status == "ATTEMPT_CEILING_EXCEEDED"):
                record_failure_status = "ATTEMPT_CEILING_EXCEEDED"
            else:
                record_failure_status = "GENERATION_ERROR"
            return PairedEvaluationRecord(
                query_id=paired_selection.query_id,
                source_pool_id=paired_selection.source_pool_id,
                source_pool_hash=paired_selection.source_pool_hash,
                retriever_name=retriever_name,
                requested_k=paired_selection.requested_k,
                requested_n=paired_selection.requested_n,
                actual_candidate_count=paired_selection.actual_candidate_count,
                pool_origin=pool_origin,
                coverage_pool=paired_selection.coverage_pool,
                coverage_no_ce=paired_selection.coverage_no_ce,
                coverage_ce=paired_selection.coverage_ce,
                no_ce_candidate_ids=paired_selection.no_ce_candidate_ids,
                no_ce_original_ranks=paired_selection.no_ce_ranks,
                ce_candidate_ids=paired_selection.ce_candidate_ids,
                ce_original_ranks=paired_selection.ce_original_ranks,
                ce_reranked_ranks=paired_selection.ce_reranked_ranks,
                ce_scores=paired_selection.ce_scores,
                reranker_model_name=paired_selection.reranker_model_name,
                generation_config_fingerprint_no_ce=no_ce_gen.config_fingerprint,
                generation_config_fingerprint_ce=ce_gen.config_fingerprint,
                no_ce_generation=no_ce_gen,
                ce_generation=ce_gen,
                no_ce_answer=no_ce_gen.generated_answer,
                ce_answer=ce_gen.generated_answer,
                gold_answers=gold_tuple,
                no_ce_em=None,
                no_ce_f1=None,
                ce_em=None,
                ce_f1=None,
                delta_em=None,
                delta_f1=None,
                is_valid_pair=False,
                status=record_failure_status,
                failure_reason=failure_msg,
            )

        # 7. Evaluate Answer Metrics
        eval_no_ce = evaluate_answer(no_ce_gen.generated_answer, gold_tuple)
        eval_ce = evaluate_answer(ce_gen.generated_answer, gold_tuple)

        delta_em = eval_ce.exact_match - eval_no_ce.exact_match
        delta_f1 = eval_ce.token_f1 - eval_no_ce.token_f1

        overall_status = "SUCCESS"
        if paired_selection.status in ("STARVED", "EMPTY_POOL"):
            overall_status = paired_selection.status

        return PairedEvaluationRecord(
            query_id=paired_selection.query_id,
            source_pool_id=paired_selection.source_pool_id,
            source_pool_hash=paired_selection.source_pool_hash,
            retriever_name=retriever_name,
            requested_k=paired_selection.requested_k,
            requested_n=paired_selection.requested_n,
            actual_candidate_count=paired_selection.actual_candidate_count,
            pool_origin=pool_origin,
            coverage_pool=paired_selection.coverage_pool,
            coverage_no_ce=paired_selection.coverage_no_ce,
            coverage_ce=paired_selection.coverage_ce,
            no_ce_candidate_ids=paired_selection.no_ce_candidate_ids,
            no_ce_original_ranks=paired_selection.no_ce_ranks,
            ce_candidate_ids=paired_selection.ce_candidate_ids,
            ce_original_ranks=paired_selection.ce_original_ranks,
            ce_reranked_ranks=paired_selection.ce_reranked_ranks,
            ce_scores=paired_selection.ce_scores,
            reranker_model_name=paired_selection.reranker_model_name,
            generation_config_fingerprint_no_ce=no_ce_gen.config_fingerprint,
            generation_config_fingerprint_ce=ce_gen.config_fingerprint,
            no_ce_generation=no_ce_gen,
            ce_generation=ce_gen,
            no_ce_answer=no_ce_gen.generated_answer,
            ce_answer=ce_gen.generated_answer,
            gold_answers=gold_tuple,
            no_ce_em=eval_no_ce.exact_match,
            no_ce_f1=eval_no_ce.token_f1,
            ce_em=eval_ce.exact_match,
            ce_f1=eval_ce.token_f1,
            delta_em=delta_em,
            delta_f1=delta_f1,
            is_valid_pair=True,
            status=overall_status,
            failure_reason=None,
        )


@dataclass(frozen=True)
class PairedEvaluationSummary:
    """Immutable aggregation summary of completed paired evaluation records."""
    total_records: int
    valid_pairs: int
    failed_pairs: int
    mean_no_ce_em: Optional[float]
    mean_no_ce_f1: Optional[float]
    mean_ce_em: Optional[float]
    mean_ce_f1: Optional[float]
    mean_delta_em: Optional[float]
    mean_delta_f1: Optional[float]
    stratified_by_coverage: Mapping[str, Dict[str, Any]]
    is_synthetic: bool = False
    median_delta_f1: Optional[float] = None
    mcnemar_em: Optional[Mapping[str, Any]] = None
    wilcoxon_f1: Optional[Mapping[str, Any]] = None
    bootstrap_ci_delta_em: Optional[Mapping[str, Any]] = None
    bootstrap_ci_delta_f1: Optional[Mapping[str, Any]] = None
    exclusion_reasons: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.mcnemar_em is not None and not isinstance(self.mcnemar_em, MappingProxyType):
            object.__setattr__(self, "mcnemar_em", freeze_value(dict(self.mcnemar_em)))
        if self.wilcoxon_f1 is not None and not isinstance(self.wilcoxon_f1, MappingProxyType):
            object.__setattr__(self, "wilcoxon_f1", freeze_value(dict(self.wilcoxon_f1)))
        if self.bootstrap_ci_delta_em is not None and not isinstance(self.bootstrap_ci_delta_em, MappingProxyType):
            object.__setattr__(self, "bootstrap_ci_delta_em", freeze_value(dict(self.bootstrap_ci_delta_em)))
        if self.bootstrap_ci_delta_f1 is not None and not isinstance(self.bootstrap_ci_delta_f1, MappingProxyType):
            object.__setattr__(self, "bootstrap_ci_delta_f1", freeze_value(dict(self.bootstrap_ci_delta_f1)))
        if not isinstance(self.exclusion_reasons, MappingProxyType):
            object.__setattr__(self, "exclusion_reasons", freeze_value(dict(self.exclusion_reasons)))
        if not isinstance(self.metadata, MappingProxyType):
            object.__setattr__(self, "metadata", freeze_value(dict(self.metadata)))

    def to_dict(self) -> Dict[str, Any]:
        """Serializes summary to dictionary representation."""
        return {
            "total_records": self.total_records,
            "valid_pairs": self.valid_pairs,
            "failed_pairs": self.failed_pairs,
            "mean_no_ce_em": round(self.mean_no_ce_em, 4) if self.mean_no_ce_em is not None else None,
            "mean_no_ce_f1": round(self.mean_no_ce_f1, 4) if self.mean_no_ce_f1 is not None else None,
            "mean_ce_em": round(self.mean_ce_em, 4) if self.mean_ce_em is not None else None,
            "mean_ce_f1": round(self.mean_ce_f1, 4) if self.mean_ce_f1 is not None else None,
            "mean_delta_em": round(self.mean_delta_em, 4) if self.mean_delta_em is not None else None,
            "mean_delta_f1": round(self.mean_delta_f1, 4) if self.mean_delta_f1 is not None else None,
            "median_delta_f1": round(self.median_delta_f1, 4) if self.median_delta_f1 is not None else None,
            "mcnemar_em": unfreeze_value(self.mcnemar_em) if self.mcnemar_em else None,
            "wilcoxon_f1": unfreeze_value(self.wilcoxon_f1) if self.wilcoxon_f1 else None,
            "bootstrap_ci_delta_em": unfreeze_value(self.bootstrap_ci_delta_em) if self.bootstrap_ci_delta_em else None,
            "bootstrap_ci_delta_f1": unfreeze_value(self.bootstrap_ci_delta_f1) if self.bootstrap_ci_delta_f1 else None,
            "exclusion_reasons": unfreeze_value(self.exclusion_reasons),
            "stratified_by_coverage": unfreeze_value(self.stratified_by_coverage),
            "is_synthetic": self.is_synthetic,
            "metadata": unfreeze_value(self.metadata),
        }


def aggregate_paired_records(
    records: Sequence[PairedEvaluationRecord],
    is_synthetic: bool = False,
    seed: int = 42,
    num_bootstrap: int = 2000,
) -> PairedEvaluationSummary:
    """Aggregates paired evaluation records, computing paired inferential statistics."""
    total = len(records)
    valid = [r for r in records if r.is_valid_pair]
    failed = total - len(valid)

    # Count exclusion reasons
    exclusion_reasons: Dict[str, int] = {}
    for r in records:
        if not r.is_valid_pair:
            reason = r.status or "UNKNOWN"
            exclusion_reasons[reason] = exclusion_reasons.get(reason, 0) + 1

    if not valid:
        return PairedEvaluationSummary(
            total_records=total,
            valid_pairs=0,
            failed_pairs=failed,
            mean_no_ce_em=None,
            mean_no_ce_f1=None,
            mean_ce_em=None,
            mean_ce_f1=None,
            mean_delta_em=None,
            mean_delta_f1=None,
            stratified_by_coverage=freeze_value({}),
            is_synthetic=is_synthetic,
            exclusion_reasons=freeze_value(exclusion_reasons),
        )

    no_ce_ems = [r.no_ce_em for r in valid if r.no_ce_em is not None]
    no_ce_f1s = [r.no_ce_f1 for r in valid if r.no_ce_f1 is not None]
    ce_ems = [r.ce_em for r in valid if r.ce_em is not None]
    ce_f1s = [r.ce_f1 for r in valid if r.ce_f1 is not None]
    delta_ems = [r.delta_em for r in valid if r.delta_em is not None]
    delta_f1s = [r.delta_f1 for r in valid if r.delta_f1 is not None]

    mean_no_ce_em = sum(no_ce_ems) / len(no_ce_ems) if no_ce_ems else 0.0
    mean_no_ce_f1 = sum(no_ce_f1s) / len(no_ce_f1s) if no_ce_f1s else 0.0
    mean_ce_em = sum(ce_ems) / len(ce_ems) if ce_ems else 0.0
    mean_ce_f1 = sum(ce_f1s) / len(ce_f1s) if ce_f1s else 0.0
    mean_delta_em = sum(delta_ems) / len(delta_ems) if delta_ems else 0.0
    mean_delta_f1 = sum(delta_f1s) / len(delta_f1s) if delta_f1s else 0.0

    # Inferential statistics
    mcnemar_res = compute_mcnemar_test(no_ce_ems, ce_ems)
    wilcoxon_res = compute_wilcoxon_signed_rank(no_ce_f1s, ce_f1s)
    boot_ci_em = compute_paired_bootstrap_ci(delta_ems, num_replicates=num_bootstrap, seed=seed)
    boot_ci_f1 = compute_paired_bootstrap_ci(delta_f1s, num_replicates=num_bootstrap, seed=seed)

    # Stratify by pre-reranking evidence coverage
    strata: Dict[str, List[PairedEvaluationRecord]] = {}
    for r in valid:
        cov_key = "unknown"
        if r.coverage_pool is not None:
            if hasattr(r.coverage_pool, "total_required_evidence"):
                m = r.coverage_pool.total_required_evidence
                k = r.coverage_pool.matched_required_evidence
                cov_key = f"{k}/{m}"
            elif isinstance(r.coverage_pool, dict) and "total_required_evidence" in r.coverage_pool:
                m = r.coverage_pool["total_required_evidence"]
                k = r.coverage_pool["matched_required_evidence"]
                cov_key = f"{k}/{m}"
        if cov_key not in strata:
            strata[cov_key] = []
        strata[cov_key].append(r)

    stratified_summary: Dict[str, Dict[str, Any]] = {}
    for cov_key, sub_records in strata.items():
        sub_valid = [r for r in sub_records if r.delta_em is not None and r.delta_f1 is not None]
        if sub_valid:
            sub_no_ce_em = sum(r.no_ce_em for r in sub_valid if r.no_ce_em is not None) / len(sub_valid)
            sub_ce_em = sum(r.ce_em for r in sub_valid if r.ce_em is not None) / len(sub_valid)
            sub_delta_em = sum(r.delta_em for r in sub_valid if r.delta_em is not None) / len(sub_valid)
            sub_delta_f1 = sum(r.delta_f1 for r in sub_valid if r.delta_f1 is not None) / len(sub_valid)
            stratified_summary[cov_key] = {
                "count": len(sub_valid),
                "mean_no_ce_em": round(sub_no_ce_em, 4),
                "mean_ce_em": round(sub_ce_em, 4),
                "mean_delta_em": round(sub_delta_em, 4),
                "mean_delta_f1": round(sub_delta_f1, 4),
            }

    return PairedEvaluationSummary(
        total_records=total,
        valid_pairs=len(valid),
        failed_pairs=failed,
        mean_no_ce_em=mean_no_ce_em,
        mean_no_ce_f1=mean_no_ce_f1,
        mean_ce_em=mean_ce_em,
        mean_ce_f1=mean_ce_f1,
        mean_delta_em=mean_delta_em,
        mean_delta_f1=mean_delta_f1,
        stratified_by_coverage=freeze_value(stratified_summary),
        is_synthetic=is_synthetic,
        median_delta_f1=wilcoxon_res.get("median_delta_f1"),
        mcnemar_em=freeze_value(mcnemar_res),
        wilcoxon_f1=freeze_value(wilcoxon_res),
        bootstrap_ci_delta_em=freeze_value(boot_ci_em),
        bootstrap_ci_delta_f1=freeze_value(boot_ci_f1),
        exclusion_reasons=freeze_value(exclusion_reasons),
    )
