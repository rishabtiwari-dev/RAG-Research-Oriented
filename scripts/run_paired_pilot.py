"""End-to-End Paired Pilot Runner for Sprint 4.4.

Executes the integrated research pipeline across the frozen HotpotQA pilot manifest:
1. Observational first-stage retrieval (BM25 over 66,576 canonical documents, K=20).
2. Immutable CandidatePool construction and snapshotting (ExperimentalController).
3. Exact pre-reranking evidence coverage calculation (EvidenceMatcher).
4. Track A (Rank-Region) and Track B (Spacing/Span) distribution metrics computation.
5. Real neural Cross-Encoder scoring (cross-encoder/ms-marco-MiniLM-L-6-v2).
6. Paired context selection (No-CE top-N vs. CE top-N, N=5).
7. Real LLM generation (gemini-3.8-flash) with identical decoding configuration.
8. Answer evaluation (Exact Match & token-level F1).
9. Full audit persistence and aggregation with pre-reranking coverage stratification.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.loader import Document
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.reranker import CrossEncoderReranker, DEFAULT_CROSS_ENCODER_MODEL
from src.experiment.controller import ExperimentalController
from src.experiment.config import ControllerConfig
from src.experiment.evidence_matcher import EvidenceMatcher
from src.experiment.pool_store import PoolStore
from src.experiment.distribution import compute_distribution_metrics
from src.experiment.selection import PairedContextSelector, PairedSelectionResult
from src.generation.attempt_budget import AttemptBudget
from src.generation.paired import GenerationConfig, GenerationResult, PairedGenerator
from src.generation.profile import ProfileManager, compute_cost_usd, mask_credential
from src.evaluation.paired_evaluator import PairedEvaluator, PairedEvaluationRecord, aggregate_paired_records
from src.exceptions import AuthenticationError
from src.experiment.resumption import (
    ResumptionManager,
    RunConfiguration,
    sanitize_and_load_records,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("run_paired_pilot")


class CorpusDocumentStore:
    """In-memory document store loaded from canonical corpus_documents.jsonl for BM25."""

    def __init__(self, corpus_path: Path):
        self.corpus_path = corpus_path
        self._docs: Optional[List[Document]] = None

    def get_all_documents(self) -> List[Document]:
        if self._docs is None:
            logger.info("Loading canonical corpus documents from %s...", self.corpus_path)
            docs = []
            with open(self.corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    docs.append(Document(
                        page_content=data["text"],
                        metadata={
                            "document_id": data["document_id"],
                            "title": data.get("title", ""),
                            "filename": data["document_id"],
                        }
                    ))
            self._docs = docs
            logger.info("Loaded %d documents into memory.", len(docs))
        return self._docs

    def count(self) -> int:
        return len(self.get_all_documents())


def audit_distribution_metrics(
    records: Sequence[PairedEvaluationRecord],
    pools: Dict[str, Any],
) -> Dict[str, Any]:
    """Conducts forensic Track A and Track B distribution feasibility audit."""
    total_queries = len(records)
    valid_pairs = sum(1 for r in records if r.is_valid_pair)

    # Pre-reranking coverage distribution
    coverage_counts: Dict[str, int] = {}
    starvation_count = 0

    # Track A placement counts
    track_a_head_counts = 0
    track_a_mid_counts = 0
    track_a_tail_counts = 0

    # Track B spacing counts & undefined reasons
    track_b_defined_count = 0
    track_b_undefined_counts: Dict[str, int] = {}
    spans: List[int] = []

    for r in records:
        pool_info = pools.get(r.query_id)
        if not pool_info:
            continue

        cov = pool_info["coverage"]
        dist = pool_info["distribution"]
        if pool_info["is_starved"]:
            starvation_count += 1

        cov_str = f"{cov['matched_required_evidence']}/{cov['total_required_evidence']}"
        coverage_counts[cov_str] = coverage_counts.get(cov_str, 0) + 1

        track_a_head_counts += dist.get("head_count", 0)
        track_a_mid_counts += dist.get("mid_count", 0)
        track_a_tail_counts += dist.get("tail_count", 0)

        if dist.get("span_defined"):
            track_b_defined_count += 1
            if dist.get("evidence_span") is not None:
                spans.append(dist["evidence_span"])
        else:
            reason = dist.get("undefined_reason", "UNKNOWN")
            track_b_undefined_counts[reason] = track_b_undefined_counts.get(reason, 0) + 1

    return {
        "total_queries": total_queries,
        "valid_pairs": valid_pairs,
        "starved_pools": starvation_count,
        "starvation_rate": round(starvation_count / max(1, total_queries), 4),
        "pre_reranking_coverage_counts": dict(sorted(coverage_counts.items())),
        "track_a_placement": {
            "head_total": track_a_head_counts,
            "mid_total": track_a_mid_counts,
            "tail_total": track_a_tail_counts,
            "total_matched_units": track_a_head_counts + track_a_mid_counts + track_a_tail_counts,
        },
        "track_b_spacing": {
            "defined_count": track_b_defined_count,
            "defined_rate": round(track_b_defined_count / max(1, total_queries), 4),
            "undefined_counts_by_reason": track_b_undefined_counts,
            "mean_span": round(sum(spans) / len(spans), 2) if spans else None,
            "min_span": min(spans) if spans else None,
            "max_span": max(spans) if spans else None,
        },
    }


def run_pipeline(
    manifest_path: Path,
    limit: Optional[int] = None,
    offset: int = 0,
    k: int = 20,
    n: int = 5,
    run_id: Optional[str] = None,
    output_dir: Path = Path("data/pilot/runs"),
    delay_seconds: float = 1.0,
    use_fake_generator: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    recovery_policy: str = "skip_valid_only",
    provider: str = "gemini",
    model_name: Optional[str] = None,
    profile_name: str = "default",
    batch_size: Optional[int] = 5,
    batch_number: int = 1,
    max_http_attempts: Optional[int] = None,
    http_timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Executes end-to-end paired pilot pipeline with crash-safe query-level resumption."""
    load_dotenv()
    if http_timeout is not None:
        os.environ["GEMINI_HTTP_TIMEOUT_SECONDS"] = str(http_timeout)

    # 1. Resolve and preflight-check API profile
    target_model = model_name or "gemini-3.8-flash"
    resolved_profile = ProfileManager.resolve_profile(profile_name, expected_model=target_model)
    if provider == "gemini" and not use_fake_generator and not dry_run:
        readiness = ProfileManager.verify_profile_readiness(resolved_profile, expected_model=target_model)
        if readiness["status"] != "READY":
            logger.error("[run_paired_pilot] Profile '%s' preflight failure: %s", profile_name, readiness.get("error"))
            raise AuthenticationError(readiness.get("error", f"Profile '{profile_name}' credentials missing or invalid"))

    # Load manifest
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    questions = manifest["questions"][offset:]
    if limit is not None:
        questions = questions[:limit]

    total_q = len(questions)
    now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    active_run_id = run_id or f"pilot_{k}k_{n}n_{now_str}"
    run_dir = output_dir / active_run_id
    if not dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)

    # Setup generation configuration
    gen_config = GenerationConfig(
        provider=provider,
        model_name=target_model,
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": resolved_profile.profile_name} if provider == "gemini" else {},
    )

    # 2. Resumption and execution state validation
    run_cfg = RunConfiguration(
        run_id=active_run_id,
        manifest_path=str(manifest_path),
        manifest_fingerprint=manifest.get("manifest_fingerprint"),
        seed=manifest.get("seed", 42),
        k=k,
        n=n,
        retriever_name="BM25Retriever",
        cross_encoder_model=DEFAULT_CROSS_ENCODER_MODEL,
        generation_provider=gen_config.provider,
        generation_model=gen_config.model_name,
        generation_config_fingerprint=gen_config.compute_fingerprint(),
        created_at=datetime.now(timezone.utc).isoformat(),
        api_profile=resolved_profile.profile_name,
    )
    res_manager = ResumptionManager(
        run_dir=run_dir,
        expected_config=run_cfg,
        recovery_policy=recovery_policy,
    )
    res_manager.validate_or_init_run(allow_resume=resume, overwrite=overwrite, is_dry_run=dry_run)
    plan = res_manager.build_plan(questions)

    # Determine candidate workload queries to run in this batch
    workload_qids = [qid for qid in (plan.queries_to_reprocess + plan.queries_to_execute)]
    if batch_size is not None and batch_size > 0:
        active_batch_qids = set(workload_qids[:batch_size])
        batch_target_count = min(batch_size, len(workload_qids))
    else:
        active_batch_qids = set(workload_qids)
        batch_target_count = len(workload_qids)

    logger.info("Initializing Pilot Run '%s' (k=%d, n=%d, profile=%s, batch=%d, batch_size=%s)...\n%s",
                active_run_id, k, n, resolved_profile.profile_name, batch_number, batch_size, plan.summary_table())

    if dry_run:
        logger.info("[Dry-Run] Plan verified. Exiting without execution.")
        selected_batch_list = (
            [qid for qid in workload_qids[:batch_size]]
            if (batch_size is not None and batch_size > 0)
            else list(workload_qids)
        )
        return {
            "status": "DRY_RUN",
            "run_id": active_run_id,
            "profile": resolved_profile.to_sanitized_dict(),
            "batch_number": batch_number,
            "batch_size": batch_size,
            "queries_in_batch_count": len(active_batch_qids),
            "active_batch_qids": selected_batch_list,
            "queries_to_reprocess": plan.queries_to_reprocess,
            "queries_to_skip": plan.queries_to_skip,
            "summary_table": plan.summary_table(),
            "queries_to_skip_count": len(plan.queries_to_skip),
            "queries_to_reprocess_count": len(plan.queries_to_reprocess),
            "queries_to_execute_count": len(plan.queries_to_execute),
        }

    # 3. Setup EvidenceMatcher
    evidence_path = Path("data/dataset_preparation/evidence/required_evidence.jsonl")
    evidence_matcher = EvidenceMatcher.from_jsonl(evidence_path)

    # 4. Setup BM25 Retriever
    corpus_path = Path("data/dataset_preparation/corpus/corpus_documents.jsonl")
    doc_store = CorpusDocumentStore(corpus_path)
    bm25 = BM25Retriever(vector_store=doc_store, top_k=k)
    t_bm25_start = time.perf_counter()
    bm25.rebuild_corpus()
    bm25_build_time = time.perf_counter() - t_bm25_start
    logger.info("BM25 corpus built in %.2f seconds.", bm25_build_time)

    # 5. Setup ExperimentalController
    ctrl_config = ControllerConfig(
        k=k,
        n=n,
        retriever_type="bm25",
        seed=manifest.get("seed", 42),
        output_dir=str(run_dir / "pools"),
        allow_starvation=True,
        overwrite=True,
    )
    pool_store = PoolStore(base_dir=str(run_dir / "pools"))
    controller = ExperimentalController(
        config=ctrl_config,
        retriever=bm25,
        evidence_matcher=evidence_matcher,
        pool_store=pool_store,
        run_id=active_run_id,
    )

    # 6. Setup Cross-Encoder Reranker
    reranker = CrossEncoderReranker(model_name=DEFAULT_CROSS_ENCODER_MODEL)
    t_ce_load = time.perf_counter()
    reranker.load_model()
    ce_load_time = time.perf_counter() - t_ce_load
    logger.info("Cross-Encoder loaded in %.2f seconds.", ce_load_time)

    # 7. Setup PairedContextSelector
    selector = PairedContextSelector(
        n_budget=n,
        reranker=reranker,
        evidence_matcher=evidence_matcher,
    )

    # 8. Setup Generation and Evaluation
    attempt_budget = AttemptBudget(max_attempts=max_http_attempts) if max_http_attempts is not None else None
    fake_fn = (lambda prompt, cfg: "Yes") if use_fake_generator else None
    generator = PairedGenerator(fake_generator=fake_fn, attempt_budget=attempt_budget)
    if not dry_run and not use_fake_generator:
        generator.validate_backend(gen_config)
    evaluator = PairedEvaluator(generator=generator, generation_config=gen_config)

    # Processing loop
    pool_audit_data: Dict[str, Any] = {}
    timings = {
        "retrieval": [],
        "reranking": [],
        "generation_no_ce": [],
        "generation_ce": [],
        "total_per_query": [],
    }

    start_run_time = time.perf_counter()
    start_timestamp = datetime.now(timezone.utc).isoformat()
    stop_reason = "COMPLETED"

    queries_attempted_in_batch = 0
    successful_pairs_in_batch = 0
    incomplete_pairs_in_batch = 0
    failed_pairs_in_batch = 0
    generation_calls_count = 0
    http_attempts_count = 0
    retries_count = 0
    batch_prompt_tokens = 0
    batch_completion_tokens = 0
    batch_total_tokens = 0

    for idx, q_item in enumerate(questions, start=1):
        q_id = q_item["question_id"]
        q_text = q_item["question"]
        gold_ans = q_item["gold_answer"]

        # Resumption check: skip if already completed as valid pair
        if q_id in plan.queries_to_skip:
            logger.info("[%d/%d] Skipping completed Query ID '%s'.", idx, total_q, q_id)
            continue

        # Batch filter: only execute queries allocated to this batch
        if q_id not in active_batch_qids:
            continue

        queries_attempted_in_batch += 1
        logger.info(
            "[%d/%d] Processing Query ID '%s' (Batch %d: %d/%d)...",
            idx, total_q, q_id, batch_number, queries_attempted_in_batch, len(active_batch_qids),
        )
        t_q_start = time.perf_counter()

        # Check if an existing failed record has a successful branch to reuse
        prev_record = plan.existing_failed_records.get(q_id)
        existing_no_ce = None
        existing_ce = None
        if prev_record:
            if prev_record.get("no_ce_generation") and prev_record["no_ce_generation"].get("status") == "SUCCESS":
                existing_no_ce = GenerationResult.from_dict(prev_record["no_ce_generation"])
            if prev_record.get("ce_generation") and prev_record["ce_generation"].get("status") == "SUCCESS":
                existing_ce = GenerationResult.from_dict(prev_record["ce_generation"])

        # Step A: Retrieval and Candidate Pool Snapshot
        if pool_store.has_pool(run_id=active_run_id, query_id=q_id) and prev_record is not None:
            logger.info("Reusing existing frozen candidate pool snapshot for query '%s'...", q_id)
            pool = pool_store.load_pool(run_id=active_run_id, query_id=q_id)
            coverage = evidence_matcher.evaluate_pool(pool)
            matched_ranks = []
            for rank_list in coverage.evidence_to_ranks.values():
                matched_ranks.extend(rank_list)
            distribution = compute_distribution_metrics(
                query_id=q_id,
                evidence_ranks=matched_ranks,
                pool_k=len(pool.candidates),
            )
            pool_audit_data[q_id] = {
                "coverage": coverage.to_dict(),
                "distribution": distribution.to_dict(),
                "is_starved": len(pool.candidates) < k,
                "achieved_k": len(pool.candidates),
            }
        else:
            t_ret_start = time.perf_counter()
            query_result = controller.process_query(
                query_id=q_id,
                query_text=q_text,
                save_pool=True,
            )
            t_ret = time.perf_counter() - t_ret_start
            timings["retrieval"].append(t_ret)

            # Retrieve saved pool object for downstream steps
            pool = pool_store.load_pool(run_id=active_run_id, query_id=q_id)

            # Record pool audit metrics
            pool_audit_data[q_id] = {
                "coverage": query_result.coverage.to_dict(),
                "distribution": query_result.distribution.to_dict(),
                "is_starved": query_result.is_starved,
                "achieved_k": query_result.achieved_k,
            }

        # Step B: Neural Cross-Encoder Reranking
        t_rerank_start = time.perf_counter()
        rerank_result = reranker.rerank_pool(pool)
        t_rerank = time.perf_counter() - t_rerank_start
        timings["reranking"].append(t_rerank)

        # Step C: Paired Context Selection
        paired_sel = selector.select_paired(pool, rerank_result=rerank_result)

        # Step D: Paired Generation & Evaluation
        t_eval_start = time.perf_counter()

        record = evaluator.evaluate_paired_query(
            paired_selection=paired_sel,
            query_text=q_text,
            gold_answers=gold_ans,
            run_id=active_run_id,
            retriever_name="BM25Retriever",
            pool_origin="observational",
            existing_no_ce_generation=existing_no_ce,
            existing_ce_generation=existing_ce,
        )
        t_eval = time.perf_counter() - t_eval_start

        if record.no_ce_generation:
            timings["generation_no_ce"].append(record.no_ce_generation.latency_seconds)
        if record.ce_generation:
            timings["generation_ce"].append(record.ce_generation.latency_seconds)

        t_q_total = time.perf_counter() - t_q_start
        timings["total_per_query"].append(t_q_total)

        # Persist record atomically with disk flush immediately
        res_manager.append_record(record.to_dict())

        # Count actual generation calls and HTTP attempts dispatched
        for gen_branch, is_existing in [(record.no_ce_generation, existing_no_ce is not None), (record.ce_generation, existing_ce is not None)]:
            if gen_branch and not is_existing and gen_branch.status != "SKIPPED_DUE_TO_NO_CE_FAILURE":
                generation_calls_count += 1
                attempts = (gen_branch.diagnostics or {}).get("http_attempts", 1)
                http_attempts_count += attempts
                retries_count += max(0, attempts - 1)

        if attempt_budget is not None and not use_fake_generator:
            http_attempts_count = attempt_budget.attempts_count

        # Accumulate token metrics across branches
        for gen_branch in (record.no_ce_generation, record.ce_generation):
            if gen_branch:
                if gen_branch.prompt_tokens:
                    batch_prompt_tokens += gen_branch.prompt_tokens
                if gen_branch.completion_tokens:
                    batch_completion_tokens += gen_branch.completion_tokens
                if gen_branch.total_tokens:
                    batch_total_tokens += gen_branch.total_tokens

        if record.is_valid_pair:
            successful_pairs_in_batch += 1
        elif (record.no_ce_generation and record.no_ce_generation.status == "SUCCESS") or (record.ce_generation and record.ce_generation.status == "SUCCESS"):
            incomplete_pairs_in_batch += 1
        else:
            failed_pairs_in_batch += 1

        logger.info(
            "Query '%s' complete (Status: %s, No-CE F1: %s, CE F1: %s, Latency: %.2fs)",
            q_id,
            record.status,
            f"{record.no_ce_f1:.2f}" if record.no_ce_f1 is not None else "N/A",
            f"{record.ce_f1:.2f}" if record.ce_f1 is not None else "N/A",
            t_q_total,
        )

        # Check for attempt ceiling exhaustion
        is_attempt_ceiling = (
            record.status == "ATTEMPT_CEILING_EXCEEDED"
            or (record.no_ce_generation and record.no_ce_generation.status == "ATTEMPT_CEILING_EXCEEDED")
            or (record.ce_generation and record.ce_generation.status == "ATTEMPT_CEILING_EXCEEDED")
            or (attempt_budget is not None and not attempt_budget.can_attempt())
            or (max_http_attempts is not None and http_attempts_count >= max_http_attempts)
        )

        # Check for provider daily quota exhaustion or fatal rate-limit/auth/billing error
        is_quota_or_fatal = (
            record.status in ("QUOTA_EXHAUSTED", "BILLING_DEPLETED", "AUTH_ERROR", "RATE_LIMIT_EXCEEDED")
            or (record.no_ce_generation and record.no_ce_generation.status in ("QUOTA_EXHAUSTED", "BILLING_DEPLETED", "RATE_LIMIT_EXCEEDED", "AUTH_ERROR"))
            or (record.ce_generation and record.ce_generation.status in ("QUOTA_EXHAUSTED", "BILLING_DEPLETED", "RATE_LIMIT_EXCEEDED", "AUTH_ERROR"))
        )
        if is_quota_or_fatal:
            stop_reason = record.status or (record.no_ce_generation.status if record.no_ce_generation else "ERROR")
            logger.critical(
                "Provider quota/billing exhaustion or fatal error encountered on query '%s' (record_status=%s). Aborting batch execution cleanly.",
                q_id,
                record.status,
            )
            break

        # Halt if hard ceiling on HTTP attempts reached
        if is_attempt_ceiling:
            stop_reason = "MAX_HTTP_ATTEMPTS_REACHED"
            logger.info("Batch reached hard ceiling of %s HTTP attempts (actual: %d). Halting current batch.", max_http_attempts, http_attempts_count)
            break

        # Check if current batch quota reached
        if queries_attempted_in_batch >= len(active_batch_qids):
            stop_reason = "BATCH_COMPLETED"
            logger.info("Batch %d reached target of %d queries. Halting current batch.", batch_number, len(active_batch_qids))
            break

        # Optional delay between calls to preserve rate limits
        if delay_seconds > 0 and idx < total_q and not use_fake_generator:
            time.sleep(delay_seconds)

    total_run_duration = time.perf_counter() - start_run_time

    # 9. Compute Aggregates across ALL records in run (reconciled across resumed batches)
    all_raw_records = res_manager.get_reconciled_records()
    all_records = [PairedEvaluationRecord.from_dict(r) for r in all_raw_records]

    summary = aggregate_paired_records(all_records, is_synthetic=use_fake_generator)
    dist_audit = audit_distribution_metrics(all_records, pool_audit_data)

    batch_cost_usd = compute_cost_usd(batch_prompt_tokens, batch_completion_tokens, gen_config.model_name)

    # 10. Generate Run Manifest and Batch Manifest (Deliverable F)
    completed_timestamp = datetime.now(timezone.utc).isoformat()
    unattempted_count = max(0, total_q - (summary.valid_pairs + summary.failed_pairs))

    batch_manifest = {
        "run_id": active_run_id,
        "batch_number": batch_number,
        "batch_size": batch_size,
        "model": gen_config.model_name,
        "configuration_fingerprint": gen_config.compute_fingerprint(),
        "project_profile": resolved_profile.to_sanitized_dict(),
        "timestamps": {
            "started_at": start_timestamp,
            "completed_at": completed_timestamp,
            "duration_seconds": round(total_run_duration, 2),
        },
        "batch_metrics": {
            "queries_attempted": queries_attempted_in_batch,
            "successful_pairs": successful_pairs_in_batch,
            "incomplete_pairs": incomplete_pairs_in_batch,
            "failed_pairs": failed_pairs_in_batch,
            "generation_calls_dispatched": generation_calls_count,
            "http_attempts": http_attempts_count,
            "max_http_attempts": max_http_attempts,
            "retries": retries_count,
            "prompt_tokens": batch_prompt_tokens,
            "completion_tokens": batch_completion_tokens,
            "total_tokens": batch_total_tokens,
            "estimated_cost_usd": batch_cost_usd,
            "stop_reason": stop_reason,
        },
        "workload_breakdown": {
            "total_manifest_queries": total_q,
            "cumulative_valid_pairs": summary.valid_pairs,
            "cumulative_failed_or_incomplete": summary.failed_pairs,
            "unattempted_queries_remaining": unattempted_count,
        },
    }

    with open(run_dir / f"batch_manifest_b{batch_number}.json", "w", encoding="utf-8") as f:
        json.dump(batch_manifest, f, indent=2)

    run_manifest = {
        "run_id": active_run_id,
        "created_at": run_cfg.created_at,
        "last_updated_at": completed_timestamp,
        "model": gen_config.model_name,
        "configuration_fingerprint": gen_config.compute_fingerprint(),
        "project_profile": resolved_profile.to_sanitized_dict(),
        "latest_batch_number": batch_number,
        "cumulative_metrics": {
            "total_manifest_queries": total_q,
            "valid_pairs": summary.valid_pairs,
            "failed_pairs": summary.failed_pairs,
            "unattempted_queries_remaining": unattempted_count,
        },
    }

    with open(run_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(run_manifest, f, indent=2)

    operational_metrics = {
        "run_id": active_run_id,
        "total_queries": len(all_records),
        "valid_pairs": summary.valid_pairs,
        "failed_pairs": summary.failed_pairs,
        "unattempted_queries": unattempted_count,
        "batch_number": batch_number,
        "batch_size": batch_size,
        "batch_stop_reason": stop_reason,
        "generation_calls_dispatched_in_batch": generation_calls_count,
        "http_attempts_in_batch": http_attempts_count,
        "retries_in_batch": retries_count,
        "batch_estimated_cost_usd": batch_cost_usd,
        "bm25_build_seconds": round(bm25_build_time, 2),
        "ce_load_seconds": round(ce_load_time, 2),
        "total_run_duration_seconds": round(total_run_duration, 2),
        "mean_retrieval_seconds": round(sum(timings["retrieval"]) / max(1, len(timings["retrieval"])), 3) if timings["retrieval"] else None,
        "mean_rerank_seconds": round(sum(timings["reranking"]) / max(1, len(timings["reranking"])), 3) if timings["reranking"] else None,
        "mean_no_ce_gen_seconds": round(sum(timings["generation_no_ce"]) / max(1, len(timings["generation_no_ce"])), 3) if timings["generation_no_ce"] else None,
        "mean_ce_gen_seconds": round(sum(timings["generation_ce"]) / max(1, len(timings["generation_ce"])), 3) if timings["generation_ce"] else None,
        "mean_query_total_seconds": round(sum(timings["total_per_query"]) / max(1, len(timings["total_per_query"])), 3) if timings["total_per_query"] else None,
    }

    full_output = {
        "manifest_info": {
            "path": str(manifest_path),
            "fingerprint": manifest.get("manifest_fingerprint"),
            "seed": manifest.get("seed"),
        },
        "config": {
            "k": k,
            "n": n,
            "retriever": "BM25Retriever",
            "cross_encoder": DEFAULT_CROSS_ENCODER_MODEL,
            "generation_model": gen_config.model_name,
            "gen_config_fingerprint": gen_config.compute_fingerprint(),
            "api_profile": resolved_profile.to_sanitized_dict(),
        },
        "batch_manifest": batch_manifest,
        "operational_metrics": operational_metrics,
        "research_summary": summary.to_dict(),
        "distribution_audit": dist_audit,
    }

    # Save summary and distribution audit files
    with open(run_dir / "aggregate_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)

    with open(run_dir / "distribution_audit.json", "w", encoding="utf-8") as f:
        json.dump(dist_audit, f, indent=2)

    logger.info("Pilot Run complete. Results saved to %s", run_dir)
    logger.info("To resume this run: python scripts/run_paired_pilot.py --limit %d --run-id %s --resume", total_q, active_run_id)
    return full_output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Paired Pilot Pipeline")
    parser.add_argument("--manifest", type=str, default="data/pilot/pilot_manifest.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--provider", type=str, default="gemini", help="Generation provider (e.g. gemini)")
    parser.add_argument("--model", type=str, default=None, help="Model identifier (default: gemini-3.8-flash)")
    parser.add_argument("--profile", type=str, default="default", help="Project profile identifier (default: default)")
    parser.add_argument("--batch-size", type=int, default=5, help="Batch size for query execution (default: 5)")
    parser.add_argument("--batch-number", type=int, default=1, help="Current batch sequence number (default: 1)")
    parser.add_argument("--max-http-attempts", type=int, default=20, help="Hard ceiling on HTTP attempts across batch (default: 20)")
    parser.add_argument("--http-timeout", type=float, default=None, help="Client-side HTTP request timeout in seconds (default: 60.0 via GEMINI_HTTP_TIMEOUT_SECONDS)")
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--fake-gen", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run in output directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing run directory from scratch")
    parser.add_argument("--dry-run", action="store_true", help="Report resumption execution plan without executing")
    parser.add_argument(
        "--recovery-policy",
        type=str,
        default="skip_valid_only",
        choices=["skip_valid_only", "skip_all_existing"],
        help="Policy for handling existing records on resumption",
    )
    args = parser.parse_args()

    res = run_pipeline(
        manifest_path=Path(args.manifest),
        limit=args.limit,
        offset=args.offset,
        k=args.k,
        n=args.n,
        run_id=args.run_id,
        delay_seconds=args.delay,
        use_fake_generator=args.fake_gen,
        resume=args.resume,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        recovery_policy=args.recovery_policy,
        provider=args.provider,
        model_name=args.model,
        profile_name=args.profile,
        batch_size=args.batch_size,
        batch_number=args.batch_number,
        max_http_attempts=args.max_http_attempts,
        http_timeout=args.http_timeout,
    )
    if args.dry_run:
        print("\n--- Dry Run Completed ---")
        print(res.get("summary_table", ""))
        batch_qids = res.get("active_batch_qids", [])
        reprocess_set = set(res.get("queries_to_reprocess", []))
        if batch_qids:
            print(f"\nAllocated Queries for Batch {res.get('batch_number')} (Total: {len(batch_qids)}):")
            for i, qid in enumerate(batch_qids, 1):
                kind = "REPROCESS (Retry from earlier failure)" if qid in reprocess_set else "FRESH (New from manifest)"
                print(f"  [{i:2d}] {qid}  [{kind}]")
    else:
        print("\n--- Batch Manifest Summary ---")
        print(json.dumps(res.get("batch_manifest", {}), indent=2))
        print("\n--- Pilot Run Summary ---")
        print(json.dumps(res["operational_metrics"], indent=2))
        print("\n--- Research Summary ---")
        print(json.dumps(res["research_summary"], indent=2))
