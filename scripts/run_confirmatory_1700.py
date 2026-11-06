"""Confirmatory Experiment Runner for N=1,700 Multi-Hop RAG Queries.

Sprint 6.0 production execution engine:
- Continuous, single-process execution for the full remaining queue (1,700 queries, 3,400 paired requests).
- Crash-safe query-level resumption via ResumptionManager (atomic append + os.fsync).
- Zero duplicate requests: reuses verified valid branches.
- Independent No-CE and CE branch execution (including EXACT_ORDER_TIE cases).
- Full response telemetry: finish_reason, thoughts_token_count, candidates_token_count, prompt_token_count.
- Financial budget enforcement: strictly bounded by ₹100 spend cap.
- Periodic batch console progress logging.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from dotenv import load_dotenv

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.exceptions import (
    AttemptCeilingExceededError,
    AuthenticationError,
    ConfigurationMismatchError,
    GenerationError,
    QuotaExhaustedError,
    RateLimitExceededError,
)
from src.experiment.pool_store import PoolStore
from src.experiment.resumption import ResumptionManager, RunConfiguration
from src.experiment.selection import PairedContextSelector
from src.experiment.evidence_matcher import EvidenceMatcher
from src.evaluation.paired_evaluator import PairedEvaluator, PairedEvaluationRecord
from src.generation.paired import BranchID, GenerationConfig, GenerationResult, PairedGenerator
from src.generation.profile import ProfileManager, compute_cost_usd
from src.retrieval.reranker import CrossEncoderReranker, DEFAULT_CROSS_ENCODER_MODEL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("run_confirmatory_1700")


def run_confirmatory_experiment(
    manifest_path: Path = Path("data/experiments/confirmatory_1700/manifest_1700.json"),
    output_base_dir: Path = Path("data/experiments/confirmatory_1700/runs"),
    run_id: Optional[str] = None,
    profile_name: str = "free_tier",
    model_name: str = "gemini-3.8-flash",
    max_tokens: int = 1024,
    temperature: float = 0.0,
    k: int = 20,
    n: int = 5,
    delay_seconds: float = 1.0,
    internal_batch_size: int = 20,
    limit: Optional[int] = None,
    resume: bool = True,
    overwrite: bool = False,
    spend_cap_inr: float = 100.0,
    usd_to_inr_rate: float = 84.0,
) -> Dict[str, Any]:
    """Executes the full 1,700-query confirmatory experiment in a single continuous process."""
    load_dotenv()

    # 1. Verify and preflight profile
    resolved_profile = ProfileManager.resolve_profile(profile_name, expected_model=model_name)
    readiness = ProfileManager.verify_profile_readiness(resolved_profile, expected_model=model_name)
    if readiness["status"] != "READY":
        raise AuthenticationError(readiness.get("error", f"Profile '{profile_name}' credentials invalid"))
    logger.info("Profile verified: %s (Key FP: %s)", resolved_profile.profile_name, resolved_profile.get_masked_key())

    # 2. Load manifest
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    questions = manifest["questions"]
    if limit is not None:
        questions = questions[:limit]
    total_q = len(questions)
    logger.info("Loaded manifest: %d queries (Fingerprint: %s)", total_q, manifest.get("manifest_fingerprint"))

    # 3. Setup Confirmatory Generation Configuration
    gen_config = GenerationConfig(
        provider="gemini",
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_params={"profile": resolved_profile.profile_name},
    )
    conf_fp = gen_config.compute_fingerprint()
    logger.info("Confirmatory GenerationConfig fingerprint: %s (max_tokens=%d)", conf_fp, max_tokens)

    # 4. Resolve Run Directory and Resumption Manager
    active_run_id = run_id or f"confirmatory_20k_5n_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_dir = output_base_dir / active_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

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
        generation_config_fingerprint=conf_fp,
        api_profile=resolved_profile.profile_name,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    res_manager = ResumptionManager(
        run_dir=run_dir,
        expected_config=run_cfg,
        recovery_policy="skip_valid_only",
    )
    res_manager.validate_or_init_run(allow_resume=resume, overwrite=overwrite, is_dry_run=False)
    plan = res_manager.build_plan(questions)

    logger.info("Resumption Plan initialized:\n%s", plan.summary_table())

    # 5. Pre-load retrieval, reranking, and context selection infrastructure
    evidence_path = Path("data/dataset_preparation/evidence/required_evidence.jsonl")
    evidence_matcher = EvidenceMatcher.from_jsonl(evidence_path)

    logger.info("Loading Cross-Encoder model '%s'...", DEFAULT_CROSS_ENCODER_MODEL)
    reranker = CrossEncoderReranker(model_name=DEFAULT_CROSS_ENCODER_MODEL)
    reranker.load_model()

    selector = PairedContextSelector(n_budget=n, reranker=reranker, evidence_matcher=evidence_matcher)
    paired_generator = PairedGenerator()
    evaluator = PairedEvaluator(generator=paired_generator, generation_config=gen_config)

    # Candidate pool stores (reusing pre-existing pools)
    conf_pool_store = PoolStore("data/experiments/confirmatory_1700/pools")
    pilot_pool_store = PoolStore("data/pilot/runs/pilot_20k_5n_20261027_183528/pools")

    workload_qids = [qid for qid in (plan.queries_to_reprocess + plan.queries_to_execute)]
    q_by_id = {q["question_id"]: q for q in questions}

    logger.info("Total queries to process in this continuous run: %d", len(workload_qids))

    # Telemetry and cost tracking (cumulative run-scoped accounting)
    t_run_start = time.perf_counter()
    queries_completed_in_run = len(plan.queries_to_skip)

    existing_reconciled = res_manager.get_reconciled_records()
    baseline_prompt_tokens = sum((g.get("prompt_tokens") or 0) for r in existing_reconciled for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)
    baseline_completion_tokens = sum((g.get("completion_tokens") or 0) for r in existing_reconciled for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)
    baseline_thinking_tokens = sum((g.get("thinking_tokens") or (g.get("diagnostics", {}).get("inferred_thinking_tokens", 0) if g.get("diagnostics") else 0)) for r in existing_reconciled for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)
    baseline_total_tokens = sum((g.get("total_tokens") or 0) for r in existing_reconciled for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)
    baseline_calls_count = sum(1 for r in existing_reconciled for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)
    baseline_retries_count = sum((g.get("diagnostics", {}).get("retries", 0) if g.get("diagnostics") else 0) for r in existing_reconciled for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)

    finish_reasons_counter: Dict[str, int] = {}
    for r in existing_reconciled:
        for g in [r.get("no_ce_generation"), r.get("ce_generation")]:
            if g:
                fr = g.get("finish_reason") or "UNKNOWN"
                finish_reasons_counter[fr] = finish_reasons_counter.get(fr, 0) + 1

    run_prompt_tokens = baseline_prompt_tokens
    run_completion_tokens = baseline_completion_tokens
    run_thinking_tokens = baseline_thinking_tokens
    run_total_tokens = baseline_total_tokens
    run_calls_count = baseline_calls_count
    run_retries_count = baseline_retries_count
    run_errors_count = 0
    consecutive_errors = 0

    batch_idx = 0
    batch_start_time = time.perf_counter()

    for idx, qid in enumerate(workload_qids, start=1):
        q_item = q_by_id[qid]
        q_text = q_item["question"]
        gold_ans = q_item["gold_answer"]

        # Check existing failed record to reuse any completed valid branch
        prev_record = plan.existing_failed_records.get(qid)
        existing_no_ce = None
        existing_ce = None
        if prev_record:
            if prev_record.get("no_ce_generation") and prev_record["no_ce_generation"].get("status") == "SUCCESS":
                existing_no_ce = GenerationResult.from_dict(prev_record["no_ce_generation"])
            if prev_record.get("ce_generation") and prev_record["ce_generation"].get("status") == "SUCCESS":
                existing_ce = GenerationResult.from_dict(prev_record["ce_generation"])

        # Load pool snapshot
        if conf_pool_store.has_pool("confirmatory_1700", qid):
            pool = conf_pool_store.load_pool("confirmatory_1700", qid)
        elif pilot_pool_store.has_pool("pilot_20k_5n_20261027_183528", qid):
            pool = pilot_pool_store.load_pool("pilot_20k_5n_20261027_183528", qid)
        else:
            raise FileNotFoundError(f"Candidate pool snapshot missing for query {qid}")

        # Context selection
        paired_sel = selector.select_paired(pool)

        # Gentle pacing between queries
        if delay_seconds > 0 and (existing_no_ce is None or existing_ce is None):
            time.sleep(delay_seconds)

        # Paired evaluation
        try:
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
        except Exception as e:
            logger.error("[Query %s] Paired evaluation exception: %s", qid, e)
            run_errors_count += 1
            continue

        # Telemetry accounting
        for b_name in ["no_ce_generation", "ce_generation"]:
            gen = getattr(record, b_name, None)
            is_prev = (b_name == "no_ce_generation" and existing_no_ce is not None) or (b_name == "ce_generation" and existing_ce is not None)
            if gen and not is_prev:
                run_calls_count += 1
                if gen.prompt_tokens:
                    run_prompt_tokens += gen.prompt_tokens
                if gen.completion_tokens:
                    run_completion_tokens += gen.completion_tokens
                if gen.thinking_tokens:
                    run_thinking_tokens += gen.thinking_tokens
                elif gen.diagnostics and gen.diagnostics.get("inferred_thinking_tokens"):
                    run_thinking_tokens += gen.diagnostics["inferred_thinking_tokens"]
                if gen.total_tokens:
                    run_total_tokens += gen.total_tokens

                fr = gen.finish_reason or "UNKNOWN"
                finish_reasons_counter[fr] = finish_reasons_counter.get(fr, 0) + 1

                diag = gen.diagnostics or {}
                run_retries_count += diag.get("retries", 0)

        # Atomic append to disk with os.fsync
        res_manager.append_record(record.to_dict())

        if record.is_valid_pair:
            queries_completed_in_run += 1
            consecutive_errors = 0
        else:
            run_errors_count += 1
            consecutive_errors += 1
            fatal_statuses = {"AUTH_ERROR", "QUOTA_EXHAUSTED", "BILLING_DEPLETED"}
            no_ce_status = record.no_ce_generation.status if record.no_ce_generation else "NONE"
            ce_status = record.ce_generation.status if record.ce_generation else "NONE"
            if no_ce_status in fatal_statuses or ce_status in fatal_statuses:
                logger.critical("Fatal provider status detected (No-CE: %s, CE: %s). Halting run safely.", no_ce_status, ce_status)
                break
            if consecutive_errors >= 5:
                logger.critical("Reached %d consecutive query failures. Halting run safely.", consecutive_errors)
                break

        # Budget Check
        est_cost_usd = (run_prompt_tokens * 0.075 + (run_completion_tokens + run_thinking_tokens) * 0.30) / 1e6
        est_cost_inr = est_cost_usd * usd_to_inr_rate
        if est_cost_inr >= spend_cap_inr:
            logger.critical("SPEND CAP REACHED! Estimated spend (%.2f INR) reached cap (%.2f INR). Halting safely.", est_cost_inr, spend_cap_inr)
            break

        # Periodic Batch Progress Logging
        if idx % internal_batch_size == 0 or idx == len(workload_qids):
            batch_idx += 1
            elapsed_total = time.perf_counter() - t_run_start
            rate_q_per_sec = idx / max(1.0, elapsed_total)
            remaining_q = len(workload_qids) - idx
            eta_minutes = (remaining_q / rate_q_per_sec) / 60.0 if rate_q_per_sec > 0 else 0.0

            logger.info(
                "[CONFIRMATORY 1700] Batch %d | Progress: %d/%d (%.1f%%) | Valid: %d | "
                "Dispatched Calls: %d | Retries: %d | Cost: $%.4f USD (~%.2f INR / Cap: %.2f INR) | "
                "Elapsed: %.1fm | ETA: %.1fm | Finishes: %s",
                batch_idx,
                queries_completed_in_run,
                total_q,
                (queries_completed_in_run / total_q) * 100.0,
                queries_completed_in_run,
                run_calls_count,
                run_retries_count,
                est_cost_usd,
                est_cost_inr,
                spend_cap_inr,
                elapsed_total / 60.0,
                eta_minutes,
                dict(finish_reasons_counter),
            )

    # 6. Final Run Manifest and Reconciliation
    total_elapsed = time.perf_counter() - t_run_start
    final_records = res_manager.get_reconciled_records()
    valid_final_pairs = [r for r in final_records if r.get("is_valid_pair")]

    final_manifest_data = {
        "run_id": active_run_id,
        "created_at": run_cfg.created_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "configuration_fingerprint": conf_fp,
        "manifest_path": str(manifest_path),
        "manifest_fingerprint": manifest.get("manifest_fingerprint"),
        "total_manifest_queries": total_q,
        "total_valid_pairs": len(valid_final_pairs),
        "total_dispatched_calls": run_calls_count,
        "total_retries": run_retries_count,
        "total_errors": run_errors_count,
        "tokens": {
            "prompt_tokens": run_prompt_tokens,
            "completion_tokens": run_completion_tokens,
            "thinking_tokens": run_thinking_tokens,
            "total_tokens": run_total_tokens,
        },
        "estimated_cost_usd": round((run_prompt_tokens * 0.075 + (run_completion_tokens + run_thinking_tokens) * 0.30) / 1e6, 6),
        "estimated_cost_inr": round(((run_prompt_tokens * 0.075 + (run_completion_tokens + run_thinking_tokens) * 0.30) / 1e6) * usd_to_inr_rate, 4),
        "finish_reasons": finish_reasons_counter,
        "elapsed_seconds": round(total_elapsed, 2),
    }

    manifest_out = run_dir / "run_manifest.json"
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(final_manifest_data, f, indent=2)

    logger.info("Confirmatory Run Completed. Final Manifest saved to %s", manifest_out)
    return final_manifest_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Confirmatory 1,700 Experiment")
    parser.add_argument("--run-id", type=str, default=None, help="Custom run identifier")
    parser.add_argument("--profile", type=str, default="free_tier", help="API profile name")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for dry-run/testing")
    parser.add_argument("--batch-size", type=int, default=20, help="Internal batch size for logging")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between generation calls")
    parser.add_argument("--spend-cap", type=float, default=100.0, help="Cumulative spend cap in INR (default: 100.0)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing run directory if present")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume existing run")
    args = parser.parse_args()

    run_confirmatory_experiment(
        run_id=args.run_id,
        profile_name=args.profile,
        limit=args.limit,
        internal_batch_size=args.batch_size,
        delay_seconds=args.delay,
        resume=not args.no_resume,
        overwrite=args.overwrite,
        spend_cap_inr=args.spend_cap,
    )
