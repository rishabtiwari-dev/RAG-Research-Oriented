"""Four-Query Live Canary Verification Script for Sprint 6.0 Phase 2.

Executes exactly 8 live branch requests (4 queries x 2 branches) using the new
confirmatory configuration (max_tokens=1024, gemini-3.8-flash, temperature=0.0).

Outputs saved to:
    data/experiments/confirmatory_1700/canary_verification.jsonl
"""

import json
import logging
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from dotenv import load_dotenv

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment.pool_store import PoolStore
from src.retrieval.reranker import CrossEncoderReranker, DEFAULT_CROSS_ENCODER_MODEL
from src.experiment.selection import PairedContextSelector
from src.experiment.evidence_matcher import EvidenceMatcher
from src.evaluation.answer_metrics import evaluate_answer
from src.generation.paired import BranchID, GenerationConfig, PairedGenerator
from src.generation.profile import ProfileManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("canary_verification")

CANARY_QIDS = [
    "5a732aa055429901807daf9f",  # Q03
    "5a875154554299211dda2be7",  # Q39
    "5a8769475542993e715abf2b",  # Q40
    "5a8fdd9c55429916514e73de",  # Q49
]

HISTORICAL_TRUNCATIONS = {
    "5a732aa055429901807daf9f": {"historical_ce": "1", "gold": ["1976"]},
    "5a875154554299211dda2be7": {"historical_ce": "Mickey Gil", "gold": ["Mickey Gilley"]},
    "5a8769475542993e715abf2b": {"historical_ce": "The might", "gold": ["mightiest Gods in Palladium"]},
    "5a8fdd9c55429916514e73de": {"historical_ce": "200", "gold": ["2006"]},
}


def run_canary():
    load_dotenv()
    output_path = Path("data/experiments/confirmatory_1700/canary_verification.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Setup confirmatory GenerationConfig
    conf_config = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=1024,
        extra_params={"profile": "free_tier"},
    )
    conf_fp = conf_config.compute_fingerprint()
    logger.info("Confirmatory GenerationConfig fingerprint: %s", conf_fp)

    # 2. Setup Context Selection infrastructure
    evidence_path = Path("data/dataset_preparation/evidence/required_evidence.jsonl")
    evidence_matcher = EvidenceMatcher.from_jsonl(evidence_path)

    reranker = CrossEncoderReranker(model_name=DEFAULT_CROSS_ENCODER_MODEL)
    reranker.load_model()
    selector = PairedContextSelector(n_budget=5, reranker=reranker, evidence_matcher=evidence_matcher)

    conf_store = PoolStore("data/experiments/confirmatory_1700/pools")
    pilot_store = PoolStore("data/pilot/runs/pilot_20k_5n_20261027_183528/pools")

    # Load questions from manifest
    manifest_path = Path("data/experiments/confirmatory_1700/manifest_1700.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    q_by_id = {q["question_id"]: q for q in manifest["questions"]}

    paired_generator = PairedGenerator()

    # Clear previous canary file if exists
    if output_path.exists():
        output_path.unlink()

    canary_records = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_thinking_tokens = 0

    logger.info("Starting Live Canary for 4 queries (8 branch requests)...")

    for qid in CANARY_QIDS:
        q_item = q_by_id[qid]
        q_text = q_item["question"]
        gold = q_item["gold_answer"]
        gold_tuple = (gold,) if isinstance(gold, str) else tuple(gold)

        # Load pool
        if conf_store.has_pool("confirmatory_1700", qid):
            pool = conf_store.load_pool("confirmatory_1700", qid)
        else:
            pool = pilot_store.load_pool("pilot_20k_5n_20261027_183528", qid)

        paired_sel = selector.select_paired(pool)

        # Execute No-CE then CE
        for branch_id, selection in [(BranchID.NO_CE, paired_sel.no_ce_selection), (BranchID.CE, paired_sel.ce_selection)]:
            logger.info("Calling API for %s branch of query %s...", branch_id.value, qid)
            time.sleep(2.0)  # Gentle pacing
            t0 = time.perf_counter()

            gen_result = paired_generator.generate_branch(
                query=q_text,
                selection=selection,
                config=conf_config,
                branch_id=branch_id,
            )
            elapsed = time.perf_counter() - t0

            eval_res = evaluate_answer(gen_result.generated_answer, gold_tuple)

            diag = dict(gen_result.diagnostics)
            rec = {
                "query_id": qid,
                "branch": branch_id.value,
                "model": gen_result.model_name,
                "configuration_fingerprint": gen_result.config_fingerprint,
                "generated_answer": gen_result.generated_answer,
                "gold_answers": list(gold_tuple),
                "exact_match": eval_res.exact_match,
                "token_f1": eval_res.token_f1,
                "finish_reason": gen_result.finish_reason,
                "prompt_tokens": gen_result.prompt_tokens,
                "completion_tokens": gen_result.completion_tokens,
                "thinking_tokens": gen_result.thinking_tokens,
                "inferred_thinking_tokens": diag.get("inferred_thinking_tokens"),
                "total_tokens": gen_result.total_tokens,
                "status": gen_result.status,
                "latency_seconds": round(elapsed, 4),
                "retries": diag.get("retries", 0),
                "http_attempts": diag.get("http_attempts", 1),
                "error_message": gen_result.error_message,
                "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            }

            canary_records.append(rec)
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if gen_result.prompt_tokens:
                total_prompt_tokens += gen_result.prompt_tokens
            if gen_result.completion_tokens:
                total_completion_tokens += gen_result.completion_tokens
            if diag.get("inferred_thinking_tokens"):
                total_thinking_tokens += diag["inferred_thinking_tokens"]

    print("\n" + "="*80)
    print("CANARY VERIFICATION RESULTS TABLE")
    print("="*80)
    print(f"{'QID':<26} | {'Branch':<5} | {'Finish':<7} | {'Tokens (P/C/Th/Tot)':<20} | {'Historical CE':<14} | {'New Output':<24} | {'EM':<4} | {'F1':<4}")
    print("-" * 120)

    all_passed = True
    for r in canary_records:
        qid_short = r["query_id"][:12] + "..."
        b = r["branch"]
        fr = str(r["finish_reason"])
        toks = f"{r['prompt_tokens']}/{r['completion_tokens']}/{r['inferred_thinking_tokens']}/{r['total_tokens']}"
        hist = HISTORICAL_TRUNCATIONS[r["query_id"]]["historical_ce"] if b == "CE" else "N/A"
        ans = repr(r["generated_answer"])
        em = f"{r['exact_match']:.2f}"
        f1 = f"{r['token_f1']:.2f}"
        print(f"{qid_short:<26} | {b:<5} | {fr:<7} | {toks:<20} | {hist:<14} | {ans:<24} | {em:<4} | {f1:<4}")

        # Check acceptance criteria
        if r["status"] != "SUCCESS":
            all_passed = False
            logger.error("Canary request failed for %s %s: status=%s", r["query_id"], b, r["status"])
        if r["finish_reason"] == "MAX_TOKENS":
            all_passed = False
            logger.error("Canary request hit MAX_TOKENS for %s %s", r["query_id"], b)
        if r["generated_answer"] in ["1", "200", "Mickey Gil", "The might"]:
            all_passed = False
            logger.error("Canary generated historical truncated output: %s", r["generated_answer"])

    print("="*80)
    print(f"Total Requests: {len(canary_records)} (8 expected)")
    print(f"Total Prompt Tokens: {total_prompt_tokens}")
    print(f"Total Completion Tokens: {total_completion_tokens}")
    print(f"Total Inferred Thinking Tokens: {total_thinking_tokens}")
    est_cost_usd = (total_prompt_tokens * 0.075 + (total_completion_tokens + total_thinking_tokens) * 0.30) / 1e6
    est_cost_inr = est_cost_usd * 84.0
    print(f"Estimated Canary Cost: ${est_cost_usd:.6f} USD (~{est_cost_inr:.4f} INR)")
    print(f"Canary Gate Status: {'PASSED' if all_passed else 'FAILED'}")
    print("="*80)

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    run_canary()
