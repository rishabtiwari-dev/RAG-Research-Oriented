"""Unit tests for Sprint 5.12: Pilot Execution Readiness, Reconciliations, and Spending Controls."""

import json
from pathlib import Path
import pytest

from src.experiment.resumption import ResumptionManager, RunConfiguration
from src.exceptions import ConfigurationMismatchError
from src.generation.attempt_budget import AttemptBudget
from src.generation.paired import GenerationConfig
from src.generation.profile import PRICING_GEMINI_FLASH, ProfileManager, compute_cost_usd

FROZEN_FINGERPRINT = "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680"


@pytest.fixture
def run_dir() -> Path:
    return Path("data/pilot/runs/pilot_20k_5n_20261027_183528")


@pytest.fixture
def manifest_file() -> Path:
    return Path("data/pilot/pilot_manifest.json")


def test_reconcile_pilot_state_exact_counts(run_dir: Path, manifest_file: Path):
    """Verifies exact reconciliation of 50 valid pairs post-Milestone 50."""
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    questions = manifest["questions"]
    assert len(questions) == 100

    eval_file = run_dir / "evaluation_records.jsonl"
    records = []
    with open(eval_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    valid_pairs = {r["query_id"]: r for r in records if r.get("is_valid_pair")}
    assert len(valid_pairs) == 50

    # First 50 queries attempted
    attempted_qids = [q["question_id"] for q in questions[:50]]
    incomplete_qids = [qid for qid in attempted_qids if qid not in valid_pairs]
    assert len(incomplete_qids) == 0

    # All attempted queries Q1-Q50 are valid
    latest_by_qid = {r["query_id"]: r for r in records}
    for idx in range(1, 51):
        qid = questions[idx - 1]["question_id"]
        assert latest_by_qid[qid]["is_valid_pair"] is True
        assert latest_by_qid[qid]["status"] == "SUCCESS"
        assert latest_by_qid[qid]["no_ce_generation"]["status"] == "SUCCESS"
        assert latest_by_qid[qid]["ce_generation"]["status"] == "SUCCESS"

    # Remaining workload to reach Milestone 100 (Q51-Q100 = 50 queries * 2 = 100 requests)
    new_q_milestone_100 = 50
    new_reqs_milestone_100 = new_q_milestone_100 * 2
    assert new_reqs_milestone_100 == 100


def test_profile_fingerprint_compatibility():
    """Verifies that free_tier matches frozen fingerprint, but paid/default alter it."""
    # Free tier
    cfg_free = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    assert cfg_free.compute_fingerprint() == FROZEN_FINGERPRINT

    # Paid profile
    cfg_paid = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "paid"},
    )
    assert cfg_paid.compute_fingerprint() != FROZEN_FINGERPRINT

    # Default profile
    cfg_default = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "default"},
    )
    assert cfg_default.compute_fingerprint() != FROZEN_FINGERPRINT


def test_resumption_manager_rejects_altered_profile_fingerprint(tmp_path: Path):
    """Verifies that ResumptionManager raises ConfigurationMismatchError if fingerprint alters."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()

    cfg_original = RunConfiguration(
        run_id="test_run",
        manifest_path="test_manifest.json",
        manifest_fingerprint="man_fp_123",
        seed=42,
        k=20,
        n=5,
        retriever_name="BM25Retriever",
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_model="gemini-3.8-flash",
        generation_config_fingerprint=FROZEN_FINGERPRINT,
        created_at="2026-10-27T18:35:28",
        api_profile="free_tier",
    )

    # Initialize run
    rm_orig = ResumptionManager(run_dir, cfg_original)
    rm_orig.validate_or_init_run(allow_resume=False)

    # Attempt to resume with altered generation_config_fingerprint (e.g. from paid profile)
    cfg_altered = RunConfiguration(
        run_id="test_run",
        manifest_path="test_manifest.json",
        manifest_fingerprint="man_fp_123",
        seed=42,
        k=20,
        n=5,
        retriever_name="BM25Retriever",
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_model="gemini-3.8-flash",
        generation_config_fingerprint="altered_fingerprint_abc",
        created_at="2026-10-27T18:35:28",
        api_profile="paid",
    )

    rm_altered = ResumptionManager(run_dir, cfg_altered)
    with pytest.raises(ConfigurationMismatchError, match="Generation config fingerprint mismatch"):
        rm_altered.validate_or_init_run(allow_resume=True)


def test_cost_calculation_mathematics():
    """Verifies pricing mathematics and cost projections based on empirical token telemetry."""
    mean_prompt_tokens = 753.25
    mean_comp_tokens = 3.17

    cost_per_req = compute_cost_usd(
        prompt_tokens=int(round(mean_prompt_tokens)),
        completion_tokens=int(round(mean_comp_tokens)),
        model_name="gemini-3.8-flash",
    )
    # Expected cost per request is approx $0.0000574 USD
    assert pytest.approx(cost_per_req, abs=1e-6) == 0.0000574

    # 1. 6 recovery requests
    base_cost_6 = 6 * cost_per_req
    assert pytest.approx(base_cost_6, abs=1e-5) == 0.00034
    # With 25% retry allowance (8 calls)
    retry_cost_6 = 8 * cost_per_req
    assert pytest.approx(retry_cost_6, abs=1e-5) == 0.00046

    # 2. 10 new questions (20 requests)
    base_cost_20 = 20 * cost_per_req
    assert pytest.approx(base_cost_20, abs=1e-4) == 0.00115
    # With 25% retry allowance (25 calls)
    retry_cost_20 = 25 * cost_per_req
    assert pytest.approx(retry_cost_20, abs=1e-4) == 0.00144

    # 3. 58 requests (Milestone 50)
    base_cost_58 = 58 * cost_per_req
    assert pytest.approx(base_cost_58, abs=1e-4) == 0.00333
    # With 25% retry allowance (73 calls)
    retry_cost_58 = 73 * cost_per_req
    assert pytest.approx(retry_cost_58, abs=1e-4) == 0.00419


def test_spending_control_enforcement_distinction():
    """Verifies that AttemptBudget strictly bounds HTTP attempts, but has no dollar cap."""
    budget = AttemptBudget(max_attempts=3)
    assert budget.can_attempt() is True
    assert budget.acquire() is True  # attempt 1
    assert budget.acquire() is True  # attempt 2
    assert budget.acquire() is True  # attempt 3
    assert budget.can_attempt() is False
    assert budget.acquire() is False  # blocked!

    # Verify AttemptBudget has no concept of currency / dollars
    assert not hasattr(budget, "max_dollars")
    assert not hasattr(budget, "spending_ceiling_usd")
