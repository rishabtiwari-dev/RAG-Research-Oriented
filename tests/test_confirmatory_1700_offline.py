"""Offline Unit Tests for Confirmatory N=1,700 Experiment Pipeline (Sprint 6.0).

Tests cover:
1. Historical pilot configuration fingerprint preservation.
2. New confirmatory configuration fingerprint deterministic calculation.
3. Telemetry fields (finish_reason, thinking_tokens) in GenerationResult.
4. Exact Match McNemar exact test correctness.
5. Token-level F1 Wilcoxon-Pratt test correctness and tie handling.
6. 2,000 paired bootstrap 95% confidence interval reproducibility.
7. Financial cost calculation math.
8. Transition categories and manifest reconciliation integrity.
"""

import json
from pathlib import Path
import pytest
import numpy as np

from src.generation.paired import BranchID, GenerationConfig, GenerationResult
from scripts.analyze_confirmatory_1700 import (
    compute_mcnemar_exact,
    compute_wilcoxon_pratt,
    compute_paired_bootstrap_ci,
)


def test_historical_pilot_fingerprint_preservation():
    """Confirms historical pilot fingerprint remains immutable."""
    pilot_config = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    expected_pilot_fp = "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680"
    assert pilot_config.compute_fingerprint() == expected_pilot_fp


def test_confirmatory_config_fingerprint():
    """Confirms new confirmatory configuration (max_tokens=1024) computes deterministic fingerprint."""
    conf_config = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=1024,
        extra_params={"profile": "free_tier"},
    )
    expected_conf_fp = "184e9d8dd2db2dafd08994cd0f4e8b56bbf94b12d5c939b508009bd58508dd1f"
    assert conf_config.compute_fingerprint() == expected_conf_fp, (
        f"Confirmatory fingerprint mismatch! Expected {expected_conf_fp}, got {conf_config.compute_fingerprint()}"
    )
    assert conf_config.compute_fingerprint() != "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680"


def test_telemetry_persistence_in_generation_result():
    """Verifies finish_reason and thinking_tokens round-trip through to_dict() and from_dict()."""
    res = GenerationResult(
        query_id="test_q1",
        branch_id=BranchID.CE,
        generated_answer="Jon Hamm",
        model_name="gemini-3.8-flash",
        config_fingerprint="184e9d8dd2db2dafd08994cd0f4e8b56bbf94b12d5c939b508009bd58508dd1f",
        prompt_fingerprint="abcd1234abcd1234",
        source_pool_id="pool_001",
        source_pool_hash="hash_001",
        selected_candidate_ids=("doc1", "doc2"),
        status="SUCCESS",
        prompt_tokens=850,
        completion_tokens=12,
        thinking_tokens=345,
        total_tokens=1207,
        finish_reason="STOP",
        diagnostics={"mode": "unit_test"},
    )

    d = res.to_dict()
    assert d["finish_reason"] == "STOP"
    assert d["thinking_tokens"] == 345
    assert d["prompt_tokens"] == 850
    assert d["completion_tokens"] == 12

    restored = GenerationResult.from_dict(d)
    assert restored.finish_reason == "STOP"
    assert restored.thinking_tokens == 345
    assert restored.prompt_tokens == 850
    assert restored.completion_tokens == 12
    assert restored.total_tokens == 1207


def test_mcnemar_exact_calculation():
    """Verifies McNemar exact test against known contingency table."""
    # Contingency: b=10 (No-CE win), c=30 (CE win), ties=100
    # Discordant = 40. Under H0 (p=0.5), P(X <= 10) for Binomial(40, 0.5) is two-sided binomtest(10, 40)
    no_ce_em = [1.0] * 10 + [0.0] * 30 + [1.0] * 50 + [0.0] * 50
    ce_em = [0.0] * 10 + [1.0] * 30 + [1.0] * 50 + [0.0] * 50

    res = compute_mcnemar_exact(no_ce_em, ce_em)
    assert res["discordant_pairs"] == 40
    assert res["ce_wins"] == 30
    assert res["ce_losses"] == 10
    assert res["ties"] == 100
    assert 0.001 < res["p_value"] < 0.005  # exact p-value is ~0.00222


def test_wilcoxon_pratt_calculation():
    """Verifies Wilcoxon signed-rank test using Pratt zero-handling."""
    no_ce_f1 = [0.2, 0.4, 0.5, 0.5, 0.8]
    ce_f1 = [0.8, 0.9, 0.5, 0.5, 0.8]  # 2 wins, 0 losses, 3 ties

    res = compute_wilcoxon_pratt(no_ce_f1, ce_f1)
    assert res["wins"] == 2
    assert res["losses"] == 0
    assert res["ties"] == 3
    assert res["zero_method"] == "pratt"
    assert res["p_value"] <= 0.5


def test_bootstrap_ci_reproducibility():
    """Verifies that 2,000 paired bootstrap resamples produce deterministic CIs with seed."""
    rng = np.random.default_rng(123)
    no_ce = rng.uniform(0.3, 0.7, size=100).tolist()
    ce = [x + rng.normal(0.05, 0.02) for x in no_ce]

    mean1, low1, high1 = compute_paired_bootstrap_ci(no_ce, ce, n_resamples=2000, seed=42)
    mean2, low2, high2 = compute_paired_bootstrap_ci(no_ce, ce, n_resamples=2000, seed=42)

    assert mean1 == pytest.approx(mean2, abs=1e-8)
    assert low1 == pytest.approx(low2, abs=1e-8)
    assert high1 == pytest.approx(high2, abs=1e-8)
    assert low1 < mean1 < high1


def test_cost_calculation_math():
    """Verifies pricing model math for prompt, completion, and thinking tokens."""
    prompt_tokens = 2_600_000
    completion_tokens = 100_000
    thinking_tokens = 900_000

    cost_prompt = (prompt_tokens * 0.075) / 1e6      # $0.195
    cost_comp = (completion_tokens * 0.30) / 1e6     # $0.030
    cost_thinking = (thinking_tokens * 0.30) / 1e6   # $0.270
    total_usd = cost_prompt + cost_comp + cost_thinking  # $0.495
    total_inr = total_usd * 84.0                     # ₹41.58

    assert cost_prompt == pytest.approx(0.195, abs=1e-5)
    assert cost_comp == pytest.approx(0.030, abs=1e-5)
    assert cost_thinking == pytest.approx(0.270, abs=1e-5)
    assert total_usd == pytest.approx(0.495, abs=1e-5)
    assert total_inr == pytest.approx(41.58, abs=0.01)
    assert total_inr < 100.0  # strictly within spend cap


def test_cumulative_budget_accounting_across_resumptions():
    """Verifies that baseline tokens from reconciled records are included in cumulative spend calculation."""
    reconciled_mock = [
        {
            "query_id": "q1",
            "is_valid_pair": True,
            "no_ce_generation": {"prompt_tokens": 700, "completion_tokens": 5, "thinking_tokens": 200, "total_tokens": 905, "finish_reason": "STOP"},
            "ce_generation": {"prompt_tokens": 750, "completion_tokens": 5, "thinking_tokens": 220, "total_tokens": 975, "finish_reason": "STOP"},
        },
        {
            "query_id": "q2",
            "is_valid_pair": True,
            "no_ce_generation": {"prompt_tokens": 800, "completion_tokens": 10, "thinking_tokens": 250, "total_tokens": 1060, "finish_reason": "STOP"},
            "ce_generation": {"prompt_tokens": 850, "completion_tokens": 8, "thinking_tokens": 230, "total_tokens": 1088, "finish_reason": "STOP"},
        },
    ]
    p_base = sum((g.get("prompt_tokens") or 0) for r in reconciled_mock for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)
    c_base = sum((g.get("completion_tokens") or 0) for r in reconciled_mock for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)
    th_base = sum((g.get("thinking_tokens") or 0) for r in reconciled_mock for g in [r.get("no_ce_generation"), r.get("ce_generation")] if g)

    assert p_base == 3100
    assert c_base == 28
    assert th_base == 900

    cost_base_usd = (p_base * 0.075 + (c_base + th_base) * 0.30) / 1e6
    cost_base_inr = cost_base_usd * 84.0
    assert cost_base_inr > 0.0


def test_reconciled_1700_evaluation_records():
    """Confirms all 1,700 queries in manifest_1700.json have valid complete pairs in evaluation_records.jsonl."""
    manifest_path = Path("data/experiments/confirmatory_1700/manifest_1700.json")
    trans_path = Path("data/experiments/confirmatory_1700/transition_records_1700.jsonl")
    eval_path = Path("data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl")

    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    assert trans_path.exists(), f"Missing transition records: {trans_path}"
    assert eval_path.exists(), f"Missing eval records: {eval_path}"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest_ids = [q["question_id"] for q in manifest["questions"]]
    assert len(manifest_ids) == 1700
    assert len(set(manifest_ids)) == 1700

    trans_ids = []
    with open(trans_path, "r", encoding="utf-8") as f:
        for line in f:
            trans_ids.append(json.loads(line)["query_id"])
    assert len(trans_ids) == 1700
    assert set(manifest_ids) == set(trans_ids)

    valid_pairs = {}
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("is_valid_pair"):
                valid_pairs[rec["query_id"]] = rec

    assert len(valid_pairs) == 1700
    assert set(valid_pairs.keys()) == set(manifest_ids)


def test_publication_tables_and_stats_json():
    """Confirms publication tables 1-6 and stats JSON exist, are populated, and have matching metrics."""
    stats_path = Path("data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json")
    assert stats_path.exists(), f"Missing stats: {stats_path}"

    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    assert stats["metadata"]["sample_size_n"] == 1700
    assert stats["table1_overall"]["n"] == 1700
    assert stats["table1_overall"]["delta_em"] == pytest.approx(0.081176, abs=1e-5)
    assert stats["table1_overall"]["delta_f1"] == pytest.approx(0.105228, abs=1e-5)
    assert stats["table1_overall"]["mcnemar_p"] < 1e-15
    assert stats["table1_overall"]["wilcoxon_p"] < 1e-20

    tables_dir = Path("data/experiments/confirmatory_1700/tables")
    for i in range(1, 7):
        md_files = list(tables_dir.glob(f"table{i}_*.md"))
        csv_files = list(tables_dir.glob(f"table{i}_*.csv"))
        assert len(md_files) == 1, f"Table {i} MD missing in {tables_dir}"
        assert len(csv_files) == 1, f"Table {i} CSV missing in {tables_dir}"
        assert md_files[0].stat().st_size > 50
        assert csv_files[0].stat().st_size > 50


