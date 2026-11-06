"""Unit tests for Sprint 5.15: Milestone 50 Stratified Statistics, Forensic Audit, and Power Analysis."""

import json
from pathlib import Path
import pytest
import numpy as np
from scipy import stats

from src.experiment.pilot_transition_join import (
    load_valid_pilot_records,
    load_transition_records,
    join_pilot_to_transitions,
)


@pytest.fixture
def eval_file_path() -> Path:
    return Path("data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl")


@pytest.fixture
def trans_file_path() -> Path:
    return Path("data/experiments/confirmatory_1700/transition_records_1700.jsonl")


@pytest.fixture
def stats_json_path() -> Path:
    return Path("data/experiments/confirmatory_1700/milestone50_stratified_stats.json")


def test_forensic_negative_delta_cases(eval_file_path: Path, trans_file_path: Path):
    """Verifies that exactly 4 queries have negative delta in EM or F1, and all are in ALREADY_SATURATED."""
    pilot_recs = load_valid_pilot_records(eval_file_path)
    trans_recs = load_transition_records(trans_file_path)
    joined = join_pilot_to_transitions(pilot_recs, trans_recs)

    neg_deltas = [
        (p, t)
        for p, t in joined
        if p.get("delta_em", 0.0) < 0 or p.get("delta_f1", 0.0) < 0
    ]
    assert len(neg_deltas) == 4

    expected_qids = {
        "5a732aa055429901807daf9f",
        "5a875154554299211dda2be7",
        "5a8769475542993e715abf2b",
        "5a8fdd9c55429916514e73de",
    }
    actual_qids = {p["query_id"] for p, t in neg_deltas}
    assert actual_qids == expected_qids

    # All 4 cases belong to ALREADY_SATURATED
    for p, t in neg_deltas:
        assert t["transition_category"] == "ALREADY_SATURATED"
        # In all 4 cases, candidate pool coverage was complete (1.0)
        assert p["coverage_pool"]["is_complete"] is True
        # In both No-CE and CE top-5, evidence coverage was complete
        assert p["coverage_no_ce"]["is_complete"] is True
        assert p["coverage_ce"]["is_complete"] is True


def test_stratified_statistics_cardinality_and_invariants(eval_file_path: Path, trans_file_path: Path):
    """Verifies stratum sample sizes, partition completeness, and mathematical invariants."""
    pilot_recs = load_valid_pilot_records(eval_file_path)
    trans_recs = load_transition_records(trans_file_path)
    joined = join_pilot_to_transitions(pilot_recs, trans_recs)
    assert len(joined) == 50

    # Partition by transition category
    cat_counts = {}
    for p, t in joined:
        cat = t["transition_category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    assert cat_counts["PROMOTED"] == 14
    assert cat_counts["ALREADY_SATURATED"] == 18
    assert cat_counts["UNRECOVERED"] == 2
    assert cat_counts["DEMOTED"] == 1
    assert cat_counts["INCOMPLETE_POOL"] == 15
    assert sum(cat_counts.values()) == 50

    # Partition by pool completeness
    complete_pool = [p for p, t in joined if p["coverage_pool"]["is_complete"]]
    incomplete_pool = [p for p, t in joined if not p["coverage_pool"]["is_complete"]]
    assert len(complete_pool) == 35
    assert len(incomplete_pool) == 15
    assert len(complete_pool) + len(incomplete_pool) == 50


def test_promoted_stratum_statistical_significance(eval_file_path: Path, trans_file_path: Path):
    """Verifies that PROMOTED stratum shows statistically significant token F1 gain and positive CIs."""
    pilot_recs = load_valid_pilot_records(eval_file_path)
    trans_recs = load_transition_records(trans_file_path)
    joined = join_pilot_to_transitions(pilot_recs, trans_recs)

    promoted_pairs = [p for p, t in joined if t["transition_category"] == "PROMOTED"]
    assert len(promoted_pairs) == 14

    no_ce_f1 = np.array([r["no_ce_f1"] for r in promoted_pairs])
    ce_f1 = np.array([r["ce_f1"] for r in promoted_pairs])
    delta_f1 = ce_f1 - no_ce_f1

    mean_delta_f1 = float(np.mean(delta_f1))
    assert pytest.approx(mean_delta_f1, abs=1e-4) == 0.4524

    # Wilcoxon signed-rank test
    w_res = stats.wilcoxon(ce_f1, no_ce_f1, zero_method="pratt", alternative="two-sided")
    assert w_res.pvalue < 0.01  # Highly significant p ~ 0.0088

    # Zero losses in PROMOTED stratum
    losses = np.sum(delta_f1 < -1e-9)
    assert losses == 0
    wins = np.sum(delta_f1 > 1e-9)
    assert wins == 7
    ties = np.sum(np.abs(delta_f1) <= 1e-9)
    assert ties == 7


def test_incomplete_pool_zero_delta_invariance(eval_file_path: Path, trans_file_path: Path):
    """Verifies that Incomplete Pool stratum has strictly zero delta across all pairs."""
    pilot_recs = load_valid_pilot_records(eval_file_path)
    trans_recs = load_transition_records(trans_file_path)
    joined = join_pilot_to_transitions(pilot_recs, trans_recs)

    incomplete_pairs = [p for p, t in joined if not p["coverage_pool"]["is_complete"]]
    assert len(incomplete_pairs) == 15

    for p in incomplete_pairs:
        assert p["delta_em"] == 0.0
        assert p["delta_f1"] == 0.0


def test_stats_json_artifact_schema_and_power_values(stats_json_path: Path):
    """Verifies the saved milestone50_stratified_stats.json artifact against required schema and power metrics."""
    assert stats_json_path.exists()
    with open(stats_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["metadata"]["sample_size"] == 50
    assert len(data["forensic_negative_deltas"]) == 4

    # Power calculations
    power = data["power_and_sample_size"]
    assert power["overall_f1"]["achieved_power_at_target_n"] > 0.999
    assert power["overall_em"]["achieved_power_at_target_n"] > 0.98
    assert power["promoted_f1"]["achieved_power_at_target_n"] == 1.0
    assert power["promoted_em"]["achieved_power_at_target_n"] == 1.0

    # Confirmatory projections
    proj = data["confirmatory_projections"]
    assert proj["confirmatory_experiment_1700"]["queries"] == 1700
    assert proj["confirmatory_experiment_1700"]["generation_calls"] == 3400
    assert proj["confirmatory_experiment_1700"]["projected_cost_usd"] < 0.25
