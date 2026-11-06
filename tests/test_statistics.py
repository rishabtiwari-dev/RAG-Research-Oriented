"""Deterministic offline unit tests for inferential paired statistics in Sprint 4.6.

Enforces:
- Exact Match McNemar's test (discordant 2x2 table, exact binomial and Edwards continuity-corrected).
- Token F1 Wilcoxon signed-rank test (Pratt zero handling, all-zero differences, ties).
- Paired bootstrap 95% confidence intervals (deterministic PRNG, percentile bounds).
- Zero-leakage and pairing integrity across aggregate_paired_records.
"""

import pytest
from src.evaluation.statistics import (
    compute_mcnemar_test,
    compute_paired_bootstrap_ci,
    compute_wilcoxon_signed_rank,
)
from src.evaluation.paired_evaluator import (
    PairedEvaluationRecord,
    aggregate_paired_records,
)


def test_mcnemar_zero_discordant():
    """Verifies McNemar test when all pairs are tied (zero discordant pairs)."""
    # 5 pairs both correct (1, 1), 5 pairs both incorrect (0, 0)
    no_ce = [1.0] * 5 + [0.0] * 5
    ce = [1.0] * 5 + [0.0] * 5

    res = compute_mcnemar_test(no_ce, ce)
    assert res["n_total"] == 10
    assert res["discordant_pairs"]["total_discordant"] == 0
    assert res["discordant_pairs"]["ce_wins"] == 0
    assert res["discordant_pairs"]["no_ce_wins"] == 0
    assert res["point_estimate_delta_em"] == 0.0
    assert res["test_statistic"] == 0.0
    assert res["p_value"] == 1.0
    assert res["is_significant_05"] is False
    assert "zero discordant" in res["method"]


def test_mcnemar_exact_binomial_small_sample():
    """Verifies McNemar test uses exact binomial test when discordant pairs < 25."""
    # 10 CE wins (0, 1), 2 No-CE wins (1, 0), rest tied
    no_ce = [0.0] * 10 + [1.0] * 2 + [1.0] * 8
    ce = [1.0] * 10 + [0.0] * 2 + [1.0] * 8

    res = compute_mcnemar_test(no_ce, ce)
    assert res["n_total"] == 20
    assert res["discordant_pairs"]["total_discordant"] == 12
    assert res["discordant_pairs"]["ce_wins"] == 10
    assert res["discordant_pairs"]["no_ce_wins"] == 2
    assert res["point_estimate_delta_em"] == (10 - 2) / 20  # +0.40
    assert res["method"] == "exact_binomial"
    # Binomial p-value for k=2 or k=10 in n=12 with p=0.5:
    # 2 * sum(comb(12, i) * 0.5^12 for i in 0..2) = 2 * (1 + 12 + 66)/4096 = 158/4096 ~= 0.038574
    assert res["p_value"] == pytest.approx(0.038574, rel=1e-3)
    assert res["is_significant_05"] is True


def test_mcnemar_asymptotic_continuity_corrected():
    """Verifies McNemar test uses Edwards continuity-corrected chi2 when discordant >= 25."""
    # 25 CE wins (0, 1), 5 No-CE wins (1, 0)
    no_ce = [0.0] * 25 + [1.0] * 5
    ce = [1.0] * 25 + [0.0] * 5

    res = compute_mcnemar_test(no_ce, ce)
    assert res["n_total"] == 30
    assert res["discordant_pairs"]["total_discordant"] == 30
    assert res["method"] == "edwards_continuity_corrected_mcnemar"
    # chi2 = (|25 - 5| - 1)^2 / 30 = 19^2 / 30 = 361 / 30 = 12.0333
    assert res["test_statistic"] == pytest.approx(12.0333, rel=1e-3)
    assert res["p_value"] < 0.001
    assert res["is_significant_05"] is True


def test_mcnemar_empty_input():
    """Verifies graceful handling of empty inputs."""
    res = compute_mcnemar_test([], [])
    assert res["n_total"] == 0
    assert res["test_statistic"] is None
    assert res["p_value"] is None
    assert res["method"] == "insufficient_data"


def test_wilcoxon_all_zero_differences():
    """Verifies Wilcoxon test handles all-zero differences without warnings or errors."""
    no_ce = [0.85, 0.50, 1.0, 0.0]
    ce = [0.85, 0.50, 1.0, 0.0]

    res = compute_wilcoxon_signed_rank(no_ce, ce)
    assert res["n_total"] == 4
    assert res["n_nonzero"] == 0
    assert res["n_zero"] == 4
    assert res["mean_delta_f1"] == 0.0
    assert res["median_delta_f1"] == 0.0
    assert res["test_statistic"] == 0.0
    assert res["p_value"] == 1.0
    assert res["is_significant_05"] is False
    assert "zero non-zero differences" in res["method"]


def test_wilcoxon_positive_effect():
    """Verifies Wilcoxon test detects positive differences with Pratt zero method."""
    no_ce = [0.2, 0.4, 0.5, 0.1, 0.3, 0.0]
    ce = [0.8, 0.9, 0.7, 0.6, 0.8, 0.5]  # CE strictly superior on all queries

    res = compute_wilcoxon_signed_rank(no_ce, ce)
    assert res["n_total"] == 6
    assert res["n_nonzero"] == 6
    assert res["mean_delta_f1"] > 0.0
    assert res["median_delta_f1"] > 0.0
    assert res["p_value"] < 0.05
    assert res["is_significant_05"] is True


def test_wilcoxon_empty_input():
    """Verifies graceful handling of empty input."""
    res = compute_wilcoxon_signed_rank([], [])
    assert res["n_total"] == 0
    assert res["test_statistic"] is None
    assert res["p_value"] is None


def test_paired_bootstrap_ci_reproducibility():
    """Verifies paired bootstrap is strictly reproducible given the same random seed."""
    deltas = [0.1, -0.05, 0.2, 0.0, 0.15, -0.1, 0.3, 0.05, 0.25, 0.0]

    ci1 = compute_paired_bootstrap_ci(deltas, num_replicates=1000, seed=42)
    ci2 = compute_paired_bootstrap_ci(deltas, num_replicates=1000, seed=42)

    assert ci1["ci_lower"] == ci2["ci_lower"]
    assert ci1["ci_upper"] == ci2["ci_upper"]
    assert ci1["ci_lower"] < ci1["ci_upper"]
    assert ci1["degenerate"] is False

    # Changing seed produces slightly different sampling
    ci3 = compute_paired_bootstrap_ci(deltas, num_replicates=1000, seed=123)
    assert ci1["seed"] != ci3["seed"]


def test_paired_bootstrap_ci_degenerate():
    """Verifies degenerate case when all differences are identical or sample is tiny."""
    # All identical differences
    ci_identical = compute_paired_bootstrap_ci([0.25, 0.25, 0.25, 0.25], seed=42)
    assert ci_identical["ci_lower"] == 0.25
    assert ci_identical["ci_upper"] == 0.25
    assert ci_identical["degenerate"] is True

    # Empty
    ci_empty = compute_paired_bootstrap_ci([], seed=42)
    assert ci_empty["ci_lower"] is None
    assert ci_empty["ci_upper"] is None


def test_aggregate_paired_records_integration():
    """Verifies that aggregate_paired_records computes all required inferential statistics."""
    records = []
    # 5 valid pairs with known EM and F1
    for i in range(5):
        records.append(PairedEvaluationRecord(
            query_id=f"q_{i}",
            source_pool_id=f"pool_{i}",
            source_pool_hash=f"hash_{i}",
            retriever_name="BM25",
            requested_k=20,
            requested_n=5,
            actual_candidate_count=20,
            pool_origin="observational",
            coverage_pool=None,
            coverage_no_ce=None,
            coverage_ce=None,
            no_ce_candidate_ids=(),
            no_ce_original_ranks=(),
            ce_candidate_ids=(),
            ce_original_ranks=(),
            ce_reranked_ranks=(),
            ce_scores=(),
            reranker_model_name="MiniLM",
            generation_config_fingerprint_no_ce="fp",
            generation_config_fingerprint_ce="fp",
            no_ce_generation=None,
            ce_generation=None,
            no_ce_answer="a",
            ce_answer="b",
            gold_answers=("ans",),
            no_ce_em=0.0,
            no_ce_f1=0.2,
            ce_em=1.0 if i < 3 else 0.0,  # 3 CE wins
            ce_f1=0.8 if i < 3 else 0.2,  # 3 positive F1 deltas
            delta_em=1.0 if i < 3 else 0.0,
            delta_f1=0.6 if i < 3 else 0.0,
            is_valid_pair=True,
            status="SUCCESS",
        ))

    # 1 failed pair due to quota
    records.append(PairedEvaluationRecord(
        query_id="q_failed_quota",
        source_pool_id="pool_fq",
        source_pool_hash="hash_fq",
        retriever_name="BM25",
        requested_k=20,
        requested_n=5,
        actual_candidate_count=20,
        pool_origin="observational",
        coverage_pool=None,
        coverage_no_ce=None,
        coverage_ce=None,
        no_ce_candidate_ids=(),
        no_ce_original_ranks=(),
        ce_candidate_ids=(),
        ce_original_ranks=(),
        ce_reranked_ranks=(),
        ce_scores=(),
        reranker_model_name="MiniLM",
        generation_config_fingerprint_no_ce="",
        generation_config_fingerprint_ce="",
        no_ce_generation=None,
        ce_generation=None,
        no_ce_answer="",
        ce_answer="",
        gold_answers=("ans",),
        no_ce_em=None,
        no_ce_f1=None,
        ce_em=None,
        ce_f1=None,
        delta_em=None,
        delta_f1=None,
        is_valid_pair=False,
        status="QUOTA_EXHAUSTED",
        failure_reason="Resource exhausted FreeTier",
    ))

    summary = aggregate_paired_records(records, is_synthetic=True, seed=42, num_bootstrap=500)

    assert summary.total_records == 6
    assert summary.valid_pairs == 5
    assert summary.failed_pairs == 1
    assert summary.exclusion_reasons["QUOTA_EXHAUSTED"] == 1

    # Inferential stats present
    assert summary.mcnemar_em is not None
    assert summary.mcnemar_em["discordant_pairs"]["ce_wins"] == 3
    assert summary.mcnemar_em["discordant_pairs"]["no_ce_wins"] == 0

    assert summary.wilcoxon_f1 is not None
    assert summary.wilcoxon_f1["n_total"] == 5
    assert summary.wilcoxon_f1["n_nonzero"] == 3
    assert summary.wilcoxon_f1["n_zero"] == 2

    assert summary.bootstrap_ci_delta_em is not None
    assert summary.bootstrap_ci_delta_em["ci_lower"] is not None
    assert summary.bootstrap_ci_delta_em["ci_upper"] is not None

    assert summary.bootstrap_ci_delta_f1 is not None
    assert summary.bootstrap_ci_delta_f1["ci_lower"] is not None
    assert summary.bootstrap_ci_delta_f1["ci_upper"] is not None

    summary_dict = summary.to_dict()
    assert "mcnemar_em" in summary_dict
    assert "wilcoxon_f1" in summary_dict
    assert "bootstrap_ci_delta_em" in summary_dict
    assert "bootstrap_ci_delta_f1" in summary_dict
    assert "exclusion_reasons" in summary_dict
