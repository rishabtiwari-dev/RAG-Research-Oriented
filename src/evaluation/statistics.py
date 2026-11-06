"""Inferential statistical analysis for paired No-CE vs. CE evaluation.

Implements rigorous hypothesis testing and uncertainty estimation for Sprint 4.6:
1. Exact Match (binary paired outcomes): McNemar's test with discordant pair table.
   - Exact binomial test for d < 25 discordant pairs.
   - Edwards continuity-corrected chi-squared test for d >= 25 discordant pairs.
2. Token F1 (continuous paired differences): Wilcoxon signed-rank test.
   - Pratt zero-difference handling policy.
   - Explicit zero-difference and degenerate distribution handling.
3. Paired bootstrap 95% confidence intervals:
   - Resamples complete query pairs deterministically using PCG64 PRNG.
   - Computes percentile confidence intervals for mean Delta EM and mean Delta F1.
4. Comprehensive reporting with sample sizes, test statistics, and p-values.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from scipy import stats


def compute_mcnemar_test(
    no_ce_binary: Sequence[float],
    ce_binary: Sequence[float],
) -> Dict[str, Any]:
    """Computes McNemar's test for paired binary Exact Match outcomes.

    Constructs the 2x2 contingency table:
        n00: No-CE = 0, CE = 0 (both incorrect)
        n01: No-CE = 0, CE = 1 (CE wins, discordant pair b)
        n10: No-CE = 1, CE = 0 (No-CE wins, discordant pair c)
        n11: No-CE = 1, CE = 1 (both correct)

    Args:
        no_ce_binary: Sequence of binary No-CE outcomes in {0, 1}.
        ce_binary: Sequence of binary CE outcomes in {0, 1}.

    Returns:
        Dictionary containing contingency table, test statistic, p-value, and method.
    """
    if len(no_ce_binary) != len(ce_binary):
        raise ValueError(
            f"Mismatched pair lengths: {len(no_ce_binary)} No-CE vs {len(ce_binary)} CE."
        )

    n_total = len(no_ce_binary)
    if n_total == 0:
        return {
            "n_total": 0,
            "contingency_table": {"n00": 0, "n01": 0, "n10": 0, "n11": 0},
            "discordant_pairs": {"ce_wins": 0, "no_ce_wins": 0, "total_discordant": 0},
            "point_estimate_delta_em": None,
            "test_statistic": None,
            "p_value": None,
            "method": "insufficient_data",
            "is_significant_05": False,
        }

    n00 = 0
    n01 = 0  # b: CE wins
    n10 = 0  # c: No-CE wins
    n11 = 0

    for n_val, c_val in zip(no_ce_binary, ce_binary):
        n_bin = 1 if n_val >= 0.5 else 0
        c_bin = 1 if c_val >= 0.5 else 0

        if n_bin == 0 and c_bin == 0:
            n00 += 1
        elif n_bin == 0 and c_bin == 1:
            n01 += 1
        elif n_bin == 1 and c_bin == 0:
            n10 += 1
        else:
            n11 += 1

    b = n01
    c = n10
    total_discordant = b + c
    delta_em = (b - c) / n_total

    if total_discordant == 0:
        return {
            "n_total": n_total,
            "contingency_table": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
            "discordant_pairs": {"ce_wins": b, "no_ce_wins": c, "total_discordant": 0},
            "point_estimate_delta_em": round(delta_em, 4),
            "test_statistic": 0.0,
            "p_value": 1.0,
            "method": "exact_binomial (zero discordant pairs)",
            "is_significant_05": False,
        }

    # When total discordant pairs < 25, use exact two-sided binomial test
    if total_discordant < 25:
        binom_res = stats.binomtest(k=b, n=total_discordant, p=0.5, alternative="two-sided")
        test_stat = float(min(b, c))
        p_val = float(binom_res.pvalue)
        method = "exact_binomial"
    else:
        # Edwards continuity-corrected asymptotic chi-squared test
        chi2_stat = float(((abs(b - c) - 1.0) ** 2) / total_discordant)
        p_val = float(stats.chi2.sf(chi2_stat, df=1))
        test_stat = chi2_stat
        method = "edwards_continuity_corrected_mcnemar"

    return {
        "n_total": n_total,
        "contingency_table": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
        "discordant_pairs": {"ce_wins": b, "no_ce_wins": c, "total_discordant": total_discordant},
        "point_estimate_delta_em": round(delta_em, 4),
        "test_statistic": round(test_stat, 4),
        "p_value": round(p_val, 6),
        "method": method,
        "is_significant_05": bool(p_val < 0.05),
    }


def compute_wilcoxon_signed_rank(
    no_ce_scores: Sequence[float],
    ce_scores: Sequence[float],
    zero_method: str = "pratt",
) -> Dict[str, Any]:
    """Computes the Wilcoxon signed-rank test on paired Token F1 scores.

    Args:
        no_ce_scores: Sequence of continuous No-CE F1 scores in [0.0, 1.0].
        ce_scores: Sequence of continuous CE F1 scores in [0.0, 1.0].
        zero_method: Zero-handling policy ('pratt' includes zeros in ranking).

    Returns:
        Dictionary containing sample counts, median/mean differences, test statistic, and p-value.
    """
    if len(no_ce_scores) != len(ce_scores):
        raise ValueError(
            f"Mismatched score lengths: {len(no_ce_scores)} No-CE vs {len(ce_scores)} CE."
        )

    n_total = len(no_ce_scores)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_nonzero": 0,
            "n_zero": 0,
            "mean_delta_f1": None,
            "median_delta_f1": None,
            "test_statistic": None,
            "p_value": None,
            "zero_method": zero_method,
            "method": "insufficient_data",
            "is_significant_05": False,
        }

    deltas = [c - n for n, c in zip(no_ce_scores, ce_scores)]
    nonzero_deltas = [d for d in deltas if abs(d) > 1e-7]
    n_nonzero = len(nonzero_deltas)
    n_zero = n_total - n_nonzero

    mean_delta = float(np.mean(deltas))
    median_delta = float(np.median(deltas))

    if n_nonzero == 0:
        return {
            "n_total": n_total,
            "n_nonzero": 0,
            "n_zero": n_zero,
            "mean_delta_f1": round(mean_delta, 4),
            "median_delta_f1": round(median_delta, 4),
            "test_statistic": 0.0,
            "p_value": 1.0,
            "zero_method": zero_method,
            "method": f"wilcoxon_{zero_method} (zero non-zero differences)",
            "is_significant_05": False,
        }

    try:
        w_res = stats.wilcoxon(
            x=ce_scores,
            y=no_ce_scores,
            zero_method=zero_method,
            alternative="two-sided",
        )
        test_stat = float(w_res.statistic)
        p_val = float(w_res.pvalue)
        method = f"wilcoxon_{zero_method}"
    except Exception as exc:
        test_stat = 0.0
        p_val = 1.0
        method = f"wilcoxon_fallback_error: {exc}"

    return {
        "n_total": n_total,
        "n_nonzero": n_nonzero,
        "n_zero": n_zero,
        "mean_delta_f1": round(mean_delta, 4),
        "median_delta_f1": round(median_delta, 4),
        "test_statistic": round(test_stat, 4),
        "p_value": round(p_val, 6),
        "zero_method": zero_method,
        "method": method,
        "is_significant_05": bool(p_val < 0.05),
    }


def compute_paired_bootstrap_ci(
    differences: Sequence[float],
    num_replicates: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Computes reproducible paired bootstrap percentile 95% confidence intervals.

    Resamples complete paired units (differences), preserving query-level pairing.

    Args:
        differences: Sequence of paired differences (CE - No-CE).
        num_replicates: Number of bootstrap iterations (default 2,000).
        seed: Deterministic PRNG seed for reproducibility.
        alpha: Significance level (default 0.05 for 95% CI).

    Returns:
        Dictionary containing lower bound, upper bound, and bootstrap configuration.
    """
    n = len(differences)
    if n == 0:
        return {
            "ci_lower": None,
            "ci_upper": None,
            "confidence_level": round(1.0 - alpha, 2),
            "num_replicates": num_replicates,
            "seed": seed,
            "method": "percentile_paired_bootstrap",
            "degenerate": True,
        }

    diff_arr = np.asarray(differences, dtype=np.float64)

    # Degenerate case: all differences identical or sample too small
    if n < 3 or np.all(diff_arr == diff_arr[0]):
        val = float(diff_arr[0])
        return {
            "ci_lower": round(val, 4),
            "ci_upper": round(val, 4),
            "confidence_level": round(1.0 - alpha, 2),
            "num_replicates": num_replicates,
            "seed": seed,
            "method": "percentile_paired_bootstrap (degenerate)",
            "degenerate": True,
        }

    rng = np.random.Generator(np.random.PCG64(seed))
    indices = rng.integers(0, n, size=(num_replicates, n))
    boot_means = np.mean(diff_arr[indices], axis=1)

    ci_lower = float(np.percentile(boot_means, (alpha / 2.0) * 100.0))
    ci_upper = float(np.percentile(boot_means, (1.0 - alpha / 2.0) * 100.0))

    return {
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "confidence_level": round(1.0 - alpha, 2),
        "num_replicates": num_replicates,
        "seed": seed,
        "method": "percentile_paired_bootstrap",
        "degenerate": False,
    }
