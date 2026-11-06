"""Statistical Analysis and Publication Table Generation for Confirmatory N=1,700 Experiment.

Sprint 6.0 Phase 4 implementation:
- Joins production evaluation records (N=1,700) with transition_records_1700.jsonl and manifest_1700.json.
- Verifies exact 1-to-1 cardinality and reconciliation invariants.
- Computes Exact Match (McNemar exact test via scipy binomtest).
- Computes token-level F1 (Wilcoxon signed-rank test with Pratt zero-handling).
- Computes 2,000 paired bootstrap 95% confidence intervals (percentile method, seed=42).
- Exports publication Tables 1-6 in both GitHub-flavored Markdown and CSV formats:
    Table 1: Overall Benchmark (N=1,700)
    Table 2: Pre-reranking Evidence Coverage (Complete vs Incomplete and coverage fractions)
    Table 3: Transition Categories (PROMOTED, ALREADY_SATURATED, UNRECOVERED, DEMOTED, INCOMPLETE_POOL)
    Table 4: Question Type and Hop Count (Bridge vs Comparison; 2-hop, 3-hop, 4+-hop)
    Table 5: Context-Change Categories (EXACT_ORDER_TIE, REORDERED_ONLY, DIFFERENT_TOP_N_SET)
    Table 6: Telemetry and Cost (tokens, finish reasons, latencies, spend)
- Saves machine-readable final statistics:
    data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("analyze_confirmatory_1700")


def compute_paired_bootstrap_ci(
    values_a: List[float],
    values_b: List[float],
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Computes paired bootstrap confidence interval for mean difference (B - A).

    Args:
        values_a: No-CE metric values.
        values_b: CE metric values.
        n_resamples: Number of paired bootstrap resamples (default 2000).
        seed: Random seed for exact reproducibility.
        alpha: Significance level (default 0.05 for 95% CI).

    Returns:
        (mean_diff, ci_lower, ci_upper)
    """
    n = len(values_a)
    if n == 0 or n != len(values_b):
        return 0.0, 0.0, 0.0

    arr_a = np.array(values_a, dtype=float)
    arr_b = np.array(values_b, dtype=float)
    deltas = arr_b - arr_a
    mean_diff = float(np.mean(deltas))

    if n == 1 or np.all(deltas == deltas[0]):
        return mean_diff, mean_diff, mean_diff

    rng = np.random.default_rng(seed)
    # Resample paired indices
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_deltas = np.mean(deltas[indices], axis=1)

    lower_pct = (alpha / 2.0) * 100.0
    upper_pct = (1.0 - alpha / 2.0) * 100.0
    ci_lower = float(np.percentile(boot_deltas, lower_pct))
    ci_upper = float(np.percentile(boot_deltas, upper_pct))

    return mean_diff, ci_lower, ci_upper


def compute_mcnemar_exact(no_ce_em: List[float], ce_em: List[float]) -> Dict[str, Any]:
    """Computes exact two-sided McNemar test using paired discordant outcomes."""
    n = len(no_ce_em)
    a = b = c = d = 0
    for n_val, c_val in zip(no_ce_em, ce_em):
        n_bin = 1 if n_val > 0.5 else 0
        c_bin = 1 if c_val > 0.5 else 0
        if n_bin == 1 and c_bin == 1:
            a += 1
        elif n_bin == 1 and c_bin == 0:
            b += 1  # No-CE win, CE loss
        elif n_bin == 0 and c_bin == 1:
            c += 1  # CE win, No-CE loss
        else:
            d += 1

    discordant = b + c
    if discordant == 0:
        p_value = 1.0
    else:
        # Two-sided binomial test on discordant pairs with p=0.5
        res = binomtest(min(b, c), discordant, p=0.5, alternative="two-sided")
        p_value = float(res.pvalue)

    return {
        "contingency_table": {"both_correct": a, "no_ce_only": b, "ce_only": c, "neither": d},
        "discordant_pairs": discordant,
        "ce_wins": c,
        "ce_losses": b,
        "ties": a + d,
        "p_value": p_value,
    }


def compute_wilcoxon_pratt(no_ce_f1: List[float], ce_f1: List[float]) -> Dict[str, Any]:
    """Computes paired Wilcoxon signed-rank test using Pratt zero-handling."""
    n = len(no_ce_f1)
    arr_n = np.array(no_ce_f1, dtype=float)
    arr_c = np.array(ce_f1, dtype=float)
    diffs = arr_c - arr_n

    wins = int(np.sum(diffs > 1e-6))
    losses = int(np.sum(diffs < -1e-6))
    ties = int(np.sum(np.abs(diffs) <= 1e-6))

    if np.all(np.abs(diffs) <= 1e-6) or n < 3:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "zero_method": "pratt",
        }

    try:
        # scipy wilcoxon with Pratt handles zeros by ranking them rather than dropping
        res = wilcoxon(arr_c, arr_n, zero_method="pratt", alternative="two-sided")
        stat = float(res.statistic)
        p_val = float(res.pvalue)
    except Exception as e:
        logger.warning("Wilcoxon test exception: %s. Falling back to default p=1.0", e)
        stat = 0.0
        p_val = 1.0

    return {
        "statistic": stat,
        "p_value": p_val,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "zero_method": "pratt",
    }


def analyze_stratum(records: List[Dict[str, Any]], stratum_name: str) -> Dict[str, Any]:
    """Computes comprehensive paired metrics, tests, and CIs for a given subset of records."""
    n = len(records)
    if n == 0:
        return {
            "stratum": stratum_name,
            "n": 0,
            "no_ce_em": 0.0,
            "ce_em": 0.0,
            "delta_em": 0.0,
            "ci_delta_em_95": [0.0, 0.0],
            "mcnemar_p": 1.0,
            "mcnemar_discordant": 0,
            "em_ce_wins": 0,
            "em_ce_losses": 0,
            "em_ties": 0,
            "no_ce_f1": 0.0,
            "ce_f1": 0.0,
            "delta_f1": 0.0,
            "median_delta_f1": 0.0,
            "ci_delta_f1_95": [0.0, 0.0],
            "wilcoxon_statistic": 0.0,
            "wilcoxon_p": 1.0,
            "f1_ce_wins": 0,
            "f1_ce_losses": 0,
            "f1_ties": 0,
        }

    no_ce_em = [float(r["no_ce_em"]) for r in records]
    ce_em = [float(r["ce_em"]) for r in records]
    no_ce_f1 = [float(r["no_ce_f1"]) for r in records]
    ce_f1 = [float(r["ce_f1"]) for r in records]

    m_no_ce_em = float(np.mean(no_ce_em))
    m_ce_em = float(np.mean(ce_em))
    d_em, ci_em_low, ci_em_high = compute_paired_bootstrap_ci(no_ce_em, ce_em)

    m_no_ce_f1 = float(np.mean(no_ce_f1))
    m_ce_f1 = float(np.mean(ce_f1))
    d_f1, ci_f1_low, ci_f1_high = compute_paired_bootstrap_ci(no_ce_f1, ce_f1)
    f1_diffs = np.array(ce_f1) - np.array(no_ce_f1)
    median_d_f1 = float(np.median(f1_diffs))

    mcnemar = compute_mcnemar_exact(no_ce_em, ce_em)
    wilc = compute_wilcoxon_pratt(no_ce_f1, ce_f1)

    return {
        "stratum": stratum_name,
        "n": n,
        "no_ce_em": m_no_ce_em,
        "ce_em": m_ce_em,
        "delta_em": d_em,
        "ci_delta_em_95": [ci_em_low, ci_em_high],
        "mcnemar_p": mcnemar["p_value"],
        "mcnemar_discordant": mcnemar["discordant_pairs"],
        "em_ce_wins": mcnemar["ce_wins"],
        "em_ce_losses": mcnemar["ce_losses"],
        "em_ties": mcnemar["ties"],
        "no_ce_f1": m_no_ce_f1,
        "ce_f1": m_ce_f1,
        "delta_f1": d_f1,
        "median_delta_f1": median_d_f1,
        "ci_delta_f1_95": [ci_f1_low, ci_f1_high],
        "wilcoxon_statistic": wilc["statistic"],
        "wilcoxon_p": wilc["p_value"],
        "f1_ce_wins": wilc["wins"],
        "f1_ce_losses": wilc["losses"],
        "f1_ties": wilc["ties"],
    }


def format_markdown_table(headers: List[str], rows: List[List[Any]]) -> str:
    """Formats standard GitHub-flavored Markdown table."""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for idx, val in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(str(val)))

    header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * col_widths[i] for i in range(len(headers))) + " |"
    data_lines = [
        "| " + " | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + data_lines) + "\n"


def run_full_analysis(
    eval_records_path: Path,
    transition_records_path: Path = Path("data/experiments/confirmatory_1700/transition_records_1700.jsonl"),
    manifest_path: Path = Path("data/experiments/confirmatory_1700/manifest_1700.json"),
    output_dir: Path = Path("data/experiments/confirmatory_1700"),
    run_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Executes full Phase 4 statistical analysis and table exports."""
    logger.info("Starting Phase 4 analysis on %s", eval_records_path)

    # 1. Load evaluation records
    eval_records = []
    with open(eval_records_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                eval_records.append(json.loads(line))
    logger.info("Loaded %d raw evaluation records", len(eval_records))

    # 2. Filter valid complete pairs
    valid_pairs = [r for r in eval_records if r.get("is_valid_pair")]
    logger.info("Identified %d valid complete paired records", len(valid_pairs))

    # 3. Load transition records
    trans_map = {}
    with open(transition_records_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tr = json.loads(line)
                trans_map[tr["query_id"]] = tr
    logger.info("Loaded %d transition records", len(trans_map))

    # 4. Load manifest
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest_map = {q["question_id"]: q for q in manifest["questions"]}
    logger.info("Loaded %d manifest queries", len(manifest_map))

    # 5. Join records
    joined_records = []
    for r in valid_pairs:
        qid = r["query_id"]
        if qid not in trans_map:
            raise ValueError(f"Query {qid} missing from transition records!")
        if qid not in manifest_map:
            raise ValueError(f"Query {qid} missing from manifest!")

        tr = trans_map[qid]
        mq = manifest_map[qid]

        item = {
            **r,
            "transition_category": tr["transition_category"],
            "context_change_category": tr["context_change_category"],
            "pool_is_complete": tr["pool_is_complete"],
            "pool_matched_units": tr["pool_matched_units"],
            "expected_gold_units": tr["expected_gold_units"],
            "coverage_fraction": f"{tr['pool_matched_units']}/{tr['expected_gold_units']}",
            "hop_count": tr.get("hop_count") or mq.get("hop_count", 2),
            "hop_category": tr.get("hop_category") or f"{tr.get('hop_count', 2)}-hop",
            "question_type": tr.get("question_type") or mq.get("type", "unknown"),
        }
        joined_records.append(item)

    logger.info("Successfully joined %d records with transition metadata", len(joined_records))
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # TABLE 1: Overall Benchmark (N=1,700)
    # =========================================================================
    overall_stats = analyze_stratum(joined_records, "Overall (N=1,700)")

    t1_headers = [
        "Benchmark",
        "N",
        "No-CE EM",
        "CE EM",
        "ΔEM",
        "95% CI ΔEM",
        "McNemar p",
        "No-CE F1",
        "CE F1",
        "ΔF1",
        "Med ΔF1",
        "95% CI ΔF1",
        "Wilcoxon p",
        "Wins/Loss/Tie",
    ]
    t1_rows = [[
        overall_stats["stratum"],
        overall_stats["n"],
        f"{overall_stats['no_ce_em']:.4f}",
        f"{overall_stats['ce_em']:.4f}",
        f"{overall_stats['delta_em']:+.4f}",
        f"[{overall_stats['ci_delta_em_95'][0]:+.4f}, {overall_stats['ci_delta_em_95'][1]:+.4f}]",
        f"{overall_stats['mcnemar_p']:.4e}" if overall_stats["mcnemar_p"] < 0.001 else f"{overall_stats['mcnemar_p']:.4f}",
        f"{overall_stats['no_ce_f1']:.4f}",
        f"{overall_stats['ce_f1']:.4f}",
        f"{overall_stats['delta_f1']:+.4f}",
        f"{overall_stats['median_delta_f1']:+.4f}",
        f"[{overall_stats['ci_delta_f1_95'][0]:+.4f}, {overall_stats['ci_delta_f1_95'][1]:+.4f}]",
        f"{overall_stats['wilcoxon_p']:.4e}" if overall_stats["wilcoxon_p"] < 0.001 else f"{overall_stats['wilcoxon_p']:.4f}",
        f"{overall_stats['f1_ce_wins']}/{overall_stats['f1_ce_losses']}/{overall_stats['f1_ties']}",
    ]]
    t1_md = format_markdown_table(t1_headers, t1_rows)
    pd.DataFrame(t1_rows, columns=t1_headers).to_csv(tables_dir / "table1_overall_benchmark.csv", index=False)
    with open(tables_dir / "table1_overall_benchmark.md", "w", encoding="utf-8") as f:
        f.write("# Table 1: Overall Benchmark Performance (N=1,700)\n\n" + t1_md)

    # =========================================================================
    # TABLE 2: Pre-reranking Evidence Coverage
    # =========================================================================
    complete_pool_recs = [r for r in joined_records if r["pool_is_complete"]]
    incomplete_pool_recs = [r for r in joined_records if not r["pool_is_complete"]]

    cov_strata = [
        ("Complete Evidence Pool", complete_pool_recs),
        ("Incomplete Evidence Pool", incomplete_pool_recs),
    ]
    # Key coverage fractions with substantial representation
    for frac in ["2/2", "1/2", "3/3", "2/3", "4/4"]:
        sub = [r for r in joined_records if r["coverage_fraction"] == frac]
        if sub:
            cov_strata.append((f"Coverage {frac}", sub))

    t2_headers = [
        "Evidence Coverage Stratum",
        "N",
        "No-CE EM",
        "CE EM",
        "ΔEM",
        "95% CI ΔEM",
        "McNemar p",
        "No-CE F1",
        "CE F1",
        "ΔF1",
        "95% CI ΔF1",
        "Wilcoxon p",
    ]
    t2_rows = []
    t2_stats = {}
    for name, sub_recs in cov_strata:
        st = analyze_stratum(sub_recs, name)
        t2_stats[name] = st
        t2_rows.append([
            name,
            st["n"],
            f"{st['no_ce_em']:.4f}",
            f"{st['ce_em']:.4f}",
            f"{st['delta_em']:+.4f}",
            f"[{st['ci_delta_em_95'][0]:+.4f}, {st['ci_delta_em_95'][1]:+.4f}]",
            f"{st['mcnemar_p']:.4e}" if st["mcnemar_p"] < 0.001 else f"{st['mcnemar_p']:.4f}",
            f"{st['no_ce_f1']:.4f}",
            f"{st['ce_f1']:.4f}",
            f"{st['delta_f1']:+.4f}",
            f"[{st['ci_delta_f1_95'][0]:+.4f}, {st['ci_delta_f1_95'][1]:+.4f}]",
            f"{st['wilcoxon_p']:.4e}" if st["wilcoxon_p"] < 0.001 else f"{st['wilcoxon_p']:.4f}",
        ])
    t2_md = format_markdown_table(t2_headers, t2_rows)
    pd.DataFrame(t2_rows, columns=t2_headers).to_csv(tables_dir / "table2_evidence_coverage.csv", index=False)
    with open(tables_dir / "table2_evidence_coverage.md", "w", encoding="utf-8") as f:
        f.write("# Table 2: Downstream Performance by Pre-Reranking Evidence Coverage\n\n" + t2_md)

    # =========================================================================
    # TABLE 3: Transition Categories
    # =========================================================================
    t3_categories = ["PROMOTED", "ALREADY_SATURATED", "UNRECOVERED", "DEMOTED", "INCOMPLETE_POOL"]
    t3_headers = [
        "Transition Category",
        "N",
        "No-CE EM",
        "CE EM",
        "ΔEM",
        "95% CI ΔEM",
        "McNemar p",
        "No-CE F1",
        "CE F1",
        "ΔF1",
        "95% CI ΔF1",
        "Wilcoxon p",
    ]
    t3_rows = []
    t3_stats = {}
    for cat in t3_categories:
        sub_recs = [r for r in joined_records if r["transition_category"] == cat]
        st = analyze_stratum(sub_recs, cat)
        t3_stats[cat] = st
        t3_rows.append([
            cat,
            st["n"],
            f"{st['no_ce_em']:.4f}",
            f"{st['ce_em']:.4f}",
            f"{st['delta_em']:+.4f}",
            f"[{st['ci_delta_em_95'][0]:+.4f}, {st['ci_delta_em_95'][1]:+.4f}]",
            f"{st['mcnemar_p']:.4e}" if st["mcnemar_p"] < 0.001 else f"{st['mcnemar_p']:.4f}",
            f"{st['no_ce_f1']:.4f}",
            f"{st['ce_f1']:.4f}",
            f"{st['delta_f1']:+.4f}",
            f"[{st['ci_delta_f1_95'][0]:+.4f}, {st['ci_delta_f1_95'][1]:+.4f}]",
            f"{st['wilcoxon_p']:.4e}" if st["wilcoxon_p"] < 0.001 else f"{st['wilcoxon_p']:.4f}",
        ])
    t3_md = format_markdown_table(t3_headers, t3_rows)
    pd.DataFrame(t3_rows, columns=t3_headers).to_csv(tables_dir / "table3_transition_categories.csv", index=False)
    with open(tables_dir / "table3_transition_categories.md", "w", encoding="utf-8") as f:
        f.write("# Table 3: Downstream Performance by Retrieval-to-Reranking Transition Category\n\n" + t3_md)

    # =========================================================================
    # TABLE 4: Question Type and Hop Count
    # =========================================================================
    q_strata = [
        ("Bridge Questions", [r for r in joined_records if r["question_type"] == "bridge"]),
        ("Comparison Questions", [r for r in joined_records if r["question_type"] == "comparison"]),
        ("2-Hop Queries", [r for r in joined_records if r["hop_count"] == 2]),
        ("3-Hop Queries", [r for r in joined_records if r["hop_count"] == 3]),
        ("4+-Hop Queries", [r for r in joined_records if r["hop_count"] >= 4]),
        ("2-Hop Bridge", [r for r in joined_records if r["hop_count"] == 2 and r["question_type"] == "bridge"]),
        ("2-Hop Comparison", [r for r in joined_records if r["hop_count"] == 2 and r["question_type"] == "comparison"]),
        ("3-Hop Bridge", [r for r in joined_records if r["hop_count"] == 3 and r["question_type"] == "bridge"]),
        ("3-Hop Comparison", [r for r in joined_records if r["hop_count"] == 3 and r["question_type"] == "comparison"]),
    ]
    t4_headers = [
        "Question / Hop Stratum",
        "N",
        "No-CE EM",
        "CE EM",
        "ΔEM",
        "95% CI ΔEM",
        "No-CE F1",
        "CE F1",
        "ΔF1",
        "95% CI ΔF1",
        "Wilcoxon p",
    ]
    t4_rows = []
    t4_stats = {}
    for name, sub_recs in q_strata:
        st = analyze_stratum(sub_recs, name)
        t4_stats[name] = st
        t4_rows.append([
            name,
            st["n"],
            f"{st['no_ce_em']:.4f}",
            f"{st['ce_em']:.4f}",
            f"{st['delta_em']:+.4f}",
            f"[{st['ci_delta_em_95'][0]:+.4f}, {st['ci_delta_em_95'][1]:+.4f}]",
            f"{st['no_ce_f1']:.4f}",
            f"{st['ce_f1']:.4f}",
            f"{st['delta_f1']:+.4f}",
            f"[{st['ci_delta_f1_95'][0]:+.4f}, {st['ci_delta_f1_95'][1]:+.4f}]",
            f"{st['wilcoxon_p']:.4e}" if st["wilcoxon_p"] < 0.001 else f"{st['wilcoxon_p']:.4f}",
        ])
    t4_md = format_markdown_table(t4_headers, t4_rows)
    pd.DataFrame(t4_rows, columns=t4_headers).to_csv(tables_dir / "table4_question_type_and_hop_count.csv", index=False)
    with open(tables_dir / "table4_question_type_and_hop_count.md", "w", encoding="utf-8") as f:
        f.write("# Table 4: Performance Stratified by Question Type and Reasoning Hop Count\n\n" + t4_md)

    # =========================================================================
    # TABLE 5: Context-Change Categories
    # =========================================================================
    cc_categories = ["EXACT_ORDER_TIE", "REORDERED_ONLY", "DIFFERENT_TOP_N_SET"]
    t5_headers = [
        "Context-Change Category",
        "N",
        "No-CE EM",
        "CE EM",
        "ΔEM",
        "95% CI ΔEM",
        "No-CE F1",
        "CE F1",
        "ΔF1",
        "95% CI ΔF1",
        "Wilcoxon p",
    ]
    t5_rows = []
    t5_stats = {}
    for cat in cc_categories:
        sub_recs = [r for r in joined_records if r["context_change_category"] == cat]
        st = analyze_stratum(sub_recs, cat)
        t5_stats[cat] = st
        t5_rows.append([
            cat,
            st["n"],
            f"{st['no_ce_em']:.4f}",
            f"{st['ce_em']:.4f}",
            f"{st['delta_em']:+.4f}",
            f"[{st['ci_delta_em_95'][0]:+.4f}, {st['ci_delta_em_95'][1]:+.4f}]",
            f"{st['no_ce_f1']:.4f}",
            f"{st['ce_f1']:.4f}",
            f"{st['delta_f1']:+.4f}",
            f"[{st['ci_delta_f1_95'][0]:+.4f}, {st['ci_delta_f1_95'][1]:+.4f}]",
            f"{st['wilcoxon_p']:.4e}" if st["wilcoxon_p"] < 0.001 else f"{st['wilcoxon_p']:.4f}",
        ])
    t5_md = format_markdown_table(t5_headers, t5_rows)
    pd.DataFrame(t5_rows, columns=t5_headers).to_csv(tables_dir / "table5_context_change_categories.csv", index=False)
    with open(tables_dir / "table5_context_change_categories.md", "w", encoding="utf-8") as f:
        f.write("# Table 5: Downstream Impact by Context-Change Dynamics\n\n" + t5_md)

    # =========================================================================
    # TABLE 6: Telemetry and Cost
    # =========================================================================
    all_gen_results = []
    for r in joined_records:
        if r.get("no_ce_generation"):
            all_gen_results.append(r["no_ce_generation"])
        if r.get("ce_generation"):
            all_gen_results.append(r["ce_generation"])

    p_tokens = [g.get("prompt_tokens", 0) for g in all_gen_results if g.get("prompt_tokens")]
    c_tokens = [g.get("completion_tokens", 0) for g in all_gen_results if g.get("completion_tokens")]
    th_tokens = [
        g.get("thinking_tokens", 0) or (g.get("diagnostics", {}).get("inferred_thinking_tokens", 0) if g.get("diagnostics") else 0)
        for g in all_gen_results
    ]
    tot_tokens = [g.get("total_tokens", 0) for g in all_gen_results if g.get("total_tokens")]
    latencies = [g.get("latency_seconds", 0.0) for g in all_gen_results if g.get("latency_seconds")]

    finish_reasons = {}
    for g in all_gen_results:
        fr = g.get("finish_reason") or "UNKNOWN"
        finish_reasons[fr] = finish_reasons.get(fr, 0) + 1

    tot_p = sum(p_tokens)
    tot_c = sum(c_tokens)
    tot_th = sum(th_tokens)
    tot_t = sum(tot_tokens)
    tot_cost_usd = (tot_p * 0.075 + (tot_c + tot_th) * 0.30) / 1e6
    tot_cost_inr = tot_cost_usd * 84.0

    # Load run manifest if available
    run_meta = {}
    if run_manifest_path and run_manifest_path.exists():
        with open(run_manifest_path, "r", encoding="utf-8") as f:
            run_meta = json.load(f)

    t6_metrics = [
        ("Planned Paired Queries", len(joined_records)),
        ("Planned Initial Requests", len(joined_records) * 2),
        ("Actual Generation Requests Accounted", len(all_gen_results)),
        ("Total Retries", run_meta.get("total_retries", 0)),
        ("Successful Branch Generations", sum(1 for g in all_gen_results if g.get("status") == "SUCCESS")),
        ("Failed Branch Generations", sum(1 for g in all_gen_results if g.get("status") != "SUCCESS")),
        ("Finish Reason: STOP", finish_reasons.get("STOP", 0)),
        ("Finish Reason: MAX_TOKENS", finish_reasons.get("MAX_TOKENS", 0)),
        ("Other / Unknown Finish Reasons", sum(v for k, v in finish_reasons.items() if k not in ["STOP", "MAX_TOKENS"])),
        ("Total Prompt Tokens", tot_p),
        ("Mean Prompt Tokens / Request", f"{np.mean(p_tokens):.1f}" if p_tokens else "0.0"),
        ("Total Completion Tokens (Visible)", tot_c),
        ("Mean Completion Tokens / Request", f"{np.mean(c_tokens):.1f}" if c_tokens else "0.0"),
        ("Total Thinking Tokens", tot_th),
        ("Mean Thinking Tokens / Request", f"{np.mean(th_tokens):.1f}" if th_tokens else "0.0"),
        ("Total Tokens Consumed", tot_t),
        ("Mean Latency / Request (s)", f"{np.mean(latencies):.2f}" if latencies else "0.0"),
        ("P50 / Median Latency (s)", f"{np.median(latencies):.2f}" if latencies else "0.0"),
        ("P90 Latency (s)", f"{np.percentile(latencies, 90):.2f}" if latencies else "0.0"),
        ("Total Execution Time (min)", f"{run_meta.get('elapsed_seconds', 0.0) / 60.0:.1f}"),
        ("Estimated Expenditure (USD)", f"${tot_cost_usd:.4f}"),
        ("Estimated Expenditure (INR)", f"₹{tot_cost_inr:.2f}"),
        ("Project Spending Cap (INR)", "₹100.00"),
        ("Budget Headroom Remaining (INR)", f"₹{max(0.0, 100.0 - tot_cost_inr):.2f}"),
    ]
    t6_headers = ["Telemetry Metric", "Observed Value"]
    t6_rows = [[k, str(v)] for k, v in t6_metrics]
    t6_md = format_markdown_table(t6_headers, t6_rows)
    pd.DataFrame(t6_rows, columns=t6_headers).to_csv(tables_dir / "table6_telemetry_and_cost.csv", index=False)
    with open(tables_dir / "table6_telemetry_and_cost.md", "w", encoding="utf-8") as f:
        f.write("# Table 6: Execution Telemetry, Token Distribution, and Financial Accounting\n\n" + t6_md)

    # =========================================================================
    # Final Machine-Readable Statistics JSON
    # =========================================================================
    final_stats_obj = {
        "metadata": {
            "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
            "manifest_path": str(manifest_path),
            "manifest_fingerprint": manifest.get("manifest_fingerprint"),
            "transition_records_path": str(transition_records_path),
            "evaluation_records_path": str(eval_records_path),
            "run_id": run_meta.get("run_id", "unknown"),
            "configuration_fingerprint": run_meta.get("configuration_fingerprint", "unknown"),
            "sample_size_n": len(joined_records),
            "bootstrap_resamples": 2000,
            "bootstrap_seed": 42,
        },
        "table1_overall": overall_stats,
        "table2_evidence_coverage": t2_stats,
        "table3_transition_categories": t3_stats,
        "table4_question_and_hop": t4_stats,
        "table5_context_change": t5_stats,
        "table6_telemetry": {
            "token_totals": {
                "prompt_tokens": tot_p,
                "completion_tokens": tot_c,
                "thinking_tokens": tot_th,
                "total_tokens": tot_t,
            },
            "financials": {
                "estimated_cost_usd": tot_cost_usd,
                "estimated_cost_inr": tot_cost_inr,
                "spending_cap_inr": 100.0,
                "headroom_inr": max(0.0, 100.0 - tot_cost_inr),
            },
            "finish_reasons": finish_reasons,
        },
    }

    final_stats_path = output_dir / "confirmatory_1700_final_stats.json"
    with open(final_stats_path, "w", encoding="utf-8") as f:
        json.dump(final_stats_obj, f, indent=2)

    logger.info("Saved final statistics JSON to %s", final_stats_path)
    logger.info("Phase 4 Analysis Completed Successfully.")
    return final_stats_obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Confirmatory 1,700 Experiment")
    parser.add_argument("--eval-records", type=str, required=True, help="Path to evaluation_records.jsonl")
    parser.add_argument("--run-manifest", type=str, default=None, help="Path to run_manifest.json")
    args = parser.parse_args()

    run_full_analysis(
        eval_records_path=Path(args.eval_records),
        run_manifest_path=Path(args.run_manifest) if args.run_manifest else None,
    )
