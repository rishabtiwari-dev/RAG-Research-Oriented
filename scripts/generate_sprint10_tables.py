"""scripts/generate_sprint10_tables.py

Deterministic, publication-grade LaTeX booktabs table generator for:
"Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG"

Generates 6 LaTeX table files in `paper/tables/`:
  - Table 1: paper/tables/table1_overall_benchmark.tex
  - Table 2: paper/tables/table2_evidence_coverage.tex
  - Table 3: paper/tables/table3_transition_categories.tex
  - Table 4: paper/tables/table4_question_topology.tex
  - Table 5: paper/tables/table5_context_change.tex
  - Table 6: paper/tables/table6_telemetry_and_truncation.tex

Strictly 100% offline: zero external network calls, zero API queries, zero file mutations to frozen artifacts.

Data-provenance policy: every statistical quantity (sample size, means, deltas, 95% CIs, win/loss/tie
counts, raw p-values, partition-aligned Holm-Bonferroni adjusted p-values, Cohen's d_z) is read
programmatically from `final_manuscript_stats_v1.json`. Telemetry quantities in Table 6 are recomputed
from the frozen evaluation ledgers and reconciled against the same JSON. Only descriptive prose and
configuration labels are literal strings.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "paper" / "tables"
CONF_DIR = PROJECT_ROOT / "data" / "experiments" / "confirmatory_1700"
STATS_V1_PATH = CONF_DIR / "final_manuscript_stats_v1.json"
TRANSITION_PATH = CONF_DIR / "transition_records_1700.jsonl"
CONF_EVAL_PATH = CONF_DIR / "runs" / "confirmatory_20k_5n_20261029_095900" / "evaluation_records.jsonl"
PILOT_EVAL_PATH = PROJECT_ROOT / "data" / "pilot" / "runs" / "pilot_20k_5n_20261027_183528" / "evaluation_records.jsonl"

# Published pricing constants (documented in the statistics JSON, `pricing_formula_used_by_script`).
USD_PER_M_PROMPT = 0.075
USD_PER_M_OUTPUT = 0.30
INR_PER_USD = 84.0

# Map of partition key in `secondary_analyses` -> partition-aligned Holm family key.
PARTITION_FAMILY = {
    "table2_pool_completeness_binary": "family_2a_pre_reranking_parent_pool_partition",
    "table2_granular_coverage_fractions_5": "family_2b_pre_reranking_granular_coverage_fractions_5",
    "table3_transition_categories": "family_3_post_reranking_transition_categories_5",
    "table4_question_type_partition_2": "family_4a_pre_reranking_question_type_partition_2",
    "table4_hop_count_partition_3": "family_4b_pre_reranking_hop_count_partition_3",
    "table4_question_x_hop_6_cells": "family_4c_pre_reranking_question_x_hop_6_cells",
    "table5_context_change": "family_5_post_reranking_context_change_partition_3",
}


# ----------------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------------
def fmt_int(n: int) -> str:
    """LaTeX thousands grouping: 1700 -> 1{,}700."""
    s = f"{int(n):,}"
    return s.replace(",", "{,}")


def fmt_signed(val: float, decimals: int = 2) -> str:
    r = round(val, decimals)
    if r < 0:
        return f"$-${abs(r):.{decimals}f}"
    return f"+{abs(r):.{decimals}f}"


def fmt_pct(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}\\%"


def fmt_pp(val: float, decimals: int = 2) -> str:
    return f"{fmt_signed(val, decimals)}~pp"


def fmt_ci(ci: List[float], decimals: int = 2) -> str:
    return f"[{fmt_signed(ci[0], decimals)}, {fmt_signed(ci[1], decimals)}]"


def fmt_p(val: float) -> str:
    if val >= 1e-3:
        return f"{val:.4f}"
    mantissa, exponent = f"{val:.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def fmt_dz(val: Optional[float], status: Optional[str] = None) -> str:
    if val is None or status == "undefined_zero_variance":
        return "undefined"
    if val == 0:
        return "0.0000"
    return fmt_signed(val, 4)


CLEAN_CATEGORY_LABELS: Dict[str, str] = {
    "PROMOTED": "Promoted",
    "ALREADY_SATURATED": "Already Saturated",
    "UNRECOVERED": "Unrecovered",
    "DEMOTED": "Demoted",
    "INCOMPLETE_POOL": "Incomplete Pool",
    "DIFFERENT_TOP_N_SET": "Different Top-N Set",
    "REORDERED_ONLY": "Reordered Only",
    "EXACT_ORDER_TIE": "Exact Order Tie",
}


def textsc(name: str) -> str:
    """Canonical category name -> clean small-caps LaTeX without underscores (e.g. DIFFERENT_TOP_N_SET -> \\textsc{Different Top-N Set})."""
    clean = CLEAN_CATEGORY_LABELS.get(name, " ".join(w.capitalize() for w in name.split("_")))
    return f"\\textsc{{{clean}}}"


def sum_expr(ns: List[int]) -> str:
    return " + ".join(fmt_int(n) for n in ns) + " = " + fmt_int(sum(ns))


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def _load_valid_pairs(path: Path, expected: int) -> List[Dict[str, Any]]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                if r.get("is_valid_pair"):
                    pairs.append(r)
    assert len(pairs) == expected, f"{path.name}: expected {expected} valid pairs, found {len(pairs)}"
    return pairs


def load_authoritative_data() -> Dict[str, Any]:
    with open(STATS_V1_PATH, "r", encoding="utf-8") as f:
        stats_v1 = json.load(f)

    transitions = []
    with open(TRANSITION_PATH, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                transitions.append(json.loads(ln))
    assert len(transitions) == 1700

    return {
        "stats_v1": stats_v1,
        "conf_pairs": _load_valid_pairs(CONF_EVAL_PATH, 1700),
        "pilot_pairs": _load_valid_pairs(PILOT_EVAL_PATH, 50),
        "transitions": transitions,
    }


def adjusted_p_lookup(stats: Dict[str, Any], partition_key: str) -> Dict[str, Tuple[float, float]]:
    """stratum -> (EM partition-aligned Holm-adjusted p, F1 partition-aligned Holm-adjusted p)."""
    fam = stats["partition_aligned_holm_bonferroni_families"][PARTITION_FAMILY[partition_key]]
    em = {m["stratum"]: m["holm_adjusted_p"] for m in fam["em_family"]["members_in_table_order"]}
    f1 = {m["stratum"]: m["holm_adjusted_p"] for m in fam["f1_family"]["members_in_table_order"]}
    assert set(em) == set(f1)
    return {k: (em[k], f1[k]) for k in em}


def holm_family_details(stats: Dict[str, Any], partition_key: str, stratum: str) -> Dict[str, Any]:
    """Return single-metric and joint Holm-Bonferroni parameters for `stratum` in `partition_key`."""
    fam = stats["partition_aligned_holm_bonferroni_families"][PARTITION_FAMILY[partition_key]]
    em_m = next(m for m in fam["em_family"]["members_in_table_order"] if m["stratum"] == stratum)
    f1_m = next(m for m in fam["f1_family"]["members_in_table_order"] if m["stratum"] == stratum)
    jt_em = next(m for m in fam["joint_em_f1_family"]["members_in_table_order"] if m["stratum"] == stratum and m["metric"] == "EM")
    jt_f1 = next(m for m in fam["joint_em_f1_family"]["members_in_table_order"] if m["stratum"] == stratum and m["metric"] == "F1")
    return {
        "family_size_m_per_metric": fam["em_family"]["family_size_m"],
        "family_size_2m_joint": fam["joint_em_f1_family"]["family_size_m"],
        "em_adjusted_p": em_m["holm_adjusted_p"],
        "f1_adjusted_p": f1_m["holm_adjusted_p"],
        "em_joint_adjusted_p": jt_em["holm_adjusted_p"],
        "f1_joint_adjusted_p": jt_f1["holm_adjusted_p"],
    }


# ----------------------------------------------------------------------------
# Shared unified single-tabular builders (Tables 2-5)
# ----------------------------------------------------------------------------
UNIFIED_HEADER = (
    " & & \\multicolumn{6}{c}{\\textbf{Exact Match (EM, \\%)}} & \\multicolumn{6}{c}{\\textbf{Token $F_1$ Score (\\%)}} \\\\\n"
    "\\cmidrule(lr){3-8} \\cmidrule(lr){9-14}\n"
    "\\textbf{{LABEL}} & \\textbf{$n$} "
    "& \\textbf{No-CE} & \\textbf{CE} & \\twoline{\\textbf{$\\Delta$ (pp)}}{\\textbf{[95\\% CI]}} & \\textbf{W/L/T} & \\twoline{\\textbf{$p_{\\text{raw}}$}}{\\textbf{($p_{\\text{HB}}$)}} & \\textbf{$d_z$} "
    "& \\textbf{No-CE} & \\textbf{CE} & \\twoline{\\textbf{$\\Delta$ (pp)}}{\\textbf{[95\\% CI]}} & \\textbf{W/L/T} & \\twoline{\\textbf{$p_{\\text{raw}}$}}{\\textbf{($p_{\\text{HB}}$)}} & \\textbf{$d_z$} \\\\\n"
)


def unified_row(label: str, s: Dict[str, Any], adj: Tuple[float, float]) -> str:
    return (
        f"{label} & {fmt_int(s['n'])} "
        f"& {s['no_ce_em_pct']:.2f} & {s['ce_em_pct']:.2f} "
        f"& \\twoline{{{fmt_signed(s['delta_em_pp'])}}}{{{fmt_ci(s['ci_delta_em_95_pp'])}}} "
        f"& {s['em_ce_wins']}/{s['em_ce_losses']}/{s['em_ties']} "
        f"& \\twoline{{{fmt_p(s['mcnemar_p'])}}}{{({fmt_p(adj[0])})}} "
        f"& {fmt_dz(s['cohens_dz_em'], s['cohens_dz_em_status'])} "
        f"& {s['no_ce_f1_pct']:.2f} & {s['ce_f1_pct']:.2f} "
        f"& \\twoline{{{fmt_signed(s['delta_f1_pp'])}}}{{{fmt_ci(s['ci_delta_f1_95_pp'])}}} "
        f"& {s['f1_ce_wins']}/{s['f1_ce_losses']}/{s['f1_ties']} "
        f"& \\twoline{{{fmt_p(s['wilcoxon_p'])}}}{{({fmt_p(adj[1])})}} "
        f"& {fmt_dz(s['cohens_dz_f1'], s['cohens_dz_f1_status'])} \\\\\n"
    )


def panel_rows(stats: Dict[str, Any], partition_key: str, labels: List[Tuple[str, str]]) -> Tuple[str, List[int]]:
    """Return (unified rows, n list) for a partition."""
    strata = stats["secondary_analyses"][partition_key]
    adj = adjusted_p_lookup(stats, partition_key)
    rows, ns = "", []
    for key, label in labels:
        s = strata[key]
        rows += unified_row(label, s, adj[key])
        ns.append(s["n"])
    return rows, ns


def multi_panel_table(
    caption: str,
    label: str,
    col_label: str,
    panels: List[Tuple[str, str]],
    notes: str,
) -> str:
    """panels: list of (panel title, unified rows)."""
    body = ""
    for i, (title, rows) in enumerate(panels):
        if i > 0:
            body += "\\midrule\n"
        if title:
            body += f"\\multicolumn{{14}}{{l}}{{\\textit{{\\textbf{{{title}}}}}}} \\\\\n"
        body += rows

    return (
        "\\begin{table*}[t]\n\\centering\n\\small\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}l r r r c c c r r r c c c r@{}}\n\\toprule\n"
        + UNIFIED_HEADER.replace("{LABEL}", col_label)
        + "\\midrule\n" + body + "\\bottomrule\n\\end{tabular}%\n}\n"
        "\\vspace{1ex}\n"
        "\\begin{minipage}{\\textwidth}\n\\footnotesize\n"
        f"{notes}\n"
        "\\end{minipage}\n\\end{table*}\n"
    )


# ============================================================================
# TABLE 1: Overall Benchmark Performance
# ============================================================================
def generate_table1(data: Dict[str, Any]) -> str:
    p = data["stats_v1"]["primary_paired_comparison"]
    cont = p["mcnemar_contingency"]
    n = p["n"]
    n_disc_em = p["b_ce_em_wins"] + p["c_no_ce_em_wins"]

    def row(name: str, nce: str, ce: str, d: str, ci: str, dz: str, disc: str, raw: float, hb: float) -> str:
        return (
            f"{name} & {fmt_int(n)} & {nce} & {ce} & {d} & {ci} & {dz} & {disc} & {fmt_p(raw)} & {fmt_p(hb)} \\\\\n"
        )

    rows = row(
        "Exact Match (EM)",
        fmt_pct(p["no_ce_em_pct"]), fmt_pct(p["ce_em_pct"]), fmt_pp(p["delta_em_pp"]),
        fmt_ci(p["ci_delta_em_95_pp"]), fmt_dz(p["cohens_dz_em"], p["cohens_dz_em_status"]),
        f"{p['b_ce_em_wins']} / {p['c_no_ce_em_wins']}", p["mcnemar_p"], p["mcnemar_p_holm_primary"],
    ) + row(
        "Token $F_1$ Score",
        fmt_pct(p["no_ce_f1_pct"]), fmt_pct(p["ce_f1_pct"]), fmt_pp(p["delta_f1_pp"]),
        fmt_ci(p["ci_delta_f1_95_pp"]), fmt_dz(p["cohens_dz_f1"], p["cohens_dz_f1_status"]),
        f"{p['f1_ce_wins']} / {p['f1_ce_losses']}", p["wilcoxon_p"], p["wilcoxon_p_holm_primary"],
    )

    caption = (
        f"\\textbf{{Overall Benchmark Paired Generation Performance ($N = {fmt_int(n)}$).}} Primary confirmatory comparison between "
        f"un-reranked first-stage BM25 selection (No-CE) and cross-encoder reranking (CE) across ${fmt_int(n)}$ multi-hop queries "
        f"(${fmt_int(2 * n)}$ paired branch generations). Both branches use the identical prompt template and greedy generator "
        "(Google Gemini Flash thinking model, \\texttt{gemini-2.5-flash} API tier recorded under harness configuration identifier \\texttt{gemini-3.8-flash}, $T = 0.0$, budget $= 1{,}024$ tokens). Differences ($\\Delta$) represent paired treatment effects "
        "(CE $-$ No-CE) in percentage points. Intervals are 95\\% paired percentile bootstrap confidence intervals ($B = 2{,}000$ resamples, "
        "seed $= 42$). Significance is evaluated using two-sided exact McNemar tests for Exact Match and two-sided Pratt-Wilcoxon "
        "signed-rank tests for Token $F_1$, with the familywise error rate controlled at $\\alpha_{\\text{FWER}} = 0.05$ across the two "
        "primary metrics via Holm-Bonferroni step-down correction ($m = 2$). Discordant counts are CE wins / No-CE wins."
    )
    notes = (
        f"\\textit{{Notes:}} On EM, $b = {p['b_ce_em_wins']}$ CE wins and $c = {p['c_no_ce_em_wins']}$ No-CE wins "
        f"({n_disc_em} discordant pairs); ${fmt_int(p['em_ties'])}$ queries were concordant "
        f"(${cont['n00_both_incorrect']}$ both incorrect, ${cont['n11_both_correct']}$ both correct). The Edwards continuity-corrected statistic is "
        f"$\\chi^2_{{\\text{{Edwards}}}} = {p['mcnemar_edwards_chi2']:.2f}$. On Token $F_1$, CE scored higher on ${p['f1_ce_wins']}$ queries, "
        f"No-CE scored higher on ${p['f1_ce_losses']}$, and ${fmt_int(p['f1_ties'])}$ were tied (Pratt-Wilcoxon $W = {p['wilcoxon_statistic']:,.1f}$). "
        "$p_{\\text{HB}}$ denotes the Holm-Bonferroni adjusted $p$-value within the primary family. "
        f"Paired Cohen's $d_z = \\bar{{\\Delta}} / s_{{\\Delta}}$ uses the within-query difference standard deviations "
        f"($s_{{\\Delta,\\text{{EM}}}} = {p['delta_em_sd']:.4f}$, $s_{{\\Delta,F_1}} = {p['delta_f1_sd']:.4f}$)."
    )
    return (
        "\\begin{table*}[t]\n\\centering\n\\footnotesize\n"
        f"\\caption{{{caption}}}\n\\label{{tab:overall_benchmark}}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}l c r r c c c c c c@{}}\n\\toprule\n"
        "\\textbf{Evaluation Metric} & \\textbf{Pairs ($N$)} & \\textbf{No-CE} & \\textbf{CE} & \\textbf{Paired $\\Delta$ (pp)} & "
        "\\textbf{95\\% Bootstrap CI} & \\textbf{Paired $d_z$} & \\textbf{Discordant ($b / c$)} & \\textbf{Raw $p$} & "
        "\\textbf{Adjusted $p_{\\text{HB}}$} \\\\\n\\midrule\n"
        + rows
        + "\\bottomrule\n\\end{tabular}%\n}\n\\vspace{1ex}\n\\begin{minipage}{\\textwidth}\n\\footnotesize\n"
        f"{notes}\n\\end{{minipage}}\n\\end{{table*}}\n"
    )


# ============================================================================
# TABLE 2: Pre-Reranking Evidence Coverage Strata
# ============================================================================
def generate_table2(data: Dict[str, Any]) -> str:
    stats = data["stats_v1"]
    binary_labels = [("Complete Evidence Pool", "Complete Evidence Pool"), ("Incomplete Evidence Pool", "Incomplete Evidence Pool")]
    gran_keys = list(stats["secondary_analyses"]["table2_granular_coverage_fractions_5"].keys())
    gran_labels = []
    for k in gran_keys:
        frac = k.replace("Coverage ", "")
        a, b = frac.split("/")
        gran_labels.append((k, f"{k} ({'Complete' if a == b else 'Partial'})"))

    a_rows, a_ns = panel_rows(stats, "table2_pool_completeness_binary", binary_labels)
    b_rows, b_ns = panel_rows(stats, "table2_granular_coverage_fractions_5", gran_labels)
    n_total = stats["primary_paired_comparison"]["n"]
    assert sum(a_ns) == n_total
    gran_total = stats["partition_aligned_holm_bonferroni_families"]["family_2b_pre_reranking_granular_coverage_fractions_5"][
        "total_sample_n_across_rows"
    ]
    assert sum(b_ns) == gran_total  # the five reported strata cover only a subset of the benchmark

    caption = (
        "\\textbf{Downstream Generation Accuracy Gated by Pre-Reranking Candidate Pool Evidence Coverage.} Paired treatment effects "
        "stratified by initial BM25 candidate pool ($K = 20$) coverage. Panel A partitions the confirmatory benchmark into mutually "
        f"exclusive and exhaustive subsets by binary evidence completeness (${sum_expr(a_ns)}$). Panel B reports five granular "
        f"sentence-level supporting-fact coverage strata (${sum_expr(b_ns)}$), which cover {fmt_int(sum(b_ns))} of the {fmt_int(n_total)} queries; "
        f"the remaining {fmt_int(n_total - sum(b_ns))} queries fall in other coverage fractions that are not reported here. $p_{{\\text{{HB}}}}$ is controlled via Holm-Bonferroni step-down within the "
        f"partition-aligned single-metric families ($m = {len(a_ns)}$ for Panel A, $m = {len(b_ns)}$ for Panel B, per metric); W/L/T denotes CE wins / No-CE wins / ties."
    )
    cp = stats["secondary_analyses"]["table2_pool_completeness_binary"]["Complete Evidence Pool"]
    ip = stats["secondary_analyses"]["table2_pool_completeness_binary"]["Incomplete Evidence Pool"]
    ip_h = holm_family_details(stats, "table2_pool_completeness_binary", "Incomplete Evidence Pool")
    t3_ip = holm_family_details(stats, "table3_transition_categories", "INCOMPLETE_POOL")
    notes = (
        f"\\textit{{Notes:}} In complete pools ($n = {fmt_int(cp['n'])}$) the cross-encoder improves EM by {fmt_pp(cp['delta_em_pp'])} and $F_1$ by "
        f"{fmt_pp(cp['delta_f1_pp'])}; in incomplete pools ($n = {fmt_int(ip['n'])}$) the EM change is {fmt_pp(ip['delta_em_pp'])} "
        f"{fmt_ci(ip['ci_delta_em_95_pp'])} ($p_{{\\text{{raw}}}} = {fmt_p(ip['mcnemar_p'])}$, $p_{{\\text{{HB}}}} = {fmt_p(ip_h['em_adjusted_p'])}$, null). "
        f"For Incomplete Evidence Pool token $F_1$ ({fmt_pp(ip['delta_f1_pp'])}, {fmt_ci(ip['ci_delta_f1_95_pp'])}, $p_{{\\text{{raw}}}} = {fmt_p(ip['wilcoxon_p'])}$), "
        f"rejecting Complete Evidence Pool at step 1 in Panel A (Family 2a, $m = {ip_h['family_size_m_per_metric']}$) leaves step-down multiplier $1$, yielding single-metric "
        f"$p_{{\\text{{HB}}}} = {fmt_p(ip_h['f1_adjusted_p'])}$ and joint EM+$F_1$ $p_{{\\text{{HB,Jt}}}} = {fmt_p(ip_h['f1_joint_adjusted_p'])}$ ($2m = {ip_h['family_size_2m_joint']}$); "
        f"when the identical $n = {fmt_int(ip['n'])}$ stratum is evaluated inside the five-category transition family of Table~\\ref{{tab:transition_categories}} "
        f"(Family 3, $m = {t3_ip['family_size_m_per_metric']}$), its single-metric adjusted value is $p_{{\\text{{HB}}}} = {fmt_p(t3_ip['f1_adjusted_p'])}$. "
        "We therefore treat incomplete-pool token $F_1$ as borderline / family-dependent and EM as null. "
        "Pool-completeness and coverage strata are defined before reranking and constitute pre-treatment conditioning strata."
    )
    return multi_panel_table(
        caption, "tab:evidence_coverage", "Coverage Stratum",
        [
            ("Panel A: Binary Pre-Reranking Candidate Pool Completeness Partition", a_rows),
            ("Panel B: Granular Evidence-Unit Supporting Fact Coverage Strata", b_rows),
        ],
        notes,
    )


# ============================================================================
# TABLE 3: Post-Reranking Evidence Transition Categories
# ============================================================================
def generate_table3(data: Dict[str, Any]) -> str:
    stats = data["stats_v1"]
    keys = list(stats["secondary_analyses"]["table3_transition_categories"].keys())
    labels = [(k, textsc(k)) for k in keys]
    rows, ns = panel_rows(stats, "table3_transition_categories", labels)
    t = stats["secondary_analyses"]["table3_transition_categories"]
    n_total = stats["primary_paired_comparison"]["n"]
    assert sum(ns) == n_total

    caption = (
        "\\textbf{Downstream Treatment Effects Across Post-Reranking Evidence Transition Categories.} Observational decomposition of "
        "downstream paired performance conditional on observed gold-document movement across the top-5 context boundary. Transition "
        f"categories form an exhaustive partition of the $N = {fmt_int(n_total)}$ confirmatory benchmark (${sum_expr(ns)}$). "
        f"$p_{{\\text{{HB}}}}$ is computed within the {len(ns)}-category single-metric transition family ($m = {len(ns)}$ per metric); W/L/T denotes CE wins / No-CE wins / ties."
    )

    def line(k: str, desc: str) -> str:
        s = t[k]
        return (
            f"In {textsc(k)} ($n = {fmt_int(s['n'])}$), {desc}: {fmt_pp(s['delta_em_pp'])} EM "
            f"(${s['em_ce_wins']}$ CE wins vs. ${s['em_ce_losses']}$ losses, paired $d_z$ = {fmt_dz(s['cohens_dz_em'], s['cohens_dz_em_status'])}). "
        )

    unrec = t["UNRECOVERED"]
    unrec_h = holm_family_details(stats, "table3_transition_categories", "UNRECOVERED")
    inc = t["INCOMPLETE_POOL"]
    inc_h = holm_family_details(stats, "table3_transition_categories", "INCOMPLETE_POOL")
    t2_inc_h = holm_family_details(stats, "table2_pool_completeness_binary", "Incomplete Evidence Pool")

    notes = (
        "\\textit{Methodological Note:} Transition categories are post-reranking observational decompositions conditional on observed document "
        "movement across the top-5 boundary, not independently randomized experimental arms. They describe where downstream accuracy changes "
        "occurred rather than pre-treatment causal mechanisms. "
        + line("PROMOTED", "reranking moved missing gold documents into the top-5 context")
        + line("ALREADY_SATURATED", "all gold evidence was already in the BM25 top-5 context and reranking changed")
        + line("DEMOTED", "reranking displaced gold evidence out of the top-5 context, changing")
        + f"For {textsc('UNRECOVERED')} ($n = {fmt_int(unrec['n'])}$), EM is non-significant ({fmt_pp(unrec['delta_em_pp'])}, $p_{{\\text{{HB}}}} = {fmt_p(unrec_h['em_adjusted_p'])}$), "
        f"whereas token $F_1$ ({fmt_pp(unrec['delta_f1_pp'])}, $p_{{\\text{{raw}}}} = {fmt_p(unrec['wilcoxon_p'])}$) yields single-metric "
        f"$p_{{\\text{{HB}}}} = {fmt_p(unrec_h['f1_adjusted_p'])}$ ($m = {unrec_h['family_size_m_per_metric']}$) but joint EM+$F_1$ "
        f"$p_{{\\text{{HB,Jt}}}} = {fmt_p(unrec_h['f1_joint_adjusted_p'])}$ ($2m = {unrec_h['family_size_2m_joint']}$). "
        f"Similarly, {textsc('INCOMPLETE_POOL')} ($n = {fmt_int(inc['n'])}$) is identical to Incomplete Evidence Pool in Table~\\ref{{tab:evidence_coverage}} Panel~A: "
        f"its $F_1$ $p_{{\\text{{raw}}}} = {fmt_p(inc['wilcoxon_p'])}$ yields single-metric $p_{{\\text{{HB}}}} = {fmt_p(inc_h['f1_adjusted_p'])}$ here ($m = {inc_h['family_size_m_per_metric']}$) "
        f"versus $p_{{\\text{{HB}}}} = {fmt_p(t2_inc_h['f1_adjusted_p'])}$ in Table~\\ref{{tab:evidence_coverage}} Panel~A ($m = {t2_inc_h['family_size_m_per_metric']}$, joint $p_{{\\text{{HB,Jt}}}} = {fmt_p(t2_inc_h['f1_joint_adjusted_p'])}$). "
        "Both token $F_1$ results are therefore interpreted as borderline / family-dependent while EM is null."
    )
    return multi_panel_table(caption, "tab:transition_categories", "Transition Category", [("", rows)], notes)


# ============================================================================
# TABLE 4: Question Topology & Hop Count
# ============================================================================
def generate_table4(data: Dict[str, Any]) -> str:
    stats = data["stats_v1"]
    a_rows, a_ns = panel_rows(
        stats, "table4_question_type_partition_2",
        [("Bridge Questions", "Bridge Questions"), ("Comparison Questions", "Comparison Questions")],
    )
    b_rows, b_ns = panel_rows(
        stats, "table4_hop_count_partition_3",
        [("2-Hop Queries", "2-Hop Evidence Units"), ("3-Hop Queries", "3-Hop Evidence Units"), ("4+-Hop Queries", "4+-Hop Evidence Units")],
    )
    cell_keys = list(stats["secondary_analyses"]["table4_question_x_hop_6_cells"].keys())
    c_rows, c_ns = panel_rows(stats, "table4_question_x_hop_6_cells", [(k, k) for k in cell_keys])
    n_total = stats["primary_paired_comparison"]["n"]
    assert sum(a_ns) == sum(b_ns) == sum(c_ns) == n_total

    caption = (
        f"\\textbf{{Downstream Reranking Efficacy Stratified by Question Topology and Hop Count.}} Paired performance across question types "
        f"and evidence hop-count units ($N = {fmt_int(n_total)}$). Panel A partitions the benchmark by semantic topology (${sum_expr(a_ns)}$). "
        f"Panel B partitions by required evidence units (${sum_expr(b_ns)}$). Panel C details the cross-classified interaction strata "
        f"(${sum_expr(c_ns)}$). $p_{{\\text{{HB}}}}$ is evaluated within partition-aligned families ($m = {len(a_ns)}$ for Panel A, "
        f"$m = {len(b_ns)}$ for Panel B, $m = {len(c_ns)}$ for Panel C, per metric); W/L/T denotes CE wins / No-CE wins / ties."
    )

    # Promotion / saturation / unrecovered / demotion rates inside complete pools, recomputed from the frozen transition ledger.
    def pool_stats(qtype: str) -> Tuple[int, int, int, int, int]:
        rows = [r for r in data["transitions"] if r["question_type"] == qtype and r["pool_is_complete"]]
        return (
            len(rows),
            sum(1 for r in rows if r["transition_category"] == "PROMOTED"),
            sum(1 for r in rows if r["transition_category"] == "ALREADY_SATURATED"),
            sum(1 for r in rows if r["transition_category"] == "UNRECOVERED"),
            sum(1 for r in rows if r["transition_category"] == "DEMOTED"),
        )

    cn, cprom, csat, cunrec, cdem = pool_stats("comparison")
    bn, bprom, bsat, bunrec, bdem = pool_stats("bridge")
    br = stats["secondary_analyses"]["table4_question_type_partition_2"]["Bridge Questions"]
    co = stats["secondary_analyses"]["table4_question_type_partition_2"]["Comparison Questions"]
    notes = (
        f"\\textit{{Notes:}} Comparison questions show a {fmt_pp(co['delta_em_pp'])} EM gain versus {fmt_pp(br['delta_em_pp'])} for Bridge questions. "
        f"Within complete pools ($n = {fmt_int(bn)} + {fmt_int(cn)} = {fmt_int(cn + bn)}$), comparison queries ($n = {fmt_int(cn)}$) have a "
        f"{100 * cprom / cn:.2f}\\% promotion rate (${cprom} / {cn}$), {100 * csat / cn:.2f}\\% already saturated (${csat} / {cn}$), "
        f"{100 * cunrec / cn:.2f}\\% unrecovered (${cunrec} / {cn}$), and {100 * cdem / cn:.2f}\\% (${cdem} / {cn}$) demotions, "
        f"whereas bridge queries ($n = {fmt_int(bn)}$) have a {100 * bprom / bn:.2f}\\% promotion rate (${bprom} / {bn}$), "
        f"{100 * bsat / bn:.2f}\\% already saturated (${bsat} / {bn}$), {100 * bunrec / bn:.2f}\\% unrecovered (${bunrec} / {bn}$), and "
        f"a {100 * bdem / bn:.2f}\\% demotion rate (${bdem} / {bn}$). Hop-count units denote the number of required gold supporting-fact units; "
        "every query requires exactly two gold documents. Panel C cells with small $n$ (notably the 4+-Hop and 3-Hop Comparison cells) "
        "have wide intervals; see $p_{\\text{HB}}$ for which cells remain significant after correction."
    )
    return multi_panel_table(
        caption, "tab:question_topology", "Structural Stratum",
        [
            ("Panel A: Question Topology Partition", a_rows),
            ("Panel B: Supporting Fact Hop-Count Partition", b_rows),
            ("Panel C: Topology $\\times$ Hop-Count Interaction Strata", c_rows),
        ],
        notes,
    )


# ============================================================================
# TABLE 5: Context-Change Dynamics
# ============================================================================
def generate_table5(data: Dict[str, Any]) -> str:
    stats = data["stats_v1"]
    order = ["DIFFERENT_TOP_N_SET", "REORDERED_ONLY", "EXACT_ORDER_TIE"]
    sec5 = stats["secondary_analyses"]["table5_context_change"]
    assert set(order) == set(sec5.keys())
    rows, ns = panel_rows(stats, "table5_context_change", [(k, textsc(k)) for k in order])
    n_total = stats["primary_paired_comparison"]["n"]
    assert sum(ns) == n_total

    d, r, e = sec5["DIFFERENT_TOP_N_SET"], sec5["REORDERED_ONLY"], sec5["EXACT_ORDER_TIE"]
    caption = (
        "\\textbf{Downstream Performance Gated by Context-Change Dynamics.} Exhaustive partition of the "
        f"$N = {fmt_int(n_total)}$ benchmark by observed top-5 document modifications (${sum_expr(ns)}$). The table evaluates whether "
        "downstream reranker gains coincide with document-set replacement or with within-window reordering alone. "
        f"$p_{{\\text{{HB}}}}$ is controlled via Holm-Bonferroni correction within the {len(ns)}-category context-change family "
        f"($m = {len(ns)}$ per metric); W/L/T denotes CE wins / No-CE wins / ties."
    )
    notes = (
        f"\\textit{{Notes:}} {textsc('DIFFERENT_TOP_N_SET')} ($n = {fmt_int(d['n'])}$, {100 * d['n'] / n_total:.2f}\\%): the cross-encoder selected at least one "
        f"document not in the BM25 top-5 context ({d['em_ce_wins']} CE wins vs. {d['em_ce_losses']} losses on EM, paired $d_z$ = {fmt_dz(d['cohens_dz_em'])}; "
        f"{d['f1_ce_wins']} wins vs. {d['f1_ce_losses']} losses on $F_1$, $d_z$ = {fmt_dz(d['cohens_dz_f1'])}). "
        f"{textsc('REORDERED_ONLY')} ($n = {r['n']}$, {100 * r['n'] / n_total:.2f}\\%): the top-5 set was identical but differently ordered. "
        f"EM shows {r['em_ce_wins']} CE wins, {r['em_ce_losses']} No-CE wins and {r['em_ties']} ties ($\\Delta\\text{{EM}}$ = {fmt_pp(r['delta_em_pp'])}, "
        f"95\\% CI {fmt_ci(r['ci_delta_em_95_pp'])}, raw $p$ = {fmt_p(r['mcnemar_p'])}, $d_z$ = {fmt_dz(r['cohens_dz_em'])}); "
        f"$\\Delta F_1$ = {fmt_pp(r['delta_f1_pp'])} (95\\% CI {fmt_ci(r['ci_delta_f1_95_pp'])}, raw $p$ = {fmt_p(r['wilcoxon_p'])}, "
        f"$d_z$ = {fmt_dz(r['cohens_dz_f1'])}). Both intervals contain zero, but with $n = {r['n']}$ this is compatible with a null effect rather than "
        f"proof of equivalence. {textsc('EXACT_ORDER_TIE')} ($n = {e['n']}$, {100 * e['n'] / n_total:.2f}\\%): the top-5 set and ordering were identical, "
        f"all paired differences are zero ($s_{{\\Delta}} = {e['delta_em_sd']:.1f}$), paired $d_z$ is {fmt_dz(e['cohens_dz_em'], e['cohens_dz_em_status'])}, "
        "and the bootstrap intervals are degenerate."
    )
    return multi_panel_table(caption, "tab:context_change", "Context Change Category", [("", rows)], notes)


# ============================================================================
# TABLE 6: Generation Telemetry & Truncation Forensics
# ============================================================================
def _dist(vals: List[float]) -> Tuple[float, float]:
    return statistics.mean(vals), statistics.stdev(vals)


def generate_table6(data: Dict[str, Any]) -> str:
    stats_v1 = data["stats_v1"]
    tele = stats_v1["telemetry_and_accounting"]
    prov = stats_v1["experiment_provenance"]
    pilot_pairs, conf_pairs = data["pilot_pairs"], data["conf_pairs"]

    # ---- Pilot (thinking tokens inferred: total - prompt - completion) ----
    pb = []
    for p in pilot_pairs:
        pb.append(("NO_CE", p["no_ce_generation"]))
        pb.append(("CE", p["ce_generation"]))
    p_prompt = [b["prompt_tokens"] for _, b in pb]
    p_comp = [b["completion_tokens"] for _, b in pb]
    p_think = [b["total_tokens"] - b["prompt_tokens"] - b["completion_tokens"] for _, b in pb]
    p_pt, p_ct, p_th, p_tt = sum(p_prompt), sum(p_comp), sum(p_think), sum(b["total_tokens"] for _, b in pb)
    assert p_pt + p_ct + p_th == p_tt
    p_ceiling = [(k, b) for k, b in pb if b["total_tokens"] - b["prompt_tokens"] == 124]
    p_ceiling_no = sum(1 for k, _ in p_ceiling if k == "NO_CE")
    p_ceiling_ce = len(p_ceiling) - p_ceiling_no
    p_usd = p_pt * USD_PER_M_PROMPT / 1e6 + (p_ct + p_th) * USD_PER_M_OUTPUT / 1e6
    p_inr = p_usd * INR_PER_USD

    # ---- Confirmatory (thinking tokens and finish reasons directly recorded) ----
    cb = []
    for p in conf_pairs:
        cb.append((p["query_id"], "NO_CE", p["no_ce_generation"]))
        cb.append((p["query_id"], "CE", p["ce_generation"]))
    c_prompt = [b["prompt_tokens"] for _, _, b in cb]
    # `completion_tokens` is null for branches with an empty visible answer (recorded total == prompt + thinking); count as 0.
    c_comp = [b["completion_tokens"] or 0 for _, _, b in cb]
    c_think = [b["thinking_tokens"] for _, _, b in cb]
    c_pt, c_ct, c_th = sum(c_prompt), sum(c_comp), sum(c_think)
    c_tt = sum(b["total_tokens"] for _, _, b in cb)
    tt = tele["token_totals"]
    assert (c_pt, c_ct, c_th, c_tt) == (tt["prompt_tokens"], tt["completion_tokens"], tt["thinking_tokens"], tt["total_tokens"])
    assert c_pt + c_ct + c_th == c_tt
    n_branches = len(cb)
    finish = tele["finish_reasons"]
    c_stop, c_max = finish["STOP"], finish["MAX_TOKENS"]
    assert c_stop + c_max == n_branches
    max_rows = [(q, br, b) for q, br, b in cb if b["finish_reason"] == "MAX_TOKENS"]
    assert len(max_rows) == c_max
    c_usd = c_pt * USD_PER_M_PROMPT / 1e6 + (c_ct + c_th) * USD_PER_M_OUTPUT / 1e6
    c_inr = c_usd * INR_PER_USD
    fin = tele["financials"]
    assert abs(c_usd - fin["estimated_cost_usd"]) < 1e-9
    cost_acc = tele["cost_accounting_transparency"]
    cap_obs = cost_acc["checkpoint_q381_spend_cap_observation"]
    recon = tele["dispatched_vs_reconciled_reconciliation"]

    pm, ps = _dist(p_prompt)
    cm, cs = _dist(c_prompt)
    pcm, pcs = _dist(p_comp)
    ccm, ccs = _dist(c_comp)
    ptm, pts = _dist(p_think)
    ctm, cts = _dist(c_think)
    ct_med = statistics.median(c_think)
    n_pairs_p, n_pairs_c = len(pilot_pairs), len(conf_pairs)
    pilot_ceiling_pct = 100 * len(p_ceiling) / len(pb)
    ids = ", ".join(
        f"\\texttt{{{q}}} (index {next(i for i, x in enumerate(conf_pairs, 1) if x['query_id'] == q)}, {br.replace('_', '-')})"
        for q, br, _ in max_rows
    )
    max_think = sorted({b["thinking_tokens"] for _, _, b in max_rows})
    max_think_str = "/".join(str(x) for x in max_think)

    caption = (
        "\\textbf{Generation Telemetry, Reasoning Overhead, and Truncation Forensics.} Comparison between the Exploratory Pilot "
        f"($N = {n_pairs_p}$ pairs, ${len(pb)}$ branches) and the Confirmatory Evaluation ($N = {fmt_int(n_pairs_c)}$ pairs, ${fmt_int(n_branches)}$ branches). "
        "Both protocols use the Google Gemini Flash thinking model (\\texttt{gemini-2.5-flash} API tier at \\$0.075 input and \\$0.30 output-plus-thinking per $1\\text{M}$ tokens, recorded under the harness configuration identifier \\texttt{gemini-3.8-flash} in \\texttt{run\\_config.json}, \\texttt{evaluation\\_records.jsonl}, and the frozen SHA-256 configuration fingerprints) under greedy decoding ($T = 0.0$, top\\_p $= 1.0$) with identical prompt construction. "
        "In the Exploratory Pilot, internal reasoning tokens are inferred to have competed with visible answer generation under a shared "
        f"$128$-token ceiling; ${len(p_ceiling)}$ of ${len(pb)}$ branches (${pilot_ceiling_pct:.1f}\\%$) ended at the observed $124$-token output limit. "
        "Raising the output budget to $1{,}024$ tokens in the Confirmatory Evaluation reduced ceiling terminations to "
        f"${c_max}$ of ${fmt_int(n_branches)}$ branches (${100 * c_stop / n_branches:.2f}\\%$ clean \\textsc{{Stop}} terminations)."
    )

    return rf"""\begin{{table*}}[t]
\centering
\small
\caption{{{caption}}}
\label{{tab:telemetry_and_truncation}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l l l@{{}}}}
\toprule
\textbf{{Protocol Parameter / Telemetry Metric}} & \textbf{{Exploratory Pilot ($N = {n_pairs_p}$)}} & \textbf{{Confirmatory Evaluation ($N = {fmt_int(n_pairs_c)}$)}} \\
\midrule
\multicolumn{{3}}{{l}}{{\textit{{\textbf{{Panel A: Generation Configuration \& Operational Parameters}}}}}} \\
Generator Model Identifier (Harness / API Tier) & \texttt{{gemini-3.8-flash}} (\texttt{{gemini-2.5-flash}} tier) & \texttt{{{prov['generation_model']}}} (\texttt{{gemini-2.5-flash}} tier) \\
Decoding Strategy & Greedy ($T = 0.0$, top\_p $= 1.0$) & Greedy ($T = {prov['decoding_parameters']['temperature']}$, top\_p $= {prov['decoding_parameters']['top_p']}$) \\
Configured Output Token Ceiling (\texttt{{max\_tokens}}) & $128$ tokens & ${fmt_int(prov['decoding_parameters']['max_output_tokens'])}$ tokens \\
Configuration Fingerprint & \texttt{{{prov['pilot_configuration_fingerprint'][:32]}...}} & \texttt{{{prov['configuration_fingerprint'][:32]}...}} \\
Total Evaluated Branch Generations & ${len(pb)}$ branches (${n_pairs_p}$ valid pairs) & ${fmt_int(n_branches)}$ branches (${fmt_int(n_pairs_c)}$ valid pairs) \\
\midrule
\multicolumn{{3}}{{l}}{{\textit{{\textbf{{Panel B: Token Accounting (Measured vs. Inferred Distributions)}}}}}} \\
Prompt Tokens: Total (Mean $\pm$ SD) & ${fmt_int(p_pt)}$ (${pm:.1f} \pm {ps:.1f}$) & ${fmt_int(c_pt)}$ (${cm:.1f} \pm {cs:.1f}$) \\
Visible Completion Tokens: Total (Mean $\pm$ SD) & ${fmt_int(p_ct)}$ (${pcm:.2f} \pm {pcs:.2f}$) & ${fmt_int(c_ct)}$ (${ccm:.2f} \pm {ccs:.2f}$, Median: ${statistics.median(c_comp):g}$) \\
Thinking Tokens: Measurement Status & \textbf{{Inferred}} (total $-$ prompt $-$ completion) & \textbf{{Measured}} (API usage metadata) \\
Thinking Tokens: Total (Mean $\pm$ SD, Range) & ${fmt_int(p_th)}$ (${ptm:.1f} \pm {pts:.1f}$, Range: ${min(p_think)}$--${max(p_think)}$) & ${fmt_int(c_th)}$ (${ctm:.2f} \pm {cts:.2f}$, Median: ${ct_med:.1f}$, Range: ${min(c_think)}$--${max(c_think)}$) \\
Total Tokens: Total (Exact Sum Identity) & ${fmt_int(p_tt)}$ (${fmt_int(p_pt)} + {fmt_int(p_ct)} + {fmt_int(p_th)}$) & ${fmt_int(c_tt)}$ (${fmt_int(c_pt)} + {fmt_int(c_ct)} + {fmt_int(c_th)}$) \\
\midrule
\multicolumn{{3}}{{l}}{{\textit{{\textbf{{Panel C: Termination Status \& Truncation Forensics}}}}}} \\
Clean Termination (\textsc{{Stop}}) Count (\%) & Not recorded by the legacy API schema & ${fmt_int(c_stop)}$ / ${fmt_int(n_branches)}$ (${100 * c_stop / n_branches:.2f}\%$) \\
Output Ceiling Collisions & ${len(p_ceiling)}$ / ${len(pb)}$ branches (${pilot_ceiling_pct:.1f}\%$, at $124$ tokens; {p_ceiling_no} No-CE, {p_ceiling_ce} CE) & ${c_max}$ / ${fmt_int(n_branches)}$ branches (\textsc{{Max\_Tokens}}, ${100 * c_max / n_branches:.2f}\%$, ${max_think_str}$ thinking tokens) \\
Verified Truncated Queries & Identified by token ceiling only (no finish reason) & {ids} \\
\midrule
\multicolumn{{3}}{{l}}{{\textit{{\textbf{{Panel D: Cost Accounting \& Financial Transparency (three-way disclosure)}}}}}} \\
(i) Local Script Estimate (USD / INR) & \${p_usd:.4f} USD / \rupee{p_inr:.2f} INR & \${c_usd:.4f} USD / \rupee{c_inr:.2f} INR \\
(ii) Spending-Cap Observation & Not recorded & Monthly cap \rupee{cap_obs['initial_configured_project_spend_cap_inr']:.0f} reached after ${cap_obs['checkpoint_completed_valid_pairs']}$ pairs (HTTP 429); cap raised to \rupee{cap_obs['post_checkpoint_updated_spend_cap_inr']:.0f} \\
(iii) Provider-Billed Cost & Unverified locally & Unverified locally (no billing export stored) \\
\bottomrule
\end{{tabular}}%
}}
\vspace{{1ex}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
\textit{{Notes:}} In Panel A, generation uses the Google Gemini Flash thinking model (\texttt{{gemini-2.5-flash}} API tier), recorded under the harness configuration identifier \texttt{{{prov['generation_model']}}} in \texttt{{run\_config.json}}, \texttt{{evaluation\_records.jsonl}}, and the frozen configuration fingerprints (\texttt{{{prov['pilot_configuration_fingerprint'][:8]}...}} and \texttt{{{prov['configuration_fingerprint'][:8]}...}}). In Panel B, pilot thinking tokens were not stored by the legacy API response schema and are inferred as $\text{{total\_tokens}} - (\text{{prompt\_tokens}} + \text{{completion\_tokens}})$, whereas confirmatory thinking tokens and finish reasons were recorded directly from API usage metadata. Standard deviations are sample standard deviations. In Panel C, the pilot ceiling of $124$ tokens is the maximum total output observed under $\text{{max\_tokens}} = 128$. In the Confirmatory Evaluation, {c_max} branches terminated with \textsc{{Max\_Tokens}} after internal reasoning of ${max_think_str}$ thinking tokens, while ${fmt_int(c_stop)}$ branches terminated cleanly. The run counter logged ${fmt_int(recon['resumption_baseline_total_counted_by_runner'])} + {recon['resumed_q381_ce_only_replacement_calls']} + {fmt_int(recon['resumed_q382_q1700_paired_calls'])} = {fmt_int(recon['run_manifest_dispatched_calls'])}$ dispatched calls against ${fmt_int(n_branches)}$ reconciled branches; the difference of ${fmt_int(recon['run_manifest_dispatched_calls'] - n_branches)}$ consists of superseded failed or skipped branch records from the interrupted checkpoint, which are excluded from all analyses. In Panel D, (i) applies the published rates \${USD_PER_M_PROMPT} / 1M prompt tokens and \${USD_PER_M_OUTPUT:.2f} / 1M output (completion $+$ thinking) tokens at \rupee{INR_PER_USD:.2f} INR/USD to locally recorded token counts; (ii) is a historical run observation; (iii) cannot be verified because no provider invoice is stored in the repository, although total spend remained below the authorized \rupee{cap_obs['post_checkpoint_updated_spend_cap_inr']:.0f} cap.
\end{{minipage}}
\end{{table*}}
"""


def generate_all_tables() -> List[Tuple[str, Path]]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading authoritative experimental data...")
    data = load_authoritative_data()
    print("Data loaded successfully.")

    generators = [
        ("Table 1", "table1_overall_benchmark.tex", generate_table1),
        ("Table 2", "table2_evidence_coverage.tex", generate_table2),
        ("Table 3", "table3_transition_categories.tex", generate_table3),
        ("Table 4", "table4_question_topology.tex", generate_table4),
        ("Table 5", "table5_context_change.tex", generate_table5),
        ("Table 6", "table6_telemetry_and_truncation.tex", generate_table6),
    ]

    results = []
    for name, filename, fn in generators:
        out_path = TABLES_DIR / filename
        content = fn(data)
        out_path.write_text(content, encoding="utf-8")
        results.append((name, out_path))
        print(f"Generated {name}: {out_path} ({len(content)} chars)")

    return results


if __name__ == "__main__":
    generate_all_tables()
