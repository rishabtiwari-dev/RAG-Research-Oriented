"""Publication tables / methods sections verification suite.

Verifies:
1. All 6 LaTeX tables and 2 manuscript sections exist, are syntactically balanced, use booktabs, and contain
   no internal sprint/phase labels or absolute Windows paths.
2. Every one of the 27 strata in final_manuscript_stats_v1.json (1 primary + 26 secondary) appears in the
   corresponding table with exact n, No-CE/CE means, deltas, 95% bootstrap CIs, raw p, partition-aligned
   Holm-adjusted p, win/loss/tie counts and paired Cohen's d_z. Formatting here is implemented independently
   of the generator script.
3. Canonical category names are used consistently (no invented aliases).
4. The generator script contains no hard-coded statistical literals.
5. All 11 SHA-256 checksums in frozen_artifact_inventory.json match the files on disk AND the checksums printed
   in docs/manuscript_prep/sprint10_tables_and_methods_report.md.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = REPO_ROOT / "paper" / "tables"
SECTIONS_DIR = REPO_ROOT / "paper" / "sections"
CONF_DIR = REPO_ROOT / "data" / "experiments" / "confirmatory_1700"
STATS_PATH = CONF_DIR / "final_manuscript_stats_v1.json"
INVENTORY_PATH = CONF_DIR / "frozen_artifact_inventory.json"
REPORT_PATH = REPO_ROOT / "docs" / "manuscript_prep" / "sprint10_tables_and_methods_report.md"
SCRIPT_PATH = REPO_ROOT / "scripts" / "generate_sprint10_tables.py"

TABLE_FILES = [
    "table1_overall_benchmark.tex",
    "table2_evidence_coverage.tex",
    "table3_transition_categories.tex",
    "table4_question_topology.tex",
    "table5_context_change.tex",
    "table6_telemetry_and_truncation.tex",
]
SECTION_FILES = ["03_problem_formulation.tex", "04_experimental_setup.tex"]

# partition key in secondary_analyses -> (table file, partition-aligned family key)
PARTITIONS = {
    "table2_pool_completeness_binary": ("table2_evidence_coverage.tex", "family_2a_pre_reranking_parent_pool_partition"),
    "table2_granular_coverage_fractions_5": ("table2_evidence_coverage.tex", "family_2b_pre_reranking_granular_coverage_fractions_5"),
    "table3_transition_categories": ("table3_transition_categories.tex", "family_3_post_reranking_transition_categories_5"),
    "table4_question_type_partition_2": ("table4_question_topology.tex", "family_4a_pre_reranking_question_type_partition_2"),
    "table4_hop_count_partition_3": ("table4_question_topology.tex", "family_4b_pre_reranking_hop_count_partition_3"),
    "table4_question_x_hop_6_cells": ("table4_question_topology.tex", "family_4c_pre_reranking_question_x_hop_6_cells"),
    "table5_context_change": ("table5_context_change.tex", "family_5_post_reranking_context_change_partition_3"),
}


# ---------------------------------------------------------------------------
# Independent expected-string formatters (deliberately not imported from the script)
# ---------------------------------------------------------------------------
def e_int(n):
    return format(int(n), ",").replace(",", "{,}")


def e_signed(v, d=2):
    r = round(v, d)
    return ("$-$" + format(abs(r), f".{d}f")) if r < 0 else ("+" + format(abs(r), f".{d}f"))


def e_pct(v):
    return format(v, ".2f") + "\\%"


def e_ci(ci):
    return "[" + e_signed(ci[0]) + ", " + e_signed(ci[1]) + "]"


def e_p(v):
    if v >= 1e-3:
        return format(v, ".4f")
    m, ex = format(v, ".2e").split("e")
    return "$" + m + " \\times 10^{" + str(int(ex)) + "}$"


def e_dz(v, status):
    if v is None or status == "undefined_zero_variance":
        return "undefined"
    if v == 0:
        return "0.0000"
    return e_signed(v, 4)


CLEAN_NAMES = {
    "PROMOTED": "Promoted",
    "ALREADY_SATURATED": "Already Saturated",
    "UNRECOVERED": "Unrecovered",
    "DEMOTED": "Demoted",
    "INCOMPLETE_POOL": "Incomplete Pool",
    "DIFFERENT_TOP_N_SET": "Different Top-N Set",
    "REORDERED_ONLY": "Reordered Only",
    "EXACT_ORDER_TIE": "Exact Order Tie",
}


def e_name(name):
    return f"\\textsc{{{CLEAN_NAMES[name]}}}"


# ---------------------------------------------------------------------------
# Fixtures / strata enumeration
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def stats_data():
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_stats():
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _secondary_cases():
    s = _load_stats()
    cases = []
    for pkey, (tfile, fkey) in PARTITIONS.items():
        for stratum in s["secondary_analyses"][pkey]:
            cases.append((pkey, tfile, fkey, stratum))
    return cases


SECONDARY_CASES = _secondary_cases()


def _read(path):
    return path.read_text(encoding="utf-8")


def _adjusted(stats, fkey, metric_family, stratum):
    members = stats["partition_aligned_holm_bonferroni_families"][fkey][metric_family]["members_in_table_order"]
    return next(m["holm_adjusted_p"] for m in members if m["stratum"] == stratum)


# ---------------------------------------------------------------------------
# 1. Structure / hygiene
# ---------------------------------------------------------------------------
def test_files_exist():
    for fname in TABLE_FILES:
        assert (TABLES_DIR / fname).stat().st_size > 0, fname
    for fname in SECTION_FILES:
        assert (SECTIONS_DIR / fname).stat().st_size > 0, fname


def test_no_prohibited_terms_in_tables_and_sections():
    sprint = re.compile(r"\b(sprint|phase)\s*\d+\b", re.IGNORECASE)
    winpath = re.compile(r"[A-Za-z]:\\[A-Za-z0-9_.\\]+")
    for fpath in [TABLES_DIR / f for f in TABLE_FILES] + [SECTIONS_DIR / f for f in SECTION_FILES]:
        content = _read(fpath)
        assert not sprint.findall(content), fpath.name
        assert not winpath.findall(content), fpath.name


def test_latex_environments_balanced():
    token = re.compile(r"\\(begin|end)\{([a-zA-Z*0-9]+)\}")
    for fpath in [TABLES_DIR / f for f in TABLE_FILES] + [SECTIONS_DIR / f for f in SECTION_FILES]:
        stack = []
        for m in token.finditer(_read(fpath)):
            if m.group(1) == "begin":
                stack.append(m.group(2))
            else:
                assert stack and stack.pop() == m.group(2), f"{fpath.name}: mismatched \\end{{{m.group(2)}}}"
        assert not stack, f"{fpath.name}: unclosed {stack}"


def test_no_nested_math_minus():
    """`$-$` must never appear inside another $...$ span (renders incorrectly)."""
    for fname in TABLE_FILES:
        for line in _read(TABLES_DIR / fname).splitlines():
            stripped = line.replace("$-$", "")
            assert stripped.count("$") % 2 == 0, f"{fname}: odd math delimiters in line: {line[:120]}"


def test_booktabs_conventions():
    for fname in TABLE_FILES:
        content = _read(TABLES_DIR / fname)
        for rule in ("\\toprule", "\\midrule", "\\bottomrule"):
            assert rule in content, f"{fname}: missing {rule}"
        assert len(re.findall(r"\\begin\{tabular\*?\}", content)) == 1, f"{fname}: must have exactly 1 tabular block per float"
        assert len(re.findall(r"\\end\{tabular\*?\}", content)) == 1, f"{fname}: must have exactly 1 \\end{{tabular}} per float"
        for spec in re.findall(r"\\begin\{tabular\*?\}(?:\{[^}]*\})?\{([^}]*(?:\{[^}]*\}[^}]*)*)\}", content):
            assert "|" not in spec, fname


# ---------------------------------------------------------------------------
# 2. Strata-level numerical verification
# ---------------------------------------------------------------------------
def test_27_strata_enumerated(stats_data):
    assert len(SECONDARY_CASES) == 26
    assert 1 + len(SECONDARY_CASES) == 27


def test_table1_primary_stratum(stats_data):
    t = _read(TABLES_DIR / "table1_overall_benchmark.tex")
    p = stats_data["primary_paired_comparison"]
    assert e_int(p["n"]) in t
    for expected in [
        e_pct(p["no_ce_em_pct"]), e_pct(p["ce_em_pct"]), e_signed(p["delta_em_pp"]) + "~pp", e_ci(p["ci_delta_em_95_pp"]),
        e_dz(p["cohens_dz_em"], p["cohens_dz_em_status"]), f"{p['b_ce_em_wins']} / {p['c_no_ce_em_wins']}",
        e_p(p["mcnemar_p"]), e_p(p["mcnemar_p_holm_primary"]),
        e_pct(p["no_ce_f1_pct"]), e_pct(p["ce_f1_pct"]), e_signed(p["delta_f1_pp"]) + "~pp", e_ci(p["ci_delta_f1_95_pp"]),
        e_dz(p["cohens_dz_f1"], p["cohens_dz_f1_status"]), f"{p['f1_ce_wins']} / {p['f1_ce_losses']}",
        e_p(p["wilcoxon_p"]), e_p(p["wilcoxon_p_holm_primary"]),
    ]:
        assert expected in t, f"Table 1 missing {expected!r}"


@pytest.mark.parametrize("pkey,tfile,fkey,stratum", SECONDARY_CASES, ids=[f"{c[0]}::{c[3]}" for c in SECONDARY_CASES])
def test_stratum_values_in_table(stats_data, pkey, tfile, fkey, stratum):
    s = stats_data["secondary_analyses"][pkey][stratum]
    t = _read(TABLES_DIR / tfile)
    adj_em = _adjusted(stats_data, fkey, "em_family", stratum)
    adj_f1 = _adjusted(stats_data, fkey, "f1_family", stratum)

    # compact two-line single-tabular row: n, EM (No-CE, CE, \twoline{Delta}{[CI]}, W/L/T, \twoline{p_raw}{(p_HB)}, d_z), F1 (...)
    unified_signature = " & ".join([
        e_int(s["n"]),
        f"{s['no_ce_em_pct']:.2f}", f"{s['ce_em_pct']:.2f}",
        f"\\twoline{{{e_signed(s['delta_em_pp'])}}}{{{e_ci(s['ci_delta_em_95_pp'])}}}",
        f"{s['em_ce_wins']}/{s['em_ce_losses']}/{s['em_ties']}",
        f"\\twoline{{{e_p(s['mcnemar_p'])}}}{{({e_p(adj_em)})}}",
        e_dz(s["cohens_dz_em"], s["cohens_dz_em_status"]),
        f"{s['no_ce_f1_pct']:.2f}", f"{s['ce_f1_pct']:.2f}",
        f"\\twoline{{{e_signed(s['delta_f1_pp'])}}}{{{e_ci(s['ci_delta_f1_95_pp'])}}}",
        f"{s['f1_ce_wins']}/{s['f1_ce_losses']}/{s['f1_ties']}",
        f"\\twoline{{{e_p(s['wilcoxon_p'])}}}{{({e_p(adj_f1)})}}",
        e_dz(s["cohens_dz_f1"], s["cohens_dz_f1_status"]),
    ])
    assert unified_signature in t, f"{pkey}::{stratum}: unified row not found:\n{unified_signature}"


def test_stratum_sample_sizes_reconcile(stats_data):
    sa = stats_data["secondary_analyses"]
    n_total = stats_data["primary_paired_comparison"]["n"]
    assert n_total == 1700
    for pkey in ["table2_pool_completeness_binary", "table3_transition_categories", "table4_question_type_partition_2",
                 "table4_hop_count_partition_3", "table4_question_x_hop_6_cells", "table5_context_change"]:
        assert sum(v["n"] for v in sa[pkey].values()) == n_total, pkey
    # the five granular strata intentionally cover only a subset
    assert sum(v["n"] for v in sa["table2_granular_coverage_fractions_5"].values()) == 1573


def test_table5_reordered_only_and_exact_tie_spot_checks(stats_data):
    t = _read(TABLES_DIR / "table5_context_change.tex")
    r = stats_data["secondary_analyses"]["table5_context_change"]["REORDERED_ONLY"]
    e = stats_data["secondary_analyses"]["table5_context_change"]["EXACT_ORDER_TIE"]
    # REORDERED_ONLY has non-degenerate evidence (NOT zero wins/losses)
    assert (r["em_ce_wins"], r["em_ce_losses"], r["em_ties"]) == (2, 2, 89)
    assert r["cohens_dz_em"] == 0.0 and r["cohens_dz_em_status"] == "defined"
    assert "[$-$4.30, +4.30]" in t
    assert "[$-$2.57, +1.59]" in t
    assert "2/2/89" in t and "6/4/83" in t
    assert "0.5629" in t
    assert round(r["cohens_dz_f1"], 4) == -0.0301 and "$-$0.0301" in t
    # only EXACT_ORDER_TIE is degenerate
    assert (e["em_ce_wins"], e["em_ce_losses"], e["em_ties"]) == (0, 0, 4)
    assert e["cohens_dz_em"] is None and e["bootstrap_degenerate_em"] is True
    assert r["bootstrap_degenerate_em"] is False and r["bootstrap_degenerate_f1"] is False
    assert "0/0/4" in t and "undefined" in t
    assert "& 25.00 & 25.00 &" in t and "& 63.09 & 63.09 &" in t  # EXACT_ORDER_TIE true means (not hard-coded 50%)


def test_canonical_category_names_only():
    t5 = _read(TABLES_DIR / "table5_context_change.tex")
    sec3 = _read(SECTIONS_DIR / "03_problem_formulation.tex")
    for name in ("DIFFERENT_TOP_N_SET", "REORDERED_ONLY", "EXACT_ORDER_TIE"):
        assert e_name(name) in t5, name
        assert e_name(name) in sec3, name
    for name in ("PROMOTED", "ALREADY_SATURATED", "UNRECOVERED", "DEMOTED", "INCOMPLETE_POOL"):
        assert e_name(name) in sec3, name
        assert e_name(name) in _read(TABLES_DIR / "table3_transition_categories.tex"), name
    all_text = "\n".join(_read(TABLES_DIR / f) for f in TABLE_FILES) + sec3
    for alias in ("\\textsc{Substituted}", "\\textsc{Identical}", "\\textsc{Reordered}"):
        assert alias not in all_text, alias


def test_no_overclaiming_language():
    for fname in TABLE_FILES:
        t = _read(TABLES_DIR / fname)
        assert "prove that" not in t and "completely eradicated" not in t and "exclusively from" not in t, fname


# ---------------------------------------------------------------------------
# 3. Generator script contains no hard-coded statistics
# ---------------------------------------------------------------------------
def test_generator_script_has_no_hardcoded_statistics():
    src = _read(SCRIPT_PATH)
    assert "final_manuscript_stats_v1.json" in src
    assert not re.search(r"\d\.\d+~pp", src), "hard-coded pp literal"
    assert not re.search(r"\d+\.\d{2}\\\\%", src), "hard-coded percentage literal"
    assert not re.search(r"\d\.\d+ \\\\times 10\^", src), "hard-coded p-value literal"
    for literal in ("+8.12", "+10.52", "41.58", "-2.65", "0.5629", "110{,}882", "79.53"):
        assert literal not in src, literal


# ---------------------------------------------------------------------------
# 4. Table 6 / Sections 03-04
# ---------------------------------------------------------------------------
def test_table6_telemetry_consistency(stats_data):
    t = _read(TABLES_DIR / "table6_telemetry_and_truncation.tex")
    tt = stats_data["telemetry_and_accounting"]["token_totals"]
    for key in ("prompt_tokens", "completion_tokens", "thinking_tokens", "total_tokens"):
        assert e_int(tt[key]) in t, key
    fr = stats_data["telemetry_and_accounting"]["finish_reasons"]
    assert e_int(fr["STOP"]) in t and str(fr["MAX_TOKENS"]) in t
    for tok in ("72{,}729", "294", "11{,}545", "84{,}568", "36"):
        assert tok in t
    for q in stats_data["telemetry_and_accounting"]["verified_max_tokens_queries"]:
        assert q["query_id"] not in t
    assert "(i) Local Script Estimate" not in t and "Spending-Cap" not in t and "Provider-Billed" not in t
    assert "3{,}409" not in t and "gemini-3.8-flash" not in t and "cdfed6b3" not in t
    assert "Estimated $64.0" not in t and "Free-tier development quota" not in t


def test_section03_formulation_rigor():
    s = _read(SECTIONS_DIR / "03_problem_formulation.tex")
    for needle in ("66{,}576", "K = 20", "N = 5", "\\mathcal{G}_{\\text{doc}}", "\\mathcal{G}_{\\text{sent}}",
                   "\\text{PoolComplete}(q)", "Tier 1", "Tier 2", "Tier 3", "Tier 4"):
        assert needle in s, needle
    assert "pre-treatment" in s and "observational" in s
    assert "Tiers 2 and 3" in s and "Tier 4" in s


def test_section04_setup_rigor(stats_data):
    s = _read(SECTIONS_DIR / "04_experimental_setup.tex")
    for needle in ("7{,}405", "7{,}404", "5ae61bfd5542992663a4f261",
                   "gemini-2.5-flash", "gemini-3.8-flash", "cross-encoder/ms-marco-MiniLM-L-6-v2", "BM25",
                   "Exploratory Pilot", "Confirmatory Evaluation"):
        assert needle in s, needle
    assert not re.findall(r"[0-9a-f]{64}", s), "Section 04 should not contain raw 64-char SHA-256 hex dumps"
    assert "5a7736bc554299373536021b" not in s and "5a84b2995542994c784dda11" not in s


def test_section04_complete_statistical_protocol():
    s = _read(SECTIONS_DIR / "04_experimental_setup.tex")
    for needle in ("McNemar", "Edwards", "Pratt", "PCG64", "B = 2{,}000", "0.05$ percentage points", "d_z", "Holm",
                   "3{,}400", "2{,}455{,}785", "12{,}411", "782{,}227", "3{,}250{,}423",
                   "\\text{total\\_tokens} - (\\text{prompt\\_tokens}"):
        assert needle in s, needle


def test_section04_token_dispersion_matches_ledger(stats_data):
    """SDs in Section 04 must match the recorded ledger (previous values were not reproducible)."""
    s = _read(SECTIONS_DIR / "04_experimental_setup.tex")
    for needle in ("722.29 \\pm 162.22", "3.65 \\pm 3.11", "230.07 \\pm 204.86"):
        assert needle in s, needle
    for stale in ("153.9", "2.45", "188.7"):
        assert stale not in s, stale


# ---------------------------------------------------------------------------
# 5. SHA-256 verification (disk vs inventory vs report)
# ---------------------------------------------------------------------------
def _inventory():
    with open(INVENTORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["artifacts"]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_inventory_has_11_artifacts():
    assert len(_inventory()) == 11


@pytest.mark.parametrize("art", _inventory(), ids=[a["artifact_role"] for a in _inventory()])
def test_inventory_checksum_matches_disk_and_report(art):
    disk = _sha(REPO_ROOT / art["relative_path"])
    assert disk == art["sha256"], f"{art['relative_path']} drifted from inventory"
    report = _read(REPORT_PATH)
    assert art["sha256"] in report, f"report is missing verified checksum for {art['relative_path']}"
    assert art["relative_path"] in report, f"report is missing path {art['relative_path']}"


def test_stats_checksum_in_report():
    h = _sha(STATS_PATH)
    assert h == "1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68"
    assert h in _read(REPORT_PATH)


def test_report_contains_no_fabricated_hashes_or_paths():
    report = _read(REPORT_PATH)
    for bad in ("f59239ba", "da448c51", "48cfd2a8", "5c898c0b", "b4ae9281", "a3c5d64f", "b18d227f", "3c344799", "f3150535",
                "data/experiments/pilot_50/"):
        assert bad not in report, bad
    valid = {a["sha256"] for a in _inventory()} | {_sha(STATS_PATH)}
    for h in set(re.findall(r"\b[0-9a-f]{64}\b", report)):
        assert h in valid or h in _known_fingerprints(), f"unverified 64-hex string in report: {h}"


def _known_fingerprints():
    prov = _load_stats()["experiment_provenance"]
    return {prov["manifest_fingerprint"], prov["configuration_fingerprint"], prov["pilot_configuration_fingerprint"],
            prov["pilot_manifest_fingerprint"]}


def test_report_table5_claims_are_correct():
    report = _read(REPORT_PATH)
    assert "[-4.30, +4.30]" in report and "[-2.57, +1.59]" in report
    assert "REORDERED_ONLY" in report and "EXACT_ORDER_TIE" in report
    assert "Substituted" not in report
