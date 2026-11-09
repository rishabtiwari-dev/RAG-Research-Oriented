"""Verification suite for manuscript Sections 05-07 (results, mechanistic discussion, limitations)."""

import hashlib
import json
import re
import statistics
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SECTIONS_DIR = REPO_ROOT / "paper" / "sections"
TABLES_DIR = REPO_ROOT / "paper" / "tables"
CONF_DIR = REPO_ROOT / "data" / "experiments" / "confirmatory_1700"
STATS_PATH = CONF_DIR / "final_manuscript_stats_v1.json"
INVENTORY_PATH = CONF_DIR / "frozen_artifact_inventory.json"
CONF_EVAL_PATH = CONF_DIR / "runs" / "confirmatory_20k_5n_20261029_095900" / "evaluation_records.jsonl"
PILOT_EVAL_PATH = REPO_ROOT / "data" / "pilot" / "runs" / "pilot_20k_5n_20261027_183528" / "evaluation_records.jsonl"
TRANSITIONS_PATH = CONF_DIR / "transition_records_1700.jsonl"

NEW_SECTIONS = [
    "05_empirical_results.tex",
    "06_mechanistic_and_truncation_analysis.tex",
    "07_limitations_and_validity.tex",
]
ALL_SECTIONS = [
    "03_problem_formulation.tex",
    "04_experimental_setup.tex",
    "05_empirical_results.tex",
    "06_mechanistic_and_truncation_analysis.tex",
    "07_limitations_and_validity.tex",
]
TABLE_STEMS = [
    "table1_overall_benchmark",
    "table2_evidence_coverage",
    "table3_transition_categories",
    "table4_question_topology",
    "table5_context_change",
    "table6_telemetry_and_truncation",
]
FORBIDDEN = ["Sprint 5", "Sprint 6", "Sprint 7", "Sprint 8", "Sprint 9", "Sprint 10", "Sprint 11", "C:\\Users", "C:/Users"]
BAD_QUERY_IDS = [
    "5a8286a15542994ebcfad595",
    "5abbc9385542992f0dc3eb5b",
    "5a7736bc554299373536021a",
    "5a84b2995542994c784dda10",
]


def read(name):
    return (SECTIONS_DIR / name).read_text(encoding="utf-8")


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


@pytest.fixture(scope="module")
def stats():
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", NEW_SECTIONS)
def test_section_exists_and_nonempty(name):
    p = SECTIONS_DIR / name
    assert p.exists()
    assert len(p.read_text(encoding="utf-8").strip()) > 1000


@pytest.mark.parametrize("name", ALL_SECTIONS)
def test_balanced_environments_and_math(name):
    text = strip_comments(read(name))
    begins = re.findall(r"\\begin\{([^}]+)\}", text)
    ends = re.findall(r"\\end\{([^}]+)\}", text)
    assert sorted(begins) == sorted(ends)
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        else:
            assert stack and stack.pop() == m.group(2)
    assert not stack
    no_escaped = text.replace("\\$", "")
    assert no_escaped.count("$") % 2 == 0
    assert text.count("{") - text.count("\\{") == text.count("}") - text.count("\\}")


def test_all_six_tables_input_exactly_once():
    combined = "".join(strip_comments(read(n)) for n in NEW_SECTIONS)
    for stem in TABLE_STEMS:
        assert len(re.findall(r"\\input\{tables/" + stem + r"\}", combined)) == 1, stem
    s5 = strip_comments(read(NEW_SECTIONS[0]))
    for stem in TABLE_STEMS[:5]:
        assert f"\\input{{tables/{stem}}}" in s5
    assert "\\input{tables/table6_telemetry_and_truncation}" in read(NEW_SECTIONS[1])


def test_figures_referenced_exist():
    s1 = read("01_introduction.tex")
    figs_s1 = re.findall(r"\\includegraphics\[[^\]]*\]\{(figures/[^}]+)\}", s1)
    assert figs_s1 == ["figures/fig1_experimental_pipeline_and_taxonomy.pdf"]
    combined_new = "".join(read(n) for n in NEW_SECTIONS)
    figs_new = re.findall(r"\\includegraphics\[[^\]]*\]\{(figures/[^}]+)\}", combined_new)
    assert len(figs_new) == 5  # Figures 2-6 in Sections 05-06
    figs_all = figs_s1 + figs_new
    assert len(figs_all) == 6  # Figures 1-6 across Sections 01, 05, 06
    for f in figs_all:
        assert (REPO_ROOT / "paper" / f).exists(), f


def test_all_table_and_figure_refs_resolve():
    labels = set()
    refs = set()
    for p in sorted(TABLES_DIR.glob("*.tex")) + sorted(SECTIONS_DIR.glob("*.tex")):
        text = strip_comments(p.read_text(encoding="utf-8"))
        labels.update(re.findall(r"\\label\{([^}]+)\}", text))
        refs.update(re.findall(r"\\ref\{([^}]+)\}", text))
    expected_tab_labels = {
        "tab:overall_benchmark",
        "tab:evidence_coverage",
        "tab:transition_categories",
        "tab:question_topology",
        "tab:context_change",
        "tab:telemetry_and_truncation",
    }
    expected_fig_labels = {
        "fig:pipeline",
        "fig:overall_paired",
        "fig:coverage",
        "fig:forest",
        "fig:topology",
        "fig:thinking_tokens",
    }
    assert expected_tab_labels.issubset(labels)
    assert expected_fig_labels.issubset(labels)
    assert expected_tab_labels.issubset(refs)
    assert expected_fig_labels.issubset(refs)
    for r in refs:
        assert r in labels, f"Unresolved \\ref{{{r}}}"


def test_telemetry_values_recomputed_from_raw_ledgers():
    conf_pairs = [
        json.loads(ln)
        for ln in CONF_EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("is_valid_pair")
    ]
    assert len(conf_pairs) == 1700
    cb = []
    for p in conf_pairs:
        cb.append(p["no_ce_generation"])
        cb.append(p["ce_generation"])
    assert len(cb) == 3400

    c_prompt = [b["prompt_tokens"] for b in cb]
    c_comp = [b["completion_tokens"] or 0 for b in cb]
    c_think = [b["thinking_tokens"] for b in cb]
    c_total = [b["total_tokens"] for b in cb]

    assert sum(c_prompt) == 2455785
    assert sum(c_comp) == 12411
    assert sum(c_think) == 782227
    assert sum(c_total) == 3250423
    assert sum(c_prompt) + sum(c_comp) + sum(c_think) == sum(c_total)

    assert round(statistics.mean(c_prompt), 2) == 722.29
    assert round(statistics.stdev(c_prompt), 1) == 162.2
    assert round(statistics.mean(c_comp), 2) == 3.65
    assert round(statistics.stdev(c_comp), 2) == 3.11
    assert statistics.median(c_comp) == 3.0
    assert list(np.percentile(c_comp, [25, 75])) == [3.0, 3.0]
    assert int(np.percentile(c_comp, 99)) == 15

    assert round(statistics.mean(c_think), 2) == 230.07
    assert round(statistics.stdev(c_think), 2) == 204.86
    assert statistics.median(c_think) == 162.0
    assert list(np.percentile(c_think, [25, 75])) == [109.0, 248.0]
    assert (min(c_think), max(c_think)) == (45, 984)

    pilot_pairs = [
        json.loads(ln)
        for ln in PILOT_EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("is_valid_pair")
    ]
    assert len(pilot_pairs) == 50
    pb = []
    for p in pilot_pairs:
        pb.append(p["no_ce_generation"])
        pb.append(p["ce_generation"])
    assert len(pb) == 100

    p_prompt = [b["prompt_tokens"] for b in pb]
    p_comp = [b["completion_tokens"] for b in pb]
    p_think = [b["total_tokens"] - b["prompt_tokens"] - b["completion_tokens"] for b in pb]
    p_total = [b["total_tokens"] for b in pb]
    p_ceiling = sum(1 for b in pb if b["total_tokens"] - b["prompt_tokens"] == 124)

    assert (sum(p_prompt), sum(p_comp), sum(p_think), sum(p_total)) == (72729, 294, 11545, 84568)
    assert p_ceiling == 36
    assert round(statistics.mean(p_think), 2) == 115.45
    assert round(statistics.mean(p_comp), 2) == 2.94
    assert (min(p_think), max(p_think)) == (75, 123)

    # Verify pilot ALREADY_SATURATED delta_em = -16.67 pp from frozen transition records
    transitions = {
        json.loads(ln)["query_id"]: json.loads(ln)
        for ln in TRANSITIONS_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    pilot_sat = [p for p in pilot_pairs if transitions[p["query_id"]]["transition_category"] == "ALREADY_SATURATED"]
    assert len(pilot_sat) == 18
    assert round(statistics.mean(p["delta_em"] for p in pilot_sat) * 100, 2) == -16.67

    s4 = read("04_experimental_setup.tex")
    s6 = read("06_mechanistic_and_truncation_analysis.tex")
    t6 = (TABLES_DIR / "table6_telemetry_and_truncation.tex").read_text(encoding="utf-8")

    for doc in (s4, s6, t6):
        assert "162.2" in doc
        assert "3.11" in doc
        assert "204.86" in doc
        assert "162.0" in doc
        assert "2{,}455{,}785" in doc
        assert "12{,}411" in doc
        assert "782{,}227" in doc
        assert "3{,}250{,}423" in doc
        assert "36.0\\%" in doc
    for doc in (s4, s6):
        assert "722.29 \\pm 162.22" in doc
        assert "3.0" in doc
        assert "15" in doc
    assert "-16.67" in s6
    assert "exploratory diagnostic observation" in s6


def test_key_claims_in_text():
    combined = "".join(read(n) for n in NEW_SECTIONS)
    for token in [
        "+8.12", "+10.52", "+12.06", "+15.45", "+0.68", "+1.23", "+41.58", "-41.18", "-55.13",
        "-2.65", "-4.30", "+4.30", "-0.0301", "162.2", "3.11", "204.86",
    ]:
        assert token in combined, token
    assert "5a7736bc554299373536021b" not in combined and "5a84b2995542994c784dda11" not in combined


def test_numbers_match_stats_json(stats):
    p = stats["primary_paired_comparison"]
    assert round(p["delta_em_pp"], 2) == 8.12 and round(p["delta_f1_pp"], 2) == 10.52
    assert (p["b_ce_em_wins"], p["c_no_ce_em_wins"], p["em_ties"]) == (187, 49, 1464)
    assert (p["f1_ce_wins"], p["f1_ce_losses"], p["f1_ties"]) == (283, 75, 1342)
    assert round(p["mcnemar_edwards_chi2"], 2) == 79.53
    assert p["wilcoxon_statistic"] == 110882.0
    sec = stats["secondary_analyses"]
    cov = sec["table2_evidence_coverage"]
    assert round(cov["Complete Evidence Pool"]["delta_em_pp"], 2) == 12.06
    assert round(cov["Complete Evidence Pool"]["delta_f1_pp"], 2) == 15.45
    assert round(cov["Incomplete Evidence Pool"]["delta_em_pp"], 2) == 0.68
    assert round(cov["Incomplete Evidence Pool"]["delta_f1_pp"], 2) == 1.23
    assert (cov["Incomplete Evidence Pool"]["b_ce_em_wins"], cov["Incomplete Evidence Pool"]["c_no_ce_em_wins"]) == (9, 5)
    assert (cov["Complete Evidence Pool"]["b_ce_em_wins"] - cov["Complete Evidence Pool"]["c_no_ce_em_wins"]) == 134
    assert p["b_ce_em_wins"] - p["c_no_ce_em_wins"] == 138
    tr = sec["table3_transition_categories"]
    assert round(tr["PROMOTED"]["delta_em_pp"], 2) == 41.58
    assert round(tr["DEMOTED"]["delta_em_pp"], 2) == -41.18
    assert round(tr["DEMOTED"]["delta_f1_pp"], 2) == -55.13
    assert round(tr["ALREADY_SATURATED"]["delta_em_pp"], 2) == -2.65
    cc = sec["table5_context_change"]
    ro = cc["REORDERED_ONLY"]
    assert ro["ci_delta_em_95_pp"] == [-4.3, 4.3] or [round(x, 2) for x in ro["ci_delta_em_95_pp"]] == [-4.3, 4.3]
    assert round(ro["cohens_dz_f1"], 4) == -0.0301
    t = stats["telemetry_and_accounting"]
    assert t["token_totals"] == {
        "prompt_tokens": 2455785, "completion_tokens": 12411, "thinking_tokens": 782227, "total_tokens": 3250423,
    }
    assert t["finish_reasons"] == {"STOP": 3398, "MAX_TOKENS": 2}
    ids = {q["query_id"] for q in t["verified_max_tokens_queries"]}
    assert ids == {"5a7736bc554299373536021b", "5a84b2995542994c784dda11"}


def test_telemetry_dispersion_values_in_table6():
    t6 = (TABLES_DIR / "table6_telemetry_and_truncation.tex").read_text(encoding="utf-8")
    assert "162.2" in t6 and "3.11" in t6 and "204.86" in t6 and "162.0" in t6


def test_no_forbidden_terms_in_any_section():
    files = sorted(SECTIONS_DIR.glob("*.tex"))
    assert len(files) >= 5
    for f in files:
        text = f.read_text(encoding="utf-8")
        for term in FORBIDDEN:
            assert term not in text, f"{term!r} in {f.name}"
        assert not re.search(r"\bPhase\b", text), f.name
        for bad in BAD_QUERY_IDS:
            assert bad not in text


def test_frozen_inventory_and_stats_immutable():
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    assert len(inv["artifacts"]) == 11
    for art in inv["artifacts"]:
        digest = hashlib.sha256((REPO_ROOT / art["relative_path"]).read_bytes()).hexdigest()
        assert digest == art["sha256"], f"{art['relative_path']} modified!"
    stats_sha = hashlib.sha256(STATS_PATH.read_bytes()).hexdigest()
    assert stats_sha == "1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68"
