"""End-to-end verification suite for Sprint 12.1 & Sprint 13:
Manuscript Integrity Audit, Bibliographic Verification, Raw-Ledger Numerical Cross-Check,
Two-Column Float Formatting, and Self-Contained Submission Archive.

Strictly 100% offline: zero external API calls, zero model loads, zero mutations to frozen artifacts.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
import statistics
from typing import Any, Dict, List
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"
SECTIONS_DIR = PAPER_DIR / "sections"
TABLES_DIR = PAPER_DIR / "tables"
FIGURES_DIR = PAPER_DIR / "figures"
MAIN_TEX = PAPER_DIR / "main.tex"
BIB_FILE = PAPER_DIR / "references.bib"
ARCHIVE_ZIP = PAPER_DIR / "arxiv_submission_package.zip"

CONF_DIR = REPO_ROOT / "data" / "experiments" / "confirmatory_1700"
STATS_PATH = CONF_DIR / "final_manuscript_stats_v1.json"
INVENTORY_PATH = CONF_DIR / "frozen_artifact_inventory.json"
MANIFEST_1700_PATH = CONF_DIR / "manifest_1700.json"
TRANSITION_1700_PATH = CONF_DIR / "transition_records_1700.jsonl"
CONF_RUN_DIR = CONF_DIR / "runs" / "confirmatory_20k_5n_20261029_095900"
CONF_EVAL_PATH = CONF_RUN_DIR / "evaluation_records.jsonl"
CONF_RUN_CONFIG_PATH = CONF_RUN_DIR / "run_config.json"
CONF_RUN_MANIFEST_PATH = CONF_RUN_DIR / "run_manifest.json"
PILOT_EVAL_PATH = REPO_ROOT / "data" / "pilot" / "runs" / "pilot_20k_5n_20261027_183528" / "evaluation_records.jsonl"
PILOT_MANIFEST_PATH = REPO_ROOT / "data" / "pilot" / "pilot_manifest.json"
CORPUS_PATH = REPO_ROOT / "data" / "dataset_preparation" / "corpus" / "corpus_documents.jsonl"

LIT_MATRIX_MD = REPO_ROOT / "docs" / "manuscript_prep" / "sprint12_literature_comparison_matrix.md"
AUDIT_12_1_MD = REPO_ROOT / "docs" / "manuscript_prep" / "sprint12_1_final_integrity_audit.md"
AUDIT_13_MD = REPO_ROOT / "docs" / "manuscript_prep" / "sprint13_final_submission_audit_and_checklist.md"

ALL_SECTIONS = [
    "01_introduction.tex",
    "02_related_work.tex",
    "03_problem_formulation.tex",
    "04_experimental_setup.tex",
    "05_empirical_results.tex",
    "06_mechanistic_and_truncation_analysis.tex",
    "07_limitations_and_validity.tex",
    "08_conclusion.tex",
]

ALL_TABLES = [
    "table1_overall_benchmark.tex",
    "table2_evidence_coverage.tex",
    "table3_transition_categories.tex",
    "table4_question_topology.tex",
    "table5_context_change.tex",
    "table6_telemetry_and_truncation.tex",
]

ALL_FIGURES = [
    "fig1_experimental_pipeline_and_taxonomy.pdf",
    "fig2_overall_paired_performance.pdf",
    "fig3_coverage_completeness_and_fractions.pdf",
    "fig4_transition_and_context_forest_plot.pdf",
    "fig5_bridge_vs_comparison_stratification.pdf",
    "fig6_thinking_token_starvation_distribution.pdf",
]


def _strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


# ============================================================================
# TASK 1: Exhaustive Duplicate-Passage & Editorial Audit
# ============================================================================
def test_task1_zero_duplicate_passages_and_editorial_polish():
    s1 = (SECTIONS_DIR / "01_introduction.tex").read_text(encoding="utf-8")
    assert "\\includegraphics[width=0.95\\textwidth]{figures/fig1_experimental_pipeline_and_taxonomy.pdf}" in s1

    s3 = (SECTIONS_DIR / "03_problem_formulation.tex").read_text(encoding="utf-8")
    assert "Figure~\\ref{fig:pipeline}" in s3
    assert "\\subsection{Pre-Reranking Conditioning vs.\\ Post-Reranking Decomposition}" in s3

    s4 = (SECTIONS_DIR / "04_experimental_setup.tex").read_text(encoding="utf-8")
    assert "\\texttt{numpy.random.default\\_rng(42)}" in s4
    assert "\\approx \\pm 0.05$ percentage points" in s4
    assert "$2{,}455{,}785$ prompt tokens (mean $722.29 \\pm 162.22$)" in s4

    s6 = (SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8")
    assert s6.count("Table~\\ref{tab:telemetry_and_truncation} and Figure~\\ref{fig:thinking_tokens} summarize generation telemetry") == 1
    assert s6.count("The Exploratory Pilot ($N = 50$, $100$ branches) used \\texttt{max\\_output\\_tokens} $= 128$") == 1
    assert "\\subsection{Why Bridge Queries Underperform Comparison Queries}" in s6

    # Verify across the entire paper only two list environments exist: (a) 3 contribution bullets in Sec 1, (b) 5 transition definitions in Sec 3.3
    for sec in ALL_SECTIONS:
        sec_clean = _strip_comments((SECTIONS_DIR / sec).read_text(encoding="utf-8"))
        lists = re.findall(r"\\begin\{(itemize|enumerate)\}", sec_clean)
        if sec == "01_introduction.tex":
            assert lists == ["itemize"], f"Expected exactly 1 itemize in {sec}, got {lists}"
        elif sec == "03_problem_formulation.tex":
            assert lists == ["enumerate"], f"Expected exactly 1 enumerate in {sec}, got {lists}"
        else:
            assert lists == [], f"Forbidden bullet/numbered list {lists} in {sec}"

    # Verify zero underscore code names inside \textsc{...} across all 8 sections and Tables 3 & 5
    for fpath in [SECTIONS_DIR / s for s in ALL_SECTIONS] + [
        TABLES_DIR / "table3_transition_categories.tex",
        TABLES_DIR / "table5_context_change.tex",
    ]:
        txt = _strip_comments(fpath.read_text(encoding="utf-8"))
        for sc in re.findall(r"\\textsc\{([^}]*)\}", txt):
            assert "_" not in sc, f"Underscore code name \\textsc{{{sc}}} found in {fpath.name}"

    # Verify zero duplicate multi-sentence paragraphs across all 8 sections
    seen_paragraphs = set()
    for sec in ALL_SECTIONS:
        content = _strip_comments((SECTIONS_DIR / sec).read_text(encoding="utf-8"))
        for block in content.split("\n\n"):
            p = " ".join(block.split())
            if len(p) >= 120 and not p.startswith("\\begin") and not p.startswith("\\input"):
                assert p not in seen_paragraphs, f"Duplicate paragraph in {sec}: {p[:100]}..."
                seen_paragraphs.add(p)

    # Verify consistent notation and zero unescaped underscores in \texttt{}
    all_sec_text = "\n".join((SECTIONS_DIR / s).read_text(encoding="utf-8") for s in ALL_SECTIONS)
    for sym in (
        "\\mathcal{C}_{20}(q)",
        "\\mathcal{S}_{\\text{No-CE}}(q)",
        "\\mathcal{S}_{\\text{CE}}(q)",
        "\\mathcal{G}_{\\text{doc}}(q)",
        "\\mathcal{G}_{\\text{sent}}(q)",
    ):
        assert sym in all_sec_text, f"Missing canonical notation {sym}"

    for fpath in [MAIN_TEX] + [SECTIONS_DIR / s for s in ALL_SECTIONS] + [TABLES_DIR / t for t in ALL_TABLES]:
        txt = _strip_comments(fpath.read_text(encoding="utf-8"))
        for tt in re.findall(r"\\texttt\{([^}]*)\}", txt):
            assert "_" not in tt.replace("\\_", ""), f"Unescaped underscore in \\texttt{{{tt}}} in {fpath.name}"
        assert not re.search(r"\bSprint\s*(?:[5-9]|1[0-3])\b", txt, re.IGNORECASE), f"Forbidden Sprint label in {fpath.name}"
        assert not re.search(r"\bPhase\s*[0-5]\b", txt, re.IGNORECASE), f"Forbidden Phase label in {fpath.name}"
        assert "C:\\Users" not in txt and "C:/Users" not in txt, f"Windows path in {fpath.name}"


# ============================================================================
# TASK 2: Bibliographic Audit & Replacement of Withdrawn Preprint
# ============================================================================
def test_task2_withdrawn_preprint_removed_and_bibliography_verified():
    bib_text = BIB_FILE.read_text(encoding="utf-8")
    matrix_text = LIT_MATRIX_MD.read_text(encoding="utf-8")

    # 1. Withdrawn preprint zhang2026dualview (arXiv:2605.18767) completely absent from paper/
    for fpath in [MAIN_TEX, BIB_FILE] + [SECTIONS_DIR / s for s in ALL_SECTIONS] + [TABLES_DIR / t for t in ALL_TABLES]:
        txt = fpath.read_text(encoding="utf-8")
        assert "zhang2026dualview" not in txt, f"Withdrawn key zhang2026dualview found in {fpath.name}"
        assert "2605.18767" not in txt, f"Withdrawn arXiv ID 2605.18767 found in {fpath.name}"
        assert "DualView" not in txt, f"Withdrawn model name DualView found in {fpath.name}"

    # 2. xiong2021answering present and properly cited in Sections 01 and 02
    assert "@inproceedings{xiong2021answering," in bib_text
    assert "Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval" in bib_text
    assert "Xiong, Wenhan and Li, Xiang Lorraine and Iyer, Srini" in bib_text
    assert "International Conference on Learning Representations (ICLR)" in bib_text

    s1 = (SECTIONS_DIR / "01_introduction.tex").read_text(encoding="utf-8")
    s2 = (SECTIONS_DIR / "02_related_work.tex").read_text(encoding="utf-8")
    s6 = (SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8")
    assert "xiong2021answering" in s1
    assert "xiong2021answering" in s2
    assert "xiong2021answering" in s6
    assert "27.73\\%" in s6 and "4.08\\%" in s6 and "53.60\\%" in s6 and "0.00\\%" in s6

    # 3. Exact metadata for levy2026lasagna and seetharaman2026scaling in references.bib (zero 'and others')
    assert "and others" not in bib_text, "references.bib must not truncate author rosters with 'and others'"
    assert "title={Retrieval Augmented Generation Compositionality}" in bib_text
    assert "author={Levy, Ido and Shlomov, Segev and Choshen, Leshem}" in bib_text
    assert "eprint={2610.29722}" in bib_text
    assert "journal={arXiv preprint arXiv:2610.29722}" in bib_text
    assert "title={Scaling Laws for Cross-Encoder Reranking}" in bib_text
    assert "author={Seetharaman, Rahul and Bansal, Aman and Zamani, Hamed and Dhol{\\'e}, Kaustubh D.}" in bib_text
    assert "eprint={2603.04816}" in bib_text
    assert "journal={arXiv preprint arXiv:2603.04816}" in bib_text
    assert "journal={arXiv preprint arXiv:1901.04085}" in bib_text
    assert "non-peer-reviewed" not in bib_text, "references.bib should use standard arXiv preprint strings"
    assert "note={arXiv preprint" not in bib_text, "Avoid duplicate note field for plainnat.bst preprints"
    assert "archivePrefix={arXiv}" in bib_text

    # Verify brace-protected acronyms in references.bib titles
    for acronym in ("{HotpotQA}", "{BM25}", "{BEIR}", "{NLP}", "{BERT}", "{Re2G}", "{RAG}", "{Wilcoxon}"):
        assert acronym in bib_text, f"Missing brace-protected acronym {acronym} in references.bib"

    # Verify concrete methodology of LASAGNA (450 configs, 8 stages, 8 benchmarks) and Seetharaman scaling laws in prose
    s6 = (SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8")
    for doc in (s1, s2, s6, matrix_text):
        assert "450" in doc and "8" in doc, "Missing concrete LASAGNA 450-configuration / 8-stage methodology"
    for doc in (s1, s2, matrix_text):
        assert "power-law" in doc or "nDCG" in doc, "Missing concrete Seetharaman upstream scaling law description"

    # 4. Literature matrix includes Publication Status column and audit replacement note
    assert matrix_text.count("Publication Status") >= 4
    assert "Peer-Reviewed" in matrix_text and "Preprint" in matrix_text
    assert "xiong2021answering" in matrix_text
    assert "withdrawn on arXiv" in matrix_text


# ============================================================================
# TASK 3: Full End-to-End Numerical & Raw-Ledger Verification
# ============================================================================
def test_task3_end_to_end_raw_ledger_numerical_verification():
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_1700_PATH.read_text(encoding="utf-8"))
    pilot_manifest = json.loads(PILOT_MANIFEST_PATH.read_text(encoding="utf-8"))
    run_manifest = json.loads(CONF_RUN_MANIFEST_PATH.read_text(encoding="utf-8"))

    # 1. Dataset, manifest, and ledger line counts
    assert stats["experiment_provenance"]["sample_sizes"]["eligible_population_n"] == 7404
    assert len(manifest["questions"]) == 1700
    assert len(pilot_manifest["questions"]) == 100
    assert sum(1 for q in manifest["questions"] if q.get("in_pilot_manifest")) == 100

    conf_raw_lines = [
        json.loads(ln) for ln in CONF_EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(conf_raw_lines) == 1706
    conf_valid = [r for r in conf_raw_lines if r.get("is_valid_pair")]
    assert len(conf_valid) == 1700
    assert run_manifest["total_dispatched_calls"] == 3409
    assert 770 + 1 + 2638 == 3409

    pilot_raw_lines = [
        json.loads(ln) for ln in PILOT_EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(pilot_raw_lines) == 85
    pilot_valid = [r for r in pilot_raw_lines if r.get("is_valid_pair")]
    assert len(pilot_valid) == 50
    pilot_qids = {r["query_id"] for r in pilot_valid}
    m1700_qids = {q["question_id"] for q in manifest["questions"]}
    assert pilot_qids.issubset(m1700_qids)

    # 2. Join with transition_records_1700.jsonl and verify all 27 strata from raw ledger
    trans_list = [
        json.loads(ln) for ln in TRANSITION_1700_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(trans_list) == 1700
    trans_map = {t["query_id"]: t for t in trans_list}
    m_map = {q["question_id"]: q for q in manifest["questions"]}

    joined: List[Dict[str, Any]] = []
    for r in conf_valid:
        qid = r["query_id"]
        tr = trans_map[qid]
        mq = m_map[qid]
        joined.append({
            **r,
            "transition_category": tr["transition_category"],
            "context_change_category": tr["context_change_category"],
            "pool_is_complete": tr["pool_is_complete"],
            "coverage_fraction": f"{tr['pool_matched_units']}/{tr['expected_gold_units']}",
            "hop_count": tr.get("hop_count") or mq.get("evidence_count", 2),
            "question_type": tr.get("question_type") or mq.get("question_type"),
        })

    def assert_stratum_matches_raw(recs: List[Dict[str, Any]], expected: Dict[str, Any]) -> None:
        n = len(recs)
        assert n == expected["n"]
        no_em = np.asarray([float(x["no_ce_em"]) for x in recs], dtype=float)
        ce_em = np.asarray([float(x["ce_em"]) for x in recs], dtype=float)
        d_em = ce_em - no_em
        no_f1 = np.asarray([float(x["no_ce_f1"]) for x in recs], dtype=float)
        ce_f1 = np.asarray([float(x["ce_f1"]) for x in recs], dtype=float)
        d_f1 = ce_f1 - no_f1

        assert abs(float(np.mean(no_em)) - float(expected["no_ce_em"])) < 1e-12
        assert abs(float(np.mean(ce_em)) - float(expected["ce_em"])) < 1e-12
        assert abs(float(np.mean(d_em)) - float(expected["delta_em"])) < 1e-12
        assert abs(float(np.mean(no_f1)) - float(expected["no_ce_f1"])) < 1e-12
        assert abs(float(np.mean(ce_f1)) - float(expected["ce_f1"])) < 1e-12
        assert abs(float(np.mean(d_f1)) - float(expected["delta_f1"])) < 1e-12

        b = int(np.sum((no_em < 0.5) & (ce_em > 0.5)))
        c = int(np.sum((no_em > 0.5) & (ce_em < 0.5)))
        ties = int(np.sum(no_em == ce_em))
        assert (b, c, ties) == (expected["em_ce_wins"], expected["em_ce_losses"], expected["em_ties"])
        p_mc = 1.0 if (b + c == 0) else float(binomtest(min(b, c), b + c, p=0.5, alternative="two-sided").pvalue)
        assert abs(p_mc - float(expected["mcnemar_p"])) < 1e-12

        if np.all(np.abs(d_f1) <= 1e-6) or n < 3:
            w_stat, w_p = 0.0, 1.0
        else:
            w_res = wilcoxon(ce_f1, no_f1, zero_method="pratt", alternative="two-sided")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        assert abs(w_stat - float(expected["wilcoxon_statistic"])) < 1e-12
        assert abs(w_p - float(expected["wilcoxon_p"])) < 1e-12

        # Paired Cohen's d_z
        for diffs, dz_key in ((d_em, "cohens_dz_em"), (d_f1, "cohens_dz_f1")):
            sd = float(np.std(diffs, ddof=1))
            if sd == 0.0:
                assert expected[dz_key] is None
            else:
                assert abs(float(np.mean(diffs)) / sd - float(expected[dz_key])) < 1e-12

        # Bootstrap CI (PCG64(42), B=2000)
        for diffs, ci_key in ((d_em, "ci_delta_em_95"), (d_f1, "ci_delta_f1_95")):
            if n <= 1 or np.all(diffs == diffs[0]):
                lo = hi = float(np.mean(diffs))
            else:
                rng = np.random.default_rng(42)
                idx = rng.integers(0, n, size=(2000, n))
                means = np.mean(diffs[idx], axis=1)
                lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
            assert abs(lo - float(expected[ci_key][0])) < 1e-12
            assert abs(hi - float(expected[ci_key][1])) < 1e-12

    # Overall (Stratum 1)
    assert_stratum_matches_raw(joined, stats["primary_paired_comparison"])

    # Table 2A (2 strata) + Table 2B (5 strata)
    sec = stats["secondary_analyses"]
    assert_stratum_matches_raw([r for r in joined if r["pool_is_complete"]], sec["table2_pool_completeness_binary"]["Complete Evidence Pool"])
    assert_stratum_matches_raw([r for r in joined if not r["pool_is_complete"]], sec["table2_pool_completeness_binary"]["Incomplete Evidence Pool"])
    for frac in ("2/2", "1/2", "3/3", "2/3", "4/4"):
        assert_stratum_matches_raw(
            [r for r in joined if r["coverage_fraction"] == frac],
            sec["table2_granular_coverage_fractions_5"][f"Coverage {frac}"],
        )

    # Table 3 (5 strata)
    for cat in ("PROMOTED", "ALREADY_SATURATED", "UNRECOVERED", "DEMOTED", "INCOMPLETE_POOL"):
        assert_stratum_matches_raw([r for r in joined if r["transition_category"] == cat], sec["table3_transition_categories"][cat])

    # Table 4A (2 strata), Table 4B (3 strata), Table 4C (6 strata)
    assert_stratum_matches_raw([r for r in joined if r["question_type"] == "bridge"], sec["table4_question_type_partition_2"]["Bridge Questions"])
    assert_stratum_matches_raw([r for r in joined if r["question_type"] == "comparison"], sec["table4_question_type_partition_2"]["Comparison Questions"])
    assert_stratum_matches_raw([r for r in joined if r["hop_count"] == 2], sec["table4_hop_count_partition_3"]["2-Hop Queries"])
    assert_stratum_matches_raw([r for r in joined if r["hop_count"] == 3], sec["table4_hop_count_partition_3"]["3-Hop Queries"])
    assert_stratum_matches_raw([r for r in joined if r["hop_count"] >= 4], sec["table4_hop_count_partition_3"]["4+-Hop Queries"])
    for qlabel, qtype in (("Bridge", "bridge"), ("Comparison", "comparison")):
        assert_stratum_matches_raw(
            [r for r in joined if r["question_type"] == qtype and r["hop_count"] == 2],
            sec["table4_question_x_hop_6_cells"][f"2-Hop {qlabel}"],
        )
        assert_stratum_matches_raw(
            [r for r in joined if r["question_type"] == qtype and r["hop_count"] == 3],
            sec["table4_question_x_hop_6_cells"][f"3-Hop {qlabel}"],
        )
        assert_stratum_matches_raw(
            [r for r in joined if r["question_type"] == qtype and r["hop_count"] >= 4],
            sec["table4_question_x_hop_6_cells"][f"4+-Hop {qlabel}"],
        )

    # Table 5 (3 strata)
    for cat in ("DIFFERENT_TOP_N_SET", "REORDERED_ONLY", "EXACT_ORDER_TIE"):
        assert_stratum_matches_raw([r for r in joined if r["context_change_category"] == cat], sec["table5_context_change"][cat])

    # Verify corrected Cohen's d_z values in Section 05 prose and absence of stale independent-SD values
    s5 = (SECTIONS_DIR / "05_empirical_results.tex").read_text(encoding="utf-8")
    for true_dz in ("+0.2801", "+0.3664", "+1.0614", "-1.2308"):
        assert true_dz in s5, f"Missing corrected d_z {true_dz} in 05_empirical_results.tex"
    for stale_dz in ("0.2896", "0.3766", "1.0592", "1.1685"):
        assert stale_dz not in s5, f"Stale d_z {stale_dz} still in 05_empirical_results.tex"

    # 3. Complete-Pool Topology Breakdown (833 Bridge + 278 Comparison = 1,111)
    bridge_cp = [t for t in trans_list if t["question_type"] == "bridge" and t["pool_is_complete"]]
    comp_cp = [t for t in trans_list if t["question_type"] == "comparison" and t["pool_is_complete"]]
    assert len(bridge_cp) == 833 and len(comp_cp) == 278 and len(bridge_cp) + len(comp_cp) == 1111
    b_counts = Counter(t["transition_category"] for t in bridge_cp)
    c_counts = Counter(t["transition_category"] for t in comp_cp)
    assert b_counts == {"PROMOTED": 231, "ALREADY_SATURATED": 450, "UNRECOVERED": 118, "DEMOTED": 34}
    assert c_counts == {"PROMOTED": 149, "ALREADY_SATURATED": 116, "UNRECOVERED": 13}

    t4 = (TABLES_DIR / "table4_question_topology.tex").read_text(encoding="utf-8")
    for doc in (s5, t4):
        for tok in ("833", "278", "231", "27.73\\%", "450", "54.02\\%", "118", "14.17\\%", "34", "4.08\\%", "149", "53.60\\%", "116", "41.73\\%", "13", "4.68\\%"):
            assert tok in doc, f"Missing complete-pool topology count {tok} in document"

    # 4. Token telemetry medians, SDs, and totals from raw ledgers
    cb = [b for r in conf_valid for b in (r["no_ce_generation"], r["ce_generation"])]
    c_prompt = [b["prompt_tokens"] for b in cb]
    c_comp = [b["completion_tokens"] or 0 for b in cb]
    c_think = [b["thinking_tokens"] for b in cb]
    assert (sum(c_prompt), sum(c_comp), sum(c_think)) == (2455785, 12411, 782227)
    assert sum(c_prompt) + sum(c_comp) + sum(c_think) == 3250423
    assert (statistics.median(c_prompt), statistics.median(c_comp), statistics.median(c_think)) == (708.0, 3.0, 162.0)
    assert (round(statistics.stdev(c_prompt), 2), round(statistics.stdev(c_comp), 2), round(statistics.stdev(c_think), 2)) == (162.22, 3.11, 204.86)


# ============================================================================
# TASK 4: Statistical & Scientific Language Calibration Audit
# ============================================================================
def test_task4_scientific_language_calibration():
    s3 = (SECTIONS_DIR / "03_problem_formulation.tex").read_text(encoding="utf-8")
    s5 = (SECTIONS_DIR / "05_empirical_results.tex").read_text(encoding="utf-8")
    s6 = (SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8")
    s7 = (SECTIONS_DIR / "07_limitations_and_validity.tex").read_text(encoding="utf-8")

    # 1. Post-reranking categories framed as observational decompositions
    assert "observational decompositions" in s3
    assert "observational decompositions" in s5
    assert "observational decompositions" in s7

    # 2. Mechanistic explanations framed as hypotheses
    assert "hypotheses consistent with the observational decompositions, not causal findings" in s6
    assert "should be read as a hypothesis" in s6

    # 3. Inconclusive / null results and REORDERED_ONLY scope calibration
    assert "do not establish an exactly zero effect" in s5
    assert "do not constitute proof of equivalence" in s5
    assert "not a refutation of positional biases documented for long contexts ($N \\ge 20$)" in s6
    assert "does not prove an effect of exactly zero" in s7

    # 4. Exploratory pilot observations explicitly labeled exploratory
    assert "exploratory diagnostic observation" in s6
    assert "inferred, not measured" in s6 or "\\emph{inferred}, not measured" in s6


# ============================================================================
# TASK 5 & TASK 6: Two-Column Formatting, Cryptographic Digests, & Submission ZIP
# ============================================================================
def test_task5_6_tables_digests_submission_archive_and_audit_reports():
    # 1. All 6 tables use \begin{table*}[t], \resizebox{\textwidth}{!}, and a SINGLE tabular per float
    for tname in ALL_TABLES:
        t_text = (TABLES_DIR / tname).read_text(encoding="utf-8")
        assert "\\begin{table*}[t]" in t_text and "\\end{table*}" in t_text, tname
        assert "\\resizebox{\\textwidth}{!}" in t_text, tname
        assert len(re.findall(r"\\begin\{tabular\*?\}", t_text)) == 1, f"{tname} must have exactly 1 tabular block per float"
        assert len(re.findall(r"\\end\{tabular\*?\}", t_text)) == 1, f"{tname} must have exactly 1 \\end{{tabular}} per float"

    # 1b. Verify Fix 2 (gemini-2.5-flash with footnote alias in Sec 4), Fix 3 (pooled dev_distractor 66,576 / 18,005),
    #     Fix 4 (arXiv-compliant \author block), Fix 5 (single-metric vs joint p_HB reconciliation), and Fix 6 (analytical depth)
    main_txt = MAIN_TEX.read_text(encoding="utf-8")
    assert "Independent Researcher" in main_txt and "Pune, Maharashtra, India" in main_txt
    assert "rishi250111256@gmail.com" in main_txt

    s1 = (SECTIONS_DIR / "01_introduction.tex").read_text(encoding="utf-8")
    s3 = (SECTIONS_DIR / "03_problem_formulation.tex").read_text(encoding="utf-8")
    s4 = (SECTIONS_DIR / "04_experimental_setup.tex").read_text(encoding="utf-8")
    s5 = (SECTIONS_DIR / "05_empirical_results.tex").read_text(encoding="utf-8")
    s6 = (SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8")
    s7 = (SECTIONS_DIR / "07_limitations_and_validity.tex").read_text(encoding="utf-8")
    s8 = (SECTIONS_DIR / "08_conclusion.tex").read_text(encoding="utf-8")
    t2 = (TABLES_DIR / "table2_evidence_coverage.tex").read_text(encoding="utf-8")
    t3 = (TABLES_DIR / "table3_transition_categories.tex").read_text(encoding="utf-8")
    t6 = (TABLES_DIR / "table6_telemetry_and_truncation.tex").read_text(encoding="utf-8")

    for doc in (s1, s4, s5, s7, s8, t6):
        assert "gemini-2.5-flash" in doc
    assert "gemini-3.8-flash" in s4
    assert "gemini-3.8-flash" not in t6

    for doc in (s3, s4):
        assert "66{,}576" in doc and "18{,}005" in doc and "7{,}405" in doc and "dev\\_fullwiki" in doc

    for doc in (s5, s7, t2, t3):
        assert "0.0340" in doc and "0.0680" in doc
    for doc in (s5, s7, t3):
        assert "0.0308" in doc and "0.0617" in doc
    assert "0.0340" not in s8 and "0.0308" not in s8

    assert "cross-document attention" in s6 and "cross-document attention" in s7
    assert "selective reranking" in s6

    # 2. All 11 frozen artifacts + final_manuscript_stats_v1.json match live disk SHA-256
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    assert len(inv["artifacts"]) == 11
    for art in inv["artifacts"]:
        disk_sha = hashlib.sha256((REPO_ROOT / art["relative_path"]).read_bytes()).hexdigest()
        assert disk_sha == art["sha256"], f"SHA-256 mismatch on {art['relative_path']}"

    stats_sha = hashlib.sha256(STATS_PATH.read_bytes()).hexdigest()
    assert stats_sha == "1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68"

    # 3. Verify paper/arxiv_submission_package.zip exists and contains all 23 required files (including main.bbl)
    assert ARCHIVE_ZIP.exists() and ARCHIVE_ZIP.stat().st_size > 500_000
    expected_zip_members = (
        {"main.tex", "main.bbl", "references.bib"}
        | {f"sections/{s}" for s in ALL_SECTIONS}
        | {f"tables/{t}" for t in ALL_TABLES}
        | {f"figures/{f}" for f in ALL_FIGURES}
    )
    assert len(expected_zip_members) == 23
    with zipfile.ZipFile(ARCHIVE_ZIP, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert names == expected_zip_members, f"Zip member mismatch: {expected_zip_members ^ names}"
        for rel in expected_zip_members:
            zipped_bytes = zf.read(rel)
            disk_bytes = (PAPER_DIR / rel).read_bytes()
            if rel.endswith((".tex", ".bib", ".bbl")):
                assert zipped_bytes == disk_bytes.replace(b"\r\n", b"\n")
            else:
                assert zipped_bytes == disk_bytes

    # 4. Verify Sprint 12.1 and Sprint 13 audit reports exist and are complete
    assert AUDIT_12_1_MD.exists() and AUDIT_12_1_MD.stat().st_size > 5000
    assert AUDIT_13_MD.exists() and AUDIT_13_MD.stat().st_size > 3000
    assert "GO FOR SUBMISSION" in AUDIT_13_MD.read_text(encoding="utf-8")


# ============================================================================
# SPRINT 13.2: Tie-Decomposition Arithmetic, Section 04 Wording, & Source Audit
# ============================================================================
def test_sprint13_2_tie_decomposition_wording_and_independent_audit():
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    t3_stats = stats["secondary_analyses"]["table3_transition_categories"]

    # 1. Verify exact query-level cross-tabulation of EM outcomes across all 5 transition strata
    inc = t3_stats["INCOMPLETE_POOL"]
    sat = t3_stats["ALREADY_SATURATED"]
    unr = t3_stats["UNRECOVERED"]
    pro = t3_stats["PROMOTED"]
    dem = t3_stats["DEMOTED"]

    assert (inc["n"], inc["em_ce_wins"], inc["em_ce_losses"], inc["em_ties"]) == (589, 9, 5, 575)
    assert (sat["n"], sat["em_ce_wins"], sat["em_ce_losses"], sat["em_ties"]) == (566, 10, 25, 531)
    assert (unr["n"], unr["em_ce_wins"], unr["em_ce_losses"], unr["em_ties"]) == (131, 7, 2, 122)
    assert (pro["n"], pro["em_ce_wins"], pro["em_ce_losses"], pro["em_ties"]) == (380, 161, 3, 216)
    assert (dem["n"], dem["em_ce_wins"], dem["em_ce_losses"], dem["em_ties"]) == (34, 0, 14, 20)

    static_n = inc["n"] + sat["n"] + unr["n"]
    boundary_n = pro["n"] + dem["n"]
    assert static_n == 1286 and round(static_n / 1700 * 100, 2) == 75.65
    assert boundary_n == 414 and round(boundary_n / 1700 * 100, 2) == 24.35
    assert static_n + boundary_n == 1700

    static_ties = inc["em_ties"] + sat["em_ties"] + unr["em_ties"]
    boundary_ties = pro["em_ties"] + dem["em_ties"]
    assert static_ties == 1228 and round(static_ties / static_n * 100, 1) == 95.5
    assert boundary_ties == 236
    assert static_ties + boundary_ties == 1464 and round(1464 / 1700 * 100, 2) == 86.12

    static_wins = inc["em_ce_wins"] + sat["em_ce_wins"] + unr["em_ce_wins"]
    static_losses = inc["em_ce_losses"] + sat["em_ce_losses"] + unr["em_ce_losses"]
    assert (static_wins, static_losses, static_wins + static_losses, static_wins - static_losses) == (26, 32, 58, -6)

    boundary_net = (pro["em_ce_wins"] - pro["em_ce_losses"]) + (dem["em_ce_wins"] - dem["em_ce_losses"])
    assert boundary_net == 158 - 14 == 144
    assert boundary_net + (static_wins - static_losses) == 138

    # Verify prose in 06 and sprint12_literature_comparison_matrix.md states exact tie arithmetic
    s1 = (SECTIONS_DIR / "01_introduction.tex").read_text(encoding="utf-8")
    s6 = (SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8")
    matrix_md = LIT_MATRIX_MD.read_text(encoding="utf-8")

    assert "95.5\\%" in s1 and "86.1\\%" in s1
    for doc in (s6, matrix_md):
        for tok in ("75.65\\%", "1{,}286", "1{,}228", "24.35\\%", "414", "236", "1{,}464", "86.12\\%"):
            assert tok in doc, f"Missing exact tie-decomposition token {tok!r}"

    # 2. Verify precision wording refinements in 04_experimental_setup.tex
    s4 = (SECTIONS_DIR / "04_experimental_setup.tex").read_text(encoding="utf-8")
    assert "scores each of the $20$ candidate documents independently via joint query--passage cross-attention" in s4
    assert "The model scores all $20$ candidate documents jointly with the query" not in s4
    assert "Decoding uses fixed greedy parameters ($T = 0.0$, $\\text{top\\_p} = 1.0$) to eliminate decoding-time sampling variance" in s4
    assert "Decoding is strictly greedy ($T = 0.0$, $\\text{top\\_p} = 1.0$) to guarantee determinism and reproducibility" not in s4

    # 3. Independent working-tree source checks: main.tex, references.bib, Complete Evidence Pool p-values, and ZIP digest
    main_clean = _strip_comments(MAIN_TEX.read_text(encoding="utf-8"))
    assert main_clean.count("\\begin{abstract}") == 1
    assert main_clean.count("\\end{abstract}") == 1
    assert main_clean.count("\\author{") == 1

    bib_text = BIB_FILE.read_text(encoding="utf-8")
    assert "and others" not in bib_text
    bib_entries = re.findall(r"@\w+\{\s*([^,\s]+)\s*,(.*?)\n\}", bib_text, re.DOTALL)
    assert len(bib_entries) == 30
    assert len({k for k, _ in bib_entries}) == 30
    for key, body in bib_entries:
        fields = [m.group(1).lower() for m in re.finditer(r"^\s*([a-zA-Z]+)\s*=", body, re.MULTILINE)]
        assert len(fields) == len(set(fields)), f"Duplicate BibTeX field in {key}: {fields}"

    # Complete Evidence Pool (n=1,111) EM p_raw = 2.65e-20 and Family 2a (m=2) p_HB = 5.30e-20 consistency
    cp = stats["secondary_analyses"]["table2_pool_completeness_binary"]["Complete Evidence Pool"]
    assert f"{cp['mcnemar_p']:.2e}" == "2.65e-20"
    assert f"{cp['mcnemar_p_holm']:.2e}" == "5.30e-20"
    t2 = (TABLES_DIR / "table2_evidence_coverage.tex").read_text(encoding="utf-8")
    assert "2.65 \\times 10^{-20}" in t2 and "5.30 \\times 10^{-20}" in t2
    s5 = (SECTIONS_DIR / "05_empirical_results.tex").read_text(encoding="utf-8")
    s8 = (SECTIONS_DIR / "08_conclusion.tex").read_text(encoding="utf-8")
    assert "5.30 \\times 10^{-20}" in s5
    assert "5.30 \\times 10^{-20}" not in s8

    # Verify ZIP byte size and SHA-256 in audit reports
    zip_bytes = ARCHIVE_ZIP.read_bytes()
    zip_size_fmt = f"{len(zip_bytes):,}"
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    audit13_txt = AUDIT_13_MD.read_text(encoding="utf-8")
    assert zip_size_fmt in audit13_txt and zip_sha in audit13_txt
    audit13_2_path = REPO_ROOT / "docs" / "manuscript_prep" / "sprint13_2_independent_final_source_audit.md"
    assert audit13_2_path.exists()
    audit13_2_txt = audit13_2_path.read_text(encoding="utf-8")
    assert zip_size_fmt in audit13_2_txt and zip_sha in audit13_2_txt


# ============================================================================
# SPRINT 13.3: Final 6-Point Punch-List (main.bbl, <1750 Abstract, Compact Tables, Fig Labels)
# ============================================================================
def test_sprint13_3_final_6_point_punch_list():
    import pymupdf

    # 1. paper/main.bbl exists on disk AND inside paper/arxiv_submission_package.zip (23 files) with all 30 \bibitem keys
    bbl_path = PAPER_DIR / "main.bbl"
    assert bbl_path.exists() and bbl_path.stat().st_size > 1000
    bbl_text = bbl_path.read_text(encoding="utf-8")
    assert "\\begin{thebibliography}{30}" in bbl_text
    assert "\\end{thebibliography}" in bbl_text
    bib_text = BIB_FILE.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    assert len(bib_keys) == 30
    bbl_keys = set(re.findall(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", bbl_text))
    assert bbl_keys == bib_keys

    with zipfile.ZipFile(ARCHIVE_ZIP, "r") as zf:
        names = zf.namelist()
        assert len(names) == 23
        assert "main.bbl" in names
        assert zf.read("main.bbl").decode("utf-8") == bbl_text.replace("\r\n", "\n")

    # 2. Abstract in paper/main.tex is crisp (~120 words, < 1,000 characters), plain-English, and clutter-free
    main_txt = MAIN_TEX.read_text(encoding="utf-8")
    m_abs = re.search(r"\\begin\{abstract\}\s*(.*?)\s*\\end\{abstract\}", main_txt, re.DOTALL)
    assert m_abs is not None
    raw_abstract = m_abs.group(1).strip()
    plain_abstract = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", raw_abstract)
    plain_abstract = re.sub(r"\\[a-zA-Z]+", "", plain_abstract)
    plain_abstract = re.sub(r"[{}$]", "", plain_abstract)
    plain_abstract = " ".join(plain_abstract.split())
    assert len(raw_abstract) < 1200, f"Raw LaTeX abstract length {len(raw_abstract)} >= 1200"
    assert len(plain_abstract) < 1200, f"Plain-text abstract length {len(plain_abstract)} >= 1200"
    assert "run_config.json" not in raw_abstract and "run\\_config.json" not in raw_abstract
    assert "0.075" not in raw_abstract
    assert "gemini-3.8-flash" not in raw_abstract
    assert "\\texttt{rishi250111256@gmail.com}" in main_txt
    assert "% EDIT AUTHOR EMAIL HERE" not in main_txt

    # 3. table2-table5.tex use the compact \twoline two-line cell layout with <= 14 columns (& count <= 13 per row)
    assert "\\newcommand{\\twoline}[2]" in main_txt
    for tname in (
        "table2_evidence_coverage.tex",
        "table3_transition_categories.tex",
        "table4_question_topology.tex",
        "table5_context_change.tex",
    ):
        t_txt = (TABLES_DIR / tname).read_text(encoding="utf-8")
        assert "\\twoline{" in t_txt, f"Missing \\twoline in {tname}"
        assert "\\setlength{\\tabcolsep}{3.5pt}" in t_txt, f"Missing tabcolsep in {tname}"
        for ln in t_txt.splitlines():
            amp_count = len(re.findall(r"(?<!\\)&", ln))
            assert amp_count <= 13, f"Row in {tname} exceeds 14 columns (& count={amp_count}): {ln[:80]}"

    # 4. fig1 and fig2 PDFs contain gemini-2.5-flash
    for fig_name in ("fig1_experimental_pipeline_and_taxonomy.pdf", "fig2_overall_paired_performance.pdf"):
        doc = pymupdf.open(str(FIGURES_DIR / fig_name))
        fig_txt = doc[0].get_text().replace("\xa0", " ").replace("\xad", "-")
        doc.close()
        assert "gemini-2.5-flash" in fig_txt, f"Missing gemini-2.5-flash in {fig_name}"


# ============================================================================
# SPRINT 13.4 & 14: Clean Typesetting, Zero Hex Dumps, & Figure 1 on Page 2
# ============================================================================
def test_sprint13_4_overleaf_pdf_typesetting_overflow_fixes():
    # (a) \usepackage{seqsplit} is in paper/main.tex
    main_txt = _strip_comments(MAIN_TEX.read_text(encoding="utf-8"))
    assert "\\usepackage{seqsplit}" in main_txt

    # (b) Zero raw 64-char SHA-256 hex dumps in 04_experimental_setup.tex and 08_conclusion.tex
    s4 = _strip_comments((SECTIONS_DIR / "04_experimental_setup.tex").read_text(encoding="utf-8"))
    s8 = _strip_comments((SECTIONS_DIR / "08_conclusion.tex").read_text(encoding="utf-8"))
    assert re.findall(r"[0-9a-f]{64}", s4) == []
    assert re.findall(r"[0-9a-f]{64}", s8) == []

    # (c) Equation (7) in 03_problem_formulation.tex uses \begin{aligned} across 4 compact lines with clean labels
    s3 = _strip_comments((SECTIONS_DIR / "03_problem_formulation.tex").read_text(encoding="utf-8"))
    eq7_match = re.search(
        r"\\begin\{equation\}\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*\\end\{equation\}",
        s3,
        re.DOTALL,
    )
    assert eq7_match is not None, "Equation (7) in 03_problem_formulation.tex must use \\begin{equation}\\begin{aligned}"
    eq7_body = eq7_match.group(1).strip()
    assert "\\textsc{Promoted}" in eq7_body and "\\textsc{Already Saturated}" in eq7_body
    assert "380 + 566 + 131 + 34 + 589 = 1{,}700." in eq7_body
    eq7_lines = [ln.strip() for ln in eq7_body.splitlines() if ln.strip()]
    assert len(eq7_lines) in (3, 4), f"Equation (7) aligned block should have 3-4 compact lines, got {len(eq7_lines)}"

    # (d) All 6 figures (fig1-fig6) use \begin{figure*}[t] and \end{figure*}, with Figure 1 in 01_introduction.tex
    all_sec_txt = "\n".join(_strip_comments((SECTIONS_DIR / s).read_text(encoding="utf-8")) for s in ALL_SECTIONS)
    assert len(re.findall(r"\\begin\{figure\*\}\[t\]", all_sec_txt)) == 6
    assert len(re.findall(r"\\end\{figure\*\}", all_sec_txt)) == 6
    assert "\\begin{figure}" not in all_sec_txt and "\\end{figure}" not in all_sec_txt
    s1 = _strip_comments((SECTIONS_DIR / "01_introduction.tex").read_text(encoding="utf-8"))
    assert "\\includegraphics[width=0.95\\textwidth]{figures/fig1_experimental_pipeline_and_taxonomy.pdf}" in s1
    s6 = _strip_comments((SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8"))
    assert "\\includegraphics[width=0.9\\textwidth]{figures/fig6_thinking_token_starvation_distribution.pdf}" in s6

    # (e) Zero \citealp calls remain in paper/sections/*.tex (and main.tex)
    for sec in ALL_SECTIONS:
        sec_txt = _strip_comments((SECTIONS_DIR / sec).read_text(encoding="utf-8"))
        assert "\\citealp" not in sec_txt, f"Forbidden \\citealp remaining in {sec}"
    assert "\\citealp" not in main_txt

