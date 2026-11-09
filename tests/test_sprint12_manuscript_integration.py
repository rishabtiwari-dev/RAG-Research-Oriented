"""Verification suite for full manuscript assembly, bibliography, and end-to-end LaTeX integration."""

import hashlib
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"
SECTIONS_DIR = PAPER_DIR / "sections"
TABLES_DIR = PAPER_DIR / "tables"
FIGURES_DIR = PAPER_DIR / "figures"
MAIN_TEX = PAPER_DIR / "main.tex"
BIB_FILE = PAPER_DIR / "references.bib"
LIT_MATRIX = REPO_ROOT / "docs" / "manuscript_prep" / "sprint12_literature_comparison_matrix.md"
CONF_DIR = REPO_ROOT / "data" / "experiments" / "confirmatory_1700"
STATS_PATH = CONF_DIR / "final_manuscript_stats_v1.json"
INVENTORY_PATH = CONF_DIR / "frozen_artifact_inventory.json"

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

REQUIRED_BIB_KEYS = {
    "yang2018hotpotqa",
    "robertson2009probabilistic",
    "karpukhin2020dense",
    "thakur2021beir",
    "lewis2020retrieval",
    "nogueira2019passage",
    "glass2022re2g",
    "liu2024lost",
    "cuconasu2024power",
    "levy2026lasagna",
    "seetharaman2026scaling",
    "xiong2021answering",
    "mcnemar1947note",
    "edwards1948note",
    "pratt1959remarks",
    "holm1979simple",
    "efron1993introduction",
    "khattab2020colbert",
    "nogueira2020document",
    "sun2023chatgpt",
    "trivedi2023interleaving",
    "press2023measuring",
    "jiang2023active",
    "asai2024selfrag",
    "yan2024corrective",
    "yoran2024making",
    "shi2023large",
    "izacard2021leveraging",
    "guu2020retrieval",
    "wei2022chain",
}

FORBIDDEN_TERMS = [
    "Sprint 5",
    "Sprint 6",
    "Sprint 7",
    "Sprint 8",
    "Sprint 9",
    "Sprint 10",
    "Sprint 11",
    "Sprint 12",
    "C:\\Users",
    "C:/Users",
]

BAD_QUERY_IDS = [
    "5a8286a15542994ebcfad595",
    "5abbc9385542992f0dc3eb5b",
    "5a7736bc554299373536021a",
    "5a84b2995542994c784dda10",
]


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def test_manuscript_files_exist_and_nonempty():
    assert MAIN_TEX.exists() and MAIN_TEX.stat().st_size > 1000
    assert BIB_FILE.exists() and BIB_FILE.stat().st_size > 1000
    assert LIT_MATRIX.exists() and LIT_MATRIX.stat().st_size > 1000
    for sec in ALL_SECTIONS:
        p = SECTIONS_DIR / sec
        assert p.exists(), f"Missing {sec}"
        assert len(p.read_text(encoding="utf-8").strip()) > 1000, f"Too short: {sec}"


@pytest.mark.parametrize("sec_name", ALL_SECTIONS + ["../main.tex"])
def test_latex_syntax_and_balanced_environments(sec_name):
    path = (SECTIONS_DIR / sec_name).resolve()
    text = strip_comments(path.read_text(encoding="utf-8"))
    begins = re.findall(r"\\begin\{([^}]+)\}", text)
    ends = re.findall(r"\\end\{([^}]+)\}", text)
    assert sorted(begins) == sorted(ends), f"Unbalanced environments in {path.name}"
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        else:
            assert stack and stack.pop() == m.group(2), f"Mismatched {m.group(0)} in {path.name}"
    assert not stack
    no_escaped_dollar = text.replace("\\$", "")
    assert no_escaped_dollar.count("$") % 2 == 0, f"Odd $ count in {path.name}"
    assert text.count("{") - text.count("\\{") == text.count("}") - text.count("\\}"), f"Unbalanced braces in {path.name}"


def test_all_inputs_and_graphics_resolve():
    files_to_scan = [MAIN_TEX] + [SECTIONS_DIR / s for s in ALL_SECTIONS]
    input_paths = []
    graphic_paths = []
    for f in files_to_scan:
        text = strip_comments(f.read_text(encoding="utf-8"))
        input_paths.extend(re.findall(r"\\input\{([^}]+)\}", text))
        graphic_paths.extend(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text))

    # Main.tex must input all 8 sections in order
    main_inputs = re.findall(r"\\input\{([^}]+)\}", strip_comments(MAIN_TEX.read_text(encoding="utf-8")))
    expected_main_inputs = [f"sections/{s[:-4]}" for s in ALL_SECTIONS]
    assert main_inputs == expected_main_inputs

    # Every \input resolves under paper/
    for inp in input_paths:
        candidate = PAPER_DIR / (inp if inp.endswith(".tex") else f"{inp}.tex")
        assert candidate.exists() and candidate.stat().st_size > 0, f"Unresolved \\input{{{inp}}}"

    # Every \includegraphics resolves under paper/
    assert len(graphic_paths) == 6
    for g in graphic_paths:
        candidate = PAPER_DIR / g
        assert candidate.exists() and candidate.stat().st_size > 0, f"Unresolved \\includegraphics{{{g}}}"


def test_bibliography_entries_and_citations_resolve():
    bib_text = BIB_FILE.read_text(encoding="utf-8")
    defined_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    assert REQUIRED_BIB_KEYS.issubset(defined_keys), f"Missing BibTeX keys: {REQUIRED_BIB_KEYS - defined_keys}"

    # Verify literature comparison matrix covers all 17 required keys
    matrix_text = LIT_MATRIX.read_text(encoding="utf-8")
    for k in REQUIRED_BIB_KEYS:
        assert k in matrix_text, f"Key {k} missing from literature comparison matrix"

    # Extract all citation commands across main.tex and sections 01-08
    cited_keys = set()
    cite_pattern = re.compile(r"\\cite(?:t|p|alp|author|year)?(?:\[[^\]]*\])*\{([^}]+)\}")
    for f in [MAIN_TEX] + [SECTIONS_DIR / s for s in ALL_SECTIONS]:
        text = strip_comments(f.read_text(encoding="utf-8"))
        for match in cite_pattern.findall(text):
            for key in match.split(","):
                k = key.strip()
                if k:
                    cited_keys.add(k)

    assert cited_keys, "No citations found in manuscript"
    for k in cited_keys:
        assert k in defined_keys, f"Undefined citation key {k!r}"
    assert REQUIRED_BIB_KEYS.issubset(cited_keys), f"Uncited required BibTeX keys: {REQUIRED_BIB_KEYS - cited_keys}"


def test_all_cross_references_resolve():
    labels = set()
    refs = set()
    all_tex_files = [MAIN_TEX] + [SECTIONS_DIR / s for s in ALL_SECTIONS] + sorted(TABLES_DIR.glob("*.tex"))
    for f in all_tex_files:
        text = strip_comments(f.read_text(encoding="utf-8"))
        labels.update(re.findall(r"\\label\{([^}]+)\}", text))
        refs.update(re.findall(r"\\ref\{([^}]+)\}", text))

    for r in refs:
        assert r in labels, f"Unresolved \\ref{{{r}}}"

    expected_sec_labels = {
        "sec:introduction",
        "sec:related_work",
        "sec:problem_formulation",
        "sec:experimental_setup",
        "sec:empirical_results",
        "sec:mechanistic_discussion",
        "sec:limitations",
        "sec:conclusion",
    }
    assert expected_sec_labels.issubset(labels)
    assert (expected_sec_labels - {"sec:introduction"}).issubset(refs)


def test_zero_forbidden_terms_and_bad_query_ids():
    all_paper_files = [MAIN_TEX, BIB_FILE] + [SECTIONS_DIR / s for s in ALL_SECTIONS] + sorted(TABLES_DIR.glob("*.tex"))
    for f in all_paper_files:
        text = f.read_text(encoding="utf-8")
        for term in FORBIDDEN_TERMS:
            assert term not in text, f"Forbidden term {term!r} in {f.name}"
        assert not re.search(r"\bPhase\b", text, re.IGNORECASE), f"Forbidden term 'Phase' in {f.name}"
        assert not re.search(r"\bSprint\s*\d+\b", text, re.IGNORECASE), f"Forbidden 'Sprint N' in {f.name}"
        for bad_id in BAD_QUERY_IDS:
            assert bad_id not in text, f"Erroneous query ID {bad_id} in {f.name}"


def test_main_tex_metadata_and_abstract_completeness():
    main_text = MAIN_TEX.read_text(encoding="utf-8")
    assert "\\documentclass[10pt,twocolumn]{article}" in main_text
    assert "Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG" in main_text
    assert "Rishab Nitin Tiwari" in main_text
    assert "pdfauthor={Rishab Nitin Tiwari}" in main_text
    assert "\\newcommand{\\rupee}{Rs.\\ }" in main_text
    assert "\\bibliographystyle{plainnat}" in main_text
    assert "\\bibliography{references}" in main_text

    # Verify abstract is crisp, human-first, and free of p-value/hash/underscore clutter
    abstract_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_text, re.DOTALL)
    assert abstract_match, "Missing abstract environment"
    abstract = abstract_match.group(1).strip()
    for token in [
        "1,700 HotpotQA queries",
        "+8.1 percentage points",
        "86\\% of queries end in ties",
        "97\\% of net gains",
        "63:1",
    ]:
        assert token in abstract, f"Missing {token!r} in abstract"
    for clutter in ("p_{\\text{HB}}", "\\times 10", "\\mathcal{D}", "\\Delta", "\\_", "gemini-3.8-flash"):
        assert clutter not in abstract, f"Forbidden clutter {clutter!r} found in abstract"


def test_sections_01_02_08_core_requirements():
    s1 = (SECTIONS_DIR / "01_introduction.tex").read_text(encoding="utf-8")
    assert "\\includegraphics[width=0.95\\textwidth]{figures/fig1_experimental_pipeline_and_taxonomy.pdf}" in s1
    for token in ["+8.1", "86.1\\%", "97.1\\%", "95.5\\%", "63:1"]:
        assert token in s1, f"Missing {token!r} in 01_introduction.tex"
    for clutter in ("p_{\\text{HB}}", "1{,}228 + 236 = 1{,}464", "gemini-3.8-flash"):
        assert clutter not in s1, f"Forbidden clutter {clutter!r} found in 01_introduction.tex"
    assert len(re.findall(r"\\begin\{(itemize|enumerate)\}", s1)) == 1
    assert len(re.findall(r"\\item\b", s1)) == 3

    s2 = (SECTIONS_DIR / "02_related_work.tex").read_text(encoding="utf-8")
    assert len(REQUIRED_BIB_KEYS) == 30
    for key in REQUIRED_BIB_KEYS:
        assert key in s2, f"Missing citation {key!r} in 02_related_work.tex"

    s8 = (SECTIONS_DIR / "08_conclusion.tex").read_text(encoding="utf-8")
    for token in ["+8.12", "86.1\\%", "+12.06", "97.1\\%", "+0.68", "+41.58", "-41.18", "0.00", "63:1"]:
        assert token in s8, f"Missing {token!r} in 08_conclusion.tex"
    for clutter in ("p_{\\text{HB}}", "p_{\\text{raw}}", "m = 2", "m = 5", "SHA-256"):
        assert clutter not in s8, f"Forbidden clutter {clutter!r} found in 08_conclusion.tex"
    assert not re.findall(r"[0-9a-f]{64}", s8), "Section 08 should not contain raw 64-char SHA-256 hex dumps"

    # Editorial polish verification
    s4 = (SECTIONS_DIR / "04_experimental_setup.tex").read_text(encoding="utf-8")
    s6 = (SECTIONS_DIR / "06_mechanistic_and_truncation_analysis.tex").read_text(encoding="utf-8")
    assert "(mean $722.29 \\pm 162.22$)" in s4
    assert "(mean $722.29 \\pm 162.22$)" in s6
    assert "or $722.3 \\pm 162.2$" not in s4
    assert "or $722.3 \\pm 162.2$" not in s6
    assert "inferred thinking-token accounting" in s6
    assert "exploratory diagnostic observation" in s6


def test_frozen_artifacts_and_stats_immutable():
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    assert len(inv["artifacts"]) == 11
    for art in inv["artifacts"]:
        digest = hashlib.sha256((REPO_ROOT / art["relative_path"]).read_bytes()).hexdigest()
        assert digest == art["sha256"], f"Modified frozen artifact: {art['relative_path']}"
    stats_sha = hashlib.sha256(STATS_PATH.read_bytes()).hexdigest()
    assert stats_sha == "1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68"
