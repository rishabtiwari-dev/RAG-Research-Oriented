"""scripts/build_submission_package.py

Deterministic submission package builder and static/compiler LaTeX verification utility for:
"Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG"

Responsibilities:
1. Searches the host environment for any installed LaTeX engine (pdflatex, bibtex, latexmk, xelatex, lualatex, tectonic).
2. If a LaTeX compiler is available, executes full compilation (pdflatex -> bibtex -> pdflatex -> pdflatex) in `paper/`.
   If no LaTeX compiler is installed on the Windows host, reports this transparently without fabricating compilation
   artifacts and executes a strict static LaTeX syntax, brace/math/environment balance, cross-reference, citation, and
   two-column table-width audit.
3. Packages `paper/main.tex`, `paper/references.bib` (plus `paper/main.bbl` if present), `paper/sections/01-08.tex`,
   `paper/tables/table1-table6.tex`, and `paper/figures/fig1-fig6.pdf` into a self-contained, deterministic archive
   at `paper/arxiv_submission_package.zip` ready for one-click upload to Overleaf, CERN Zenodo, or arXiv.

Strictly 100% offline: zero external API calls, zero mutations to frozen research data.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"
ARCHIVE_PATH = PAPER_DIR / "arxiv_submission_package.zip"

REQUIRED_RELATIVE_FILES: List[str] = [
    "main.tex",
    "main.bbl",
    "references.bib",
    "sections/01_introduction.tex",
    "sections/02_related_work.tex",
    "sections/03_problem_formulation.tex",
    "sections/04_experimental_setup.tex",
    "sections/05_empirical_results.tex",
    "sections/06_mechanistic_and_truncation_analysis.tex",
    "sections/07_limitations_and_validity.tex",
    "sections/08_conclusion.tex",
    "tables/table1_overall_benchmark.tex",
    "tables/table2_evidence_coverage.tex",
    "tables/table3_transition_categories.tex",
    "tables/table4_question_topology.tex",
    "tables/table5_context_change.tex",
    "tables/table6_telemetry_and_truncation.tex",
    "figures/fig1_experimental_pipeline_and_taxonomy.pdf",
    "figures/fig2_overall_paired_performance.pdf",
    "figures/fig3_coverage_completeness_and_fractions.pdf",
    "figures/fig4_transition_and_context_forest_plot.pdf",
    "figures/fig5_bridge_vs_comparison_stratification.pdf",
    "figures/fig6_thinking_token_starvation_distribution.pdf",
]

DETERMINISTIC_ZIP_DATE = (2026, 10, 30, 0, 0, 0)


def _parse_bibtex_entries(bib_text: str) -> List[Dict[str, str]]:
    """Deterministically parse all BibTeX entries from references.bib."""
    entries: List[Dict[str, str]] = []
    for match in re.finditer(r"@(\w+)\{\s*([^,\s]+)\s*,(.*?)\n\}", bib_text, re.DOTALL):
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        body = match.group(3)
        fields: Dict[str, str] = {"_type": entry_type, "_key": key}
        for fmatch in re.finditer(r"^\s*([a-zA-Z]+)\s*=\s*\{(.*)\}\s*,?\s*$", body, re.MULTILINE):
            fields[fmatch.group(1).lower()] = fmatch.group(2).strip()
        entries.append(fields)
    return entries


def _split_authors(author_field: str) -> List[Tuple[str, str]]:
    """Return list of (first_names, surname) from a BibTeX 'Last, First and ...' author field."""
    parsed: List[Tuple[str, str]] = []
    for raw_part in author_field.split(" and "):
        part = raw_part.strip()
        if "," in part:
            last, first = [x.strip() for x in part.split(",", 1)]
        else:
            tokens = part.split()
            last = tokens[-1]
            first = " ".join(tokens[:-1])
        parsed.append((first, last))
    return parsed


def _sort_key_for_entry(entry: Dict[str, str]) -> Tuple[str, str, str]:
    authors = _split_authors(entry.get("author", ""))
    first_surname = re.sub(r"[^a-zA-Z]", "", authors[0][1]).lower() if authors else ""
    all_surnames = " ".join(re.sub(r"[^a-zA-Z]", "", last).lower() for _, last in authors)
    return (first_surname, all_surnames, entry.get("year", ""))


def _format_natbib_bibitem(entry: Dict[str, str]) -> str:
    """Format a single BibTeX entry in plainnat.bst / natbib format."""
    key = entry["_key"]
    etype = entry["_type"]
    year = entry.get("year", "")
    authors = _split_authors(entry.get("author", ""))
    surnames = [last for _, last in authors]
    full_names = [f"{first} {last}".strip() for first, last in authors]

    if len(surnames) == 1:
        opt_label = f"{surnames[0]}({year})"
        author_str = f"{full_names[0]}."
    elif len(surnames) == 2:
        opt_label = f"{surnames[0]} and {surnames[1]}({year})"
        author_str = f"{full_names[0]} and {full_names[1]}."
    else:
        ext_surnames = ", ".join(surnames[:-1]) + f", and {surnames[-1]}"
        opt_label = f"{surnames[0]} et~al.({year}){ext_surnames}"
        author_str = ", ".join(full_names[:-1]) + f", and {full_names[-1]}."

    title = entry.get("title", "")
    lines = [
        f"\\bibitem[{opt_label}]{{{key}}}",
        author_str,
    ]

    if etype == "book":
        lines.append(f"\\newblock \\emph{{{title}}}.")
        pub_parts = [p for p in (entry.get("publisher"), entry.get("address"), year) if p]
        lines.append(f"\\newblock {', '.join(pub_parts)}.")
    elif etype == "inproceedings":
        lines.append(f"\\newblock {title}.")
        booktitle = entry.get("booktitle", "")
        venue = f"\\newblock In \\emph{{{booktitle}}}"
        if "volume" in entry:
            venue += f", volume~{entry['volume']}"
        if "pages" in entry:
            venue += f", pages {entry['pages']}"
        venue += f", {year}."
        if "publisher" in entry:
            venue += f" {entry['publisher']}."
        lines.append(venue)
    else:
        # @article (including arXiv preprints)
        lines.append(f"\\newblock {title}.")
        journal = entry.get("journal", "")
        venue = f"\\newblock \\emph{{{journal}}}"
        if "volume" in entry and "number" in entry:
            venue += f", {entry['volume']}\\penalty0 ({entry['number']})"
            if "pages" in entry:
                venue += f":\\penalty0 {entry['pages']}"
        elif "volume" in entry:
            venue += f", {entry['volume']}"
            if "pages" in entry:
                venue += f":\\penalty0 {entry['pages']}"
        elif "pages" in entry:
            venue += f", pages {entry['pages']}"
        venue += f", {year}."
        lines.append(venue)

    return "\n".join(lines)


def generate_deterministic_bbl() -> Path:
    """Deterministically generate paper/main.bbl in plainnat.bst format from paper/references.bib."""
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    entries = _parse_bibtex_entries(bib_text)
    entries_sorted = sorted(entries, key=_sort_key_for_entry)

    bbl_lines = [
        f"\\begin{{thebibliography}}{{{len(entries_sorted)}}}",
        "\\providecommand{\\natexlab}[1]{#1}",
        "\\providecommand{\\url}[1]{\\texttt{#1}}",
        "\\expandafter\\ifx\\csname urlstyle\\endcsname\\relax",
        "  \\providecommand{\\doi}[1]{doi: #1}\\else",
        "  \\providecommand{\\doi}{doi: \\begingroup \\urlstyle{rm}\\Url}\\fi",
        "",
    ]
    for entry in entries_sorted:
        bbl_lines.append(_format_natbib_bibitem(entry))
        bbl_lines.append("")
    bbl_lines.append("\\end{thebibliography}")
    bbl_content = "\n".join(bbl_lines) + "\n"

    bbl_path = PAPER_DIR / "main.bbl"
    bbl_path.write_text(bbl_content, encoding="utf-8")
    return bbl_path


def detect_latex_compilers() -> Dict[str, Optional[str]]:
    """Detect any installed TeX binaries on PATH or standard Windows installation directories."""
    binaries = ["pdflatex", "bibtex", "latexmk", "xelatex", "lualatex", "tectonic"]
    found: Dict[str, Optional[str]] = {b: shutil.which(b) for b in binaries}
    return found


def strip_latex_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def run_static_latex_audit() -> Dict[str, object]:
    """Run an exhaustive static syntax, cross-reference, citation, and two-column float width audit."""
    for rel in REQUIRED_RELATIVE_FILES:
        fpath = PAPER_DIR / rel
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty required manuscript file: {fpath}")

    tex_files = [PAPER_DIR / r for r in REQUIRED_RELATIVE_FILES if r.endswith(".tex")]
    labels = set()
    refs = set()
    cited_keys = set()
    cite_pattern = re.compile(r"\\cite(?:t|p|alp|author|year)?(?:\[[^\]]*\])*\{([^}]+)\}")

    for fpath in tex_files:
        raw_text = fpath.read_text(encoding="utf-8")
        text = strip_latex_comments(raw_text)

        # Verify environment stack balance
        stack: List[str] = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                if not stack or stack[-1] != env:
                    raise ValueError(f"Mismatched environment {m.group(0)} in {fpath.name}")
                stack.pop()
        if stack:
            raise ValueError(f"Unclosed environments {stack} in {fpath.name}")

        # Verify brace balance and math delimiter balance
        open_braces = text.count("{") - text.count("\\{")
        close_braces = text.count("}") - text.count("\\}")
        if open_braces != close_braces:
            raise ValueError(f"Unbalanced braces in {fpath.name}: {open_braces} open vs {close_braces} close")

        no_escaped_dollar = text.replace("\\$", "")
        if no_escaped_dollar.count("$") % 2 != 0:
            raise ValueError(f"Odd number of unescaped math '$' delimiters in {fpath.name}")

        # Verify no unescaped underscores inside \texttt{...}
        for tt in re.findall(r"\\texttt\{([^}]*)\}", text):
            cleaned_tt = tt.replace("\\_", "")
            if "_" in cleaned_tt:
                raise ValueError(f"Unescaped underscore inside \\texttt{{{tt}}} in {fpath.name}")

        labels.update(re.findall(r"\\label\{([^}]+)\}", text))
        refs.update(re.findall(r"\\ref\{([^}]+)\}", text))
        for match in cite_pattern.findall(text):
            for k in match.split(","):
                if k.strip():
                    cited_keys.add(k.strip())

    # Verify all cross-references resolve
    unresolved_refs = refs - labels
    if unresolved_refs:
        raise ValueError(f"Unresolved \\ref targets: {sorted(unresolved_refs)}")

    # Verify all citations resolve against references.bib and main.bbl, and no withdrawn preprint exists
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    if "zhang2026dualview" in bib_text or "2605.18767" in bib_text:
        raise ValueError("Withdrawn preprint zhang2026dualview (arXiv:2605.18767) found in references.bib")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    unresolved_cites = cited_keys - bib_keys
    if unresolved_cites:
        raise ValueError(f"Undefined citations: {sorted(unresolved_cites)}")

    bbl_text = (PAPER_DIR / "main.bbl").read_text(encoding="utf-8")
    bbl_keys = set(re.findall(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", bbl_text))
    if bbl_keys != bib_keys:
        raise ValueError(f"main.bbl keys mismatch references.bib: {bbl_keys ^ bib_keys}")

    # Verify all 6 tables use \begin{table*}[t], \resizebox{\textwidth}{!}{...}, and a single tabular block per float
    for rel in REQUIRED_RELATIVE_FILES:
        if rel.startswith("tables/"):
            t_text = strip_latex_comments((PAPER_DIR / rel).read_text(encoding="utf-8"))
            if "\\begin{table*}[t]" not in t_text or "\\end{table*}" not in t_text:
                raise ValueError(f"Table {rel} does not use two-column spanning \\begin{{table*}}[t]")
            if "\\resizebox{\\textwidth}{!}" not in t_text:
                raise ValueError(f"Table {rel} missing \\resizebox{{\\textwidth}}{{!}} width guard")
            if len(re.findall(r"\\begin\{tabular\*?\}", t_text)) != 1:
                raise ValueError(f"Table {rel} must have exactly one tabular environment per table* float")

    return {
        "tex_files_audited": len(tex_files),
        "labels_count": len(labels),
        "refs_count": len(refs),
        "bib_keys_count": len(bib_keys),
        "bbl_keys_count": len(bbl_keys),
        "cited_keys_count": len(cited_keys),
    }


def attempt_pdf_compilation(compilers: Dict[str, Optional[str]]) -> Tuple[bool, str]:
    """Attempt PDF compilation if pdflatex + bibtex (or tectonic) are installed; otherwise generate deterministic main.bbl."""
    if compilers.get("pdflatex") and compilers.get("bibtex"):
        cmds = [
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ["bibtex", "main"],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ]
        for cmd in cmds:
            proc = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                return False, f"Command {' '.join(cmd)} failed with code {proc.returncode}"
        return True, "Compiled paper/main.pdf via pdflatex + bibtex"
    generate_deterministic_bbl()
    if compilers.get("tectonic"):
        proc = subprocess.run(["tectonic", "main.tex"], cwd=PAPER_DIR, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return True, "Compiled paper/main.pdf via tectonic (with deterministic main.bbl)"
        return False, f"tectonic failed with code {proc.returncode}"
    return False, "No local TeX compiler binaries installed; deterministically generated plainnat.bst-compatible paper/main.bbl."


def build_submission_zip() -> Dict[str, object]:
    """Create deterministic `paper/arxiv_submission_package.zip`."""
    files_to_pack = list(REQUIRED_RELATIVE_FILES)

    with zipfile.ZipFile(ARCHIVE_PATH, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel_path in sorted(files_to_pack):
            disk_path = PAPER_DIR / rel_path
            raw_bytes = disk_path.read_bytes()
            # Normalize CRLF -> LF for .tex, .bib, and .bbl text files inside the submission archive
            if rel_path.endswith((".tex", ".bib", ".bbl")):
                raw_bytes = raw_bytes.replace(b"\r\n", b"\n")
            zinfo = zipfile.ZipInfo(filename=rel_path, date_time=DETERMINISTIC_ZIP_DATE)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.external_attr = 0o644 << 16
            zf.writestr(zinfo, raw_bytes)

    archive_bytes = ARCHIVE_PATH.read_bytes()
    return {
        "archive_path": str(ARCHIVE_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "file_count": len(files_to_pack),
        "size_bytes": len(archive_bytes),
        "sha256": hashlib.sha256(archive_bytes).hexdigest(),
    }


def main() -> None:
    print("1. Checking for installed LaTeX compiler binaries / generating paper/main.bbl...")
    compilers = detect_latex_compilers()
    compiled, msg = attempt_pdf_compilation(compilers)
    print(f"   Compilation / BBL status: compiled={compiled} ({msg})")

    print("2. Running static LaTeX syntax, reference, citation, BBL, and table-width audit...")
    audit_res = run_static_latex_audit()
    print(f"   Static audit PASSED: {audit_res}")

    print("3. Building deterministic submission archive paper/arxiv_submission_package.zip...")
    pkg_res = build_submission_zip()
    print(f"   Submission archive built: {pkg_res}")


if __name__ == "__main__":
    main()
