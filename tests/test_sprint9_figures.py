"""Sprint 9 Verification Suite: Programmatic Publication Figures.

Validates the 6 publication figures (12 files: 6 vector PDFs, 6 300 DPI PNGs)
generated in `paper/figures/`.

Strictly offline: zero external network requests, zero model calls, $0.00 spend.
Verifies file existence, headers, pixel dimensions, DPI metadata, sample size
exhaustiveness, confidence interval ordering, numerical alignment with
`final_manuscript_stats_v1.json`, token accounting, and frozen artifact immutability.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from PIL import Image
import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
STATS_V1_PATH = PROJECT_ROOT / "data" / "experiments" / "confirmatory_1700" / "final_manuscript_stats_v1.json"
INVENTORY_PATH = PROJECT_ROOT / "data" / "experiments" / "confirmatory_1700" / "frozen_artifact_inventory.json"
TRANSITIONS_PATH = PROJECT_ROOT / "data" / "experiments" / "confirmatory_1700" / "transition_records_1700.jsonl"
EVAL_RECORDS_PATH = PROJECT_ROOT / "data" / "experiments" / "confirmatory_1700" / "runs" / "confirmatory_20k_5n_20261029_095900" / "evaluation_records.jsonl"
PILOT_EVAL_PATH = PROJECT_ROOT / "data" / "pilot" / "runs" / "pilot_20k_5n_20261027_183528" / "evaluation_records.jsonl"

EXPECTED_FIGURE_BASENAMES = [
    "fig1_experimental_pipeline_and_taxonomy",
    "fig2_overall_paired_performance",
    "fig3_coverage_completeness_and_fractions",
    "fig4_transition_and_context_forest_plot",
    "fig5_bridge_vs_comparison_stratification",
    "fig6_thinking_token_starvation_distribution",
]


@pytest.fixture(scope="module")
def stats_v1() -> Dict[str, Any]:
    assert STATS_V1_PATH.exists(), f"Missing stats v1: {STATS_V1_PATH}"
    with open(STATS_V1_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def inventory() -> Dict[str, Any]:
    assert INVENTORY_PATH.exists(), f"Missing inventory: {INVENTORY_PATH}"
    with open(INVENTORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# 1. File Existence and Non-Emptiness
# ============================================================================
def test_all_12_figure_files_exist_and_non_empty():
    assert FIGURES_DIR.exists(), f"Missing figures directory: {FIGURES_DIR}"
    for base in EXPECTED_FIGURE_BASENAMES:
        pdf_path = FIGURES_DIR / f"{base}.pdf"
        png_path = FIGURES_DIR / f"{base}.png"
        assert pdf_path.exists(), f"Missing PDF figure: {pdf_path}"
        assert png_path.exists(), f"Missing PNG figure: {png_path}"
        assert pdf_path.stat().st_size > 10_000, f"PDF file too small: {pdf_path}"
        assert png_path.stat().st_size > 10_000, f"PNG file too small: {png_path}"


# ============================================================================
# 2. PDF Format, Header, and Page Structure
# ============================================================================
@pytest.mark.parametrize("base", EXPECTED_FIGURE_BASENAMES)
def test_pdf_validity_and_page_metrics(base: str):
    pdf_path = FIGURES_DIR / f"{base}.pdf"
    with open(pdf_path, "rb") as f:
        header = f.read(5)
    assert header == b"%PDF-", f"Invalid PDF header in {pdf_path}: {header}"

    doc = pymupdf.open(str(pdf_path))
    assert len(doc) == 1, f"Expected exactly 1 page in {pdf_path}, found {len(doc)}"
    page = doc[0]
    rect = page.rect
    assert rect.width >= 500, f"PDF width {rect.width} is smaller than expected 500 pt"
    assert rect.height >= 300, f"PDF height {rect.height} is smaller than expected 300 pt"
    text = page.get_text()
    assert len(text.strip()) > 20, f"PDF text content in {pdf_path} appears empty or unextractable"
    doc.close()


# ============================================================================
# 3. PNG Format, 300 DPI, and Dimensions
# ============================================================================
@pytest.mark.parametrize("base", EXPECTED_FIGURE_BASENAMES)
def test_png_validity_and_resolution(base: str):
    png_path = FIGURES_DIR / f"{base}.png"
    with open(png_path, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic bytes in {png_path}"

    with Image.open(png_path) as im:
        assert im.format == "PNG", f"Expected PNG format, got {im.format}"
        assert im.width >= 2500, f"PNG width {im.width} px is too small for 300 DPI publication figure"
        assert im.height >= 1500, f"PNG height {im.height} px is too small for 300 DPI publication figure"
        dpi = im.info.get("dpi")
        assert dpi is not None, f"PNG missing DPI metadata in {png_path}"
        assert 295.0 <= dpi[0] <= 305.0, f"Horizontal DPI {dpi[0]} not ~300"
        assert 295.0 <= dpi[1] <= 305.0, f"Vertical DPI {dpi[1]} not ~300"


# ============================================================================
# 4. Numerical Alignment with Authoritative Statistics
# ============================================================================
def test_figure2_numbers_trace_to_final_stats(stats_v1: Dict[str, Any]):
    primary = stats_v1["primary_paired_comparison"]
    assert round(primary["delta_em_pp"], 2) == 8.12
    assert round(primary["delta_f1_pp"], 2) == 10.52
    assert primary["n"] == 1700

    doc = pymupdf.open(str(FIGURES_DIR / "fig2_overall_paired_performance.pdf"))
    text = doc[0].get_text().replace("\xa0", " ")
    doc.close()
    assert "8.12" in text
    assert "10.52" in text
    assert "N = 1,700" in text


def test_figure3_numbers_trace_to_final_stats(stats_v1: Dict[str, Any]):
    sec = stats_v1["secondary_analyses"]["table2_pool_completeness_binary"]
    comp = sec["Complete Evidence Pool"]
    incomp = sec["Incomplete Evidence Pool"]

    assert comp["n"] == 1111
    assert incomp["n"] == 589
    assert comp["n"] + incomp["n"] == 1700
    assert round(comp["delta_em_pp"], 2) == 12.06
    assert round(incomp["delta_em_pp"], 2) == 0.68

    doc = pymupdf.open(str(FIGURES_DIR / "fig3_coverage_completeness_and_fractions.pdf"))
    text = doc[0].get_text().replace("\xa0", " ")
    doc.close()
    assert "1,111" in text
    assert "589" in text
    assert "12.06" in text
    assert "0.68" in text


def test_figure4_numbers_trace_to_final_stats(stats_v1: Dict[str, Any]):
    t3 = stats_v1["secondary_analyses"]["table3_transition_categories"]
    prom = t3["PROMOTED"]
    sat = t3["ALREADY_SATURATED"]
    unrec = t3["UNRECOVERED"]
    dem = t3["DEMOTED"]

    assert prom["n"] == 380
    assert sat["n"] == 566
    assert unrec["n"] == 131
    assert dem["n"] == 34
    assert prom["n"] + sat["n"] + unrec["n"] + dem["n"] == 1111

    assert round(prom["delta_em_pp"], 2) == 41.58
    assert round(prom["delta_f1_pp"], 2) == 50.14
    assert round(sat["delta_em_pp"], 2) == -2.65
    assert round(dem["delta_em_pp"], 2) == -41.18

    t5 = stats_v1["secondary_analyses"]["table5_context_change"]
    diff_set = t5["DIFFERENT_TOP_N_SET"]
    reorder = t5["REORDERED_ONLY"]
    exact_tie = t5["EXACT_ORDER_TIE"]
    assert diff_set["n"] == 1603
    assert reorder["n"] == 93
    assert exact_tie["n"] == 4
    assert diff_set["n"] + reorder["n"] + exact_tie["n"] == 1700

    assert round(diff_set["delta_em_pp"], 2) == 8.61
    assert round(reorder["delta_em_pp"], 2) == 0.00
    assert round(exact_tie["delta_em_pp"], 2) == 0.00

    doc = pymupdf.open(str(FIGURES_DIR / "fig4_transition_and_context_forest_plot.pdf"))
    text = doc[0].get_text().replace("\xa0", " ")
    doc.close()
    assert "41.58" in text
    assert "50.14" in text
    assert "-41.18" in text or "41.18" in text
    assert "1,603" in text
    assert "93" in text


def test_figure5_numbers_and_complete_pool_reconciliation():
    trans_recs = []
    with open(TRANSITIONS_PATH, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                trans_recs.append(json.loads(ln))
    assert len(trans_recs) == 1700

    bridge_comp = [r for r in trans_recs if r["question_type"] == "bridge" and r.get("pool_is_complete")]
    comp_comp = [r for r in trans_recs if r["question_type"] == "comparison" and r.get("pool_is_complete")]

    assert len(bridge_comp) == 833
    assert len(comp_comp) == 278
    assert len(bridge_comp) + len(comp_comp) == 1111

    bridge_prom = sum(1 for r in bridge_comp if r["transition_category"] == "PROMOTED")
    comp_prom = sum(1 for r in comp_comp if r["transition_category"] == "PROMOTED")

    assert bridge_prom == 231
    assert comp_prom == 149
    assert bridge_prom + comp_prom == 380

    assert round(bridge_prom / len(bridge_comp) * 100, 2) == 27.73
    assert round(comp_prom / len(comp_comp) * 100, 2) == 53.60

    doc = pymupdf.open(str(FIGURES_DIR / "fig5_bridge_vs_comparison_stratification.pdf"))
    text = doc[0].get_text().replace("\xa0", " ")
    doc.close()
    assert "833" in text
    assert "278" in text
    assert "27.7%" in text or "27.73%" in text
    assert "53.6%" in text or "53.60%" in text


def test_figure6_thinking_token_telemetry():
    eval_pairs = []
    with open(EVAL_RECORDS_PATH, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                eval_pairs.append(json.loads(ln))
    valid_pairs = [p for p in eval_pairs if p.get("is_valid_pair")]
    assert len(valid_pairs) == 1700

    branches = []
    for p in valid_pairs:
        branches.append(p["no_ce_generation"])
        branches.append(p["ce_generation"])
    assert len(branches) == 3400

    prompt_toks = sum(b.get("prompt_tokens") or 0 for b in branches)
    comp_toks = sum(b.get("completion_tokens") or 0 for b in branches)
    think_toks = sum(b.get("thinking_tokens") or 0 for b in branches)
    tot_toks = sum(b.get("total_tokens") or 0 for b in branches)

    assert prompt_toks == 2455785
    assert comp_toks == 12411
    assert think_toks == 782227
    assert tot_toks == 3250423
    assert prompt_toks + comp_toks + think_toks == tot_toks

    stop_count = sum(1 for b in branches if b.get("finish_reason") == "STOP")
    max_count = sum(1 for b in branches if b.get("finish_reason") == "MAX_TOKENS")
    assert stop_count == 3398
    assert max_count == 2
    assert stop_count + max_count == 3400

    # Pilot truncation audit
    pilot_pairs = []
    with open(PILOT_EVAL_PATH, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                pilot_pairs.append(json.loads(ln))
    valid_pilot = [p for p in pilot_pairs if p.get("is_valid_pair")]
    assert len(valid_pilot) == 50

    pilot_outputs = []
    for p in valid_pilot:
        for branch_name in ["no_ce_generation", "ce_generation"]:
            gen = p[branch_name]
            pt = gen["prompt_tokens"]
            ct = gen["completion_tokens"]
            tt = gen["total_tokens"]
            think = tt - (pt + ct)
            tot_out = think + ct
            pilot_outputs.append(tot_out)
    assert len(pilot_outputs) == 100
    assert pilot_outputs.count(124) == 36
    pilot_starved_pct = (36 / 100) * 100
    assert pilot_starved_pct == 36.0

    doc = pymupdf.open(str(FIGURES_DIR / "fig6_thinking_token_starvation_distribution.pdf"))
    text = doc[0].get_text().replace("\xa0", " ")
    doc.close()
    assert "230.1" in text or "230.07" in text
    assert "3.7" in text or "3.65" in text
    assert "36.0%" in text
    assert "99.94%" in text


# ============================================================================
# 5. Confidence Intervals Ordering
# ============================================================================
def test_all_confidence_intervals_ordering(stats_v1: Dict[str, Any]):
    def check_ci(row: Dict[str, Any], name: str):
        delta = row["delta_em_pp"]
        ci = row["ci_delta_em_95_pp"]
        lower, upper = ci[0], ci[1]
        assert lower <= delta <= upper, f"CI ordering broken for {name}: {lower} <= {delta} <= {upper}"
        assert upper - lower >= 0, f"Negative CI width for {name}: [{lower}, {upper}]"

    # Primary
    check_ci(stats_v1["primary_paired_comparison"], "primary_overall")

    # Table 2 Pool Completeness
    for k, row in stats_v1["secondary_analyses"]["table2_pool_completeness_binary"].items():
        check_ci(row, f"t2_{k}")

    # Table 3 Transitions
    for k, row in stats_v1["secondary_analyses"]["table3_transition_categories"].items():
        check_ci(row, f"t3_{k}")

    # Table 5 Context Change
    for k, row in stats_v1["secondary_analyses"]["table5_context_change"].items():
        check_ci(row, f"t5_{k}")


# ============================================================================
# 6. Frozen Artifact Inventory Byte Immutability
# ============================================================================
def test_frozen_artifacts_sha256_unmodified(inventory: Dict[str, Any]):
    artifacts = inventory["artifacts"]
    assert len(artifacts) == 11, f"Expected 11 frozen artifacts, found {len(artifacts)}"
    for art in artifacts:
        rel_path = art["relative_path"]
        expected_sha = art["sha256"]
        full_path = PROJECT_ROOT / rel_path
        assert full_path.exists(), f"Frozen artifact missing: {full_path}"
        current_sha = hashlib.sha256(full_path.read_bytes()).hexdigest()
        assert current_sha == expected_sha, (
            f"FROZEN ARTIFACT MUTATED! {rel_path} current sha {current_sha} != expected {expected_sha}"
        )


# ============================================================================
# 7. Sprint 9.1: PDF font subsetting and internal-jargon checks
# ============================================================================
@pytest.mark.parametrize("base", EXPECTED_FIGURE_BASENAMES)
def test_pdf_size_under_300kb_confirms_font_subsetting(base: str):
    size = (FIGURES_DIR / f"{base}.pdf").stat().st_size
    assert size < 300 * 1024, f"{base}.pdf is {size} bytes; font subsetting/garbage collection did not apply"


@pytest.mark.parametrize("base", EXPECTED_FIGURE_BASENAMES)
def test_no_internal_sprint_jargon_in_figure_text(base: str):
    doc = pymupdf.open(str(FIGURES_DIR / f"{base}.pdf"))
    text = doc[0].get_text().replace("\xa0", " ").replace("\xad", "")
    doc.close()
    assert "Sprint 5" not in text, f"'Sprint 5' found in {base}"
    assert "Sprint 6" not in text, f"'Sprint 6' found in {base}"


def test_figure6_protocol_labels_and_telemetry_provenance_note():
    doc = pymupdf.open(str(FIGURES_DIR / "fig6_thinking_token_starvation_distribution.pdf"))
    text = doc[0].get_text().replace("\xa0", " ").replace("\xad", "").replace("\n", " ")
    doc.close()
    assert "Exploratory Pilot Protocol (N = 50, max_tokens = 128)" in text
    assert "Confirmatory Protocol (N = 1,700, max_tokens = 1024)" in text
    assert "inferred" in text and "directly recorded" in text


def test_fig1_and_fig2_model_labels():
    doc1 = pymupdf.open(str(FIGURES_DIR / "fig1_experimental_pipeline_and_taxonomy.pdf"))
    text1 = doc1[0].get_text().replace("\xa0", " ").replace("\xad", "-")
    doc1.close()
    assert "gemini-2.5-flash" in text1

    doc2 = pymupdf.open(str(FIGURES_DIR / "fig2_overall_paired_performance.pdf"))
    text2 = doc2[0].get_text().replace("\xa0", " ").replace("\xad", "-")
    doc2.close()
    assert "gemini-2.5-flash" in text2
    assert "gemini-3.8-flash" not in text2
