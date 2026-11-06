"""scripts/generate_sprint9_figures.py

Reproducible, publication-grade figure generator for:
"Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG"

Generates 6 figures (both vector PDF and 300 DPI PNG) in `paper/figures/`:
  - Fig 1: fig1_experimental_pipeline_and_taxonomy.{pdf,png}
  - Fig 2: fig2_overall_paired_performance.{pdf,png}
  - Fig 3: fig3_coverage_completeness_and_fractions.{pdf,png}
  - Fig 4: fig4_transition_and_context_forest_plot.{pdf,png}
  - Fig 5: fig5_bridge_vs_comparison_stratification.{pdf,png}
  - Fig 6: fig6_thinking_token_starvation_distribution.{pdf,png}

Deterministic, 100% offline, zero network requests, zero LLM calls.
Directly reads verified local experimental ledgers and final_manuscript_stats_v1.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "paper" / "figures"

FONT_REG = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD = "C:/Windows/Fonts/arialbd.ttf"
FONT_ITAL = "C:/Windows/Fonts/ariali.ttf"

# Colorblind-safe palette (Wong / Tol / Okabe-Ito inspired)
C_NAVY = (0.00, 0.45, 0.70)       # #0072B2 Primary CE / Accent blue
C_AMBER = (0.90, 0.60, 0.00)      # #E69F00 Accent warm / Highlight
C_GREEN = (0.00, 0.62, 0.45)      # #009E73 Promotion / Success green
C_RED = (0.84, 0.37, 0.00)        # #D55E00 Demotion / Loss vermilion
C_SKY = (0.35, 0.70, 0.90)        # #56B4E9 Secondary blue
C_PURPLE = (0.80, 0.47, 0.65)     # #CC79A7 Comparison / Bridge accent
C_DARK = (0.15, 0.18, 0.22)       # Text dark
C_SLATE = (0.40, 0.45, 0.50)      # No-CE baseline / secondary text
C_LIGHT_GRAY = (0.92, 0.93, 0.95) # Panel / Card fill
C_BORDER = (0.75, 0.78, 0.82)     # Card border
C_GRID = (0.88, 0.90, 0.92)       # Subtle gridlines
C_WHITE = (1.00, 1.00, 1.00)      # Pure white


# ============================================================================
# Reusable High-Fidelity Canvas
# ============================================================================
class PublicationCanvas:
    """Vector canvas with PyMuPDF drawing primitives and 300 DPI raster export."""

    def __init__(self, width: float, height: float, bg_color: Tuple[float, float, float] = C_WHITE):
        self.width = width
        self.height = height
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=width, height=height)
        self.page.insert_font(fontname="Arial", fontfile=FONT_REG)
        self.page.insert_font(fontname="ArialBold", fontfile=FONT_BOLD)
        self.page.insert_font(fontname="ArialItalic", fontfile=FONT_ITAL)
        self.font_reg = pymupdf.Font(fontfile=FONT_REG)
        self.font_bold = pymupdf.Font(fontfile=FONT_BOLD)
        self.font_ital = pymupdf.Font(fontfile=FONT_ITAL)

        # Background fill
        shape = self.page.new_shape()
        shape.draw_rect(pymupdf.Rect(0, 0, width, height))
        shape.finish(fill=bg_color, color=None)
        shape.commit()

    def text_width(self, text: str, fontsize: float, bold: bool = False, italic: bool = False) -> float:
        f = self.font_bold if bold else (self.font_ital if italic else self.font_reg)
        return f.text_length(text, fontsize=fontsize)

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        fontsize: float = 10,
        color: Tuple[float, float, float] = C_DARK,
        bold: bool = False,
        italic: bool = False,
        align: str = "left",
    ) -> float:
        fontname = "ArialBold" if bold else ("ArialItalic" if italic else "Arial")
        w = self.text_width(text, fontsize, bold=bold, italic=italic)
        if align == "center":
            x_pos = x - w / 2.0
        elif align == "right":
            x_pos = x - w
        else:
            x_pos = x
        self.page.insert_text(pymupdf.Point(x_pos, y), text, fontname=fontname, fontsize=fontsize, color=color)
        return w

    def draw_wrapped(
        self,
        x: float,
        y: float,
        text: str,
        max_width: float,
        fontsize: float = 8.0,
        color: Tuple[float, float, float] = C_DARK,
        bold: bool = False,
        italic: bool = False,
        line_height: Optional[float] = None,
        indent: float = 7.0,
    ) -> float:
        """Greedy word-wrap inside max_width; continuation lines are indented. Returns next baseline y."""
        lh = line_height or fontsize * 1.3
        words = text.split(" ")
        lines: List[str] = []
        cur = ""
        for w in words:
            trial = (cur + " " + w).strip()
            avail = max_width if not lines else max_width - indent
            if cur and self.text_width(trial, fontsize, bold=bold, italic=italic) > avail:
                lines.append(cur)
                cur = w
            else:
                cur = trial
        if cur:
            lines.append(cur)
        for i, ln in enumerate(lines):
            self.draw_text(x + (indent if i else 0.0), y + i * lh, ln, fontsize=fontsize, color=color, bold=bold, italic=italic)
        return y + len(lines) * lh

    def draw_rect(
        self,
        rect: pymupdf.Rect,
        fill: Optional[Tuple[float, float, float]] = None,
        stroke: Optional[Tuple[float, float, float]] = C_BORDER,
        width: float = 1.0,
        radius: float = 0.0,
    ) -> None:
        shape = self.page.new_shape()
        if radius > 0:
            if radius > 0.5:
                # Convert point radius to fraction of min(w, h)
                min_dim = min(rect.width, rect.height)
                if min_dim > 0:
                    r_pct = min(0.49, max(0.01, radius / min_dim))
                    shape.draw_rect(rect, radius=r_pct)
                else:
                    shape.draw_rect(rect)
            else:
                shape.draw_rect(rect, radius=radius)
        else:
            shape.draw_rect(rect)
        shape.finish(fill=fill, color=stroke, width=width)
        shape.commit()

    def draw_line(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: Tuple[float, float, float] = C_DARK,
        width: float = 1.0,
        dashes: Optional[str] = None,
    ) -> None:
        shape = self.page.new_shape()
        shape.draw_line(pymupdf.Point(p1[0], p1[1]), pymupdf.Point(p2[0], p2[1]))
        shape.finish(color=color, width=width, dashes=dashes)
        shape.commit()

    def draw_arrow(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: Tuple[float, float, float] = C_DARK,
        width: float = 1.2,
        arrow_size: float = 6.0,
    ) -> None:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux

        shaft_end = (p2[0] - ux * arrow_size * 0.8, p2[1] - uy * arrow_size * 0.8)
        self.draw_line(p1, shaft_end, color=color, width=width)

        tip = pymupdf.Point(p2[0], p2[1])
        left = pymupdf.Point(p2[0] - ux * arrow_size + nx * (arrow_size * 0.5), p2[1] - uy * arrow_size + ny * (arrow_size * 0.5))
        right = pymupdf.Point(p2[0] - ux * arrow_size - nx * (arrow_size * 0.5), p2[1] - uy * arrow_size - ny * (arrow_size * 0.5))

        shape = self.page.new_shape()
        shape.draw_polyline([tip, left, right, tip])
        shape.finish(fill=color, color=color, width=0.5)
        shape.commit()

    def draw_circle(
        self,
        center: Tuple[float, float],
        radius: float,
        fill: Optional[Tuple[float, float, float]] = None,
        stroke: Optional[Tuple[float, float, float]] = C_DARK,
        width: float = 1.0,
    ) -> None:
        shape = self.page.new_shape()
        shape.draw_circle(pymupdf.Point(center[0], center[1]), radius)
        shape.finish(fill=fill, color=stroke, width=width)
        shape.commit()

    def draw_diamond(
        self,
        center: Tuple[float, float],
        radius: float,
        fill: Optional[Tuple[float, float, float]] = None,
        stroke: Optional[Tuple[float, float, float]] = C_DARK,
        width: float = 1.0,
    ) -> None:
        cx, cy = center
        pts = [
            pymupdf.Point(cx, cy - radius),
            pymupdf.Point(cx + radius, cy),
            pymupdf.Point(cx, cy + radius),
            pymupdf.Point(cx - radius, cy),
            pymupdf.Point(cx, cy - radius),
        ]
        shape = self.page.new_shape()
        shape.draw_polyline(pts)
        shape.finish(fill=fill, color=stroke, width=width)
        shape.commit()

    def draw_square(
        self,
        center: Tuple[float, float],
        size: float,
        fill: Optional[Tuple[float, float, float]] = None,
        stroke: Optional[Tuple[float, float, float]] = C_DARK,
        width: float = 1.0,
    ) -> None:
        cx, cy = center
        half = size / 2.0
        self.draw_rect(pymupdf.Rect(cx - half, cy - half, cx + half, cy + half), fill=fill, stroke=stroke, width=width)

    def draw_card(
        self,
        rect: pymupdf.Rect,
        title: Optional[str] = None,
        subtitle: Optional[str] = None,
        fill: Tuple[float, float, float] = C_LIGHT_GRAY,
        border: Tuple[float, float, float] = C_BORDER,
        radius: float = 4.0,
        title_size: float = 10.0,
        sub_size: float = 8.5,
    ) -> None:
        self.draw_rect(rect, fill=fill, stroke=border, width=1.0, radius=radius)
        if title:
            self.draw_text(rect.x0 + 8, rect.y0 + 16, title, fontsize=title_size, bold=True, color=C_DARK)
            tw = self.text_width(title, title_size, bold=True)
            if tw > rect.width - 12:
                print(f"  [layout warning] card title overflows box: {title!r} ({tw:.0f} > {rect.width - 12:.0f})")
        if subtitle:
            self.draw_text(rect.x0 + 8, rect.y0 + 28, subtitle, fontsize=sub_size, color=C_SLATE)
            lines = subtitle.split("\n")
            for ln in lines:
                sw = self.text_width(ln, sub_size)
                if sw > rect.width - 12:
                    print(f"  [layout warning] card subtitle overflows box: {ln!r} ({sw:.0f} > {rect.width - 12:.0f})")
            last_baseline = rect.y0 + 28 + sub_size * 1.2 * (len(lines) - 1)
            if last_baseline > rect.y1 - 3:
                print(f"  [layout warning] card subtitle exceeds box height: {subtitle!r}")

    def save(self, pdf_path: Path, png_path: Path) -> None:
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pix = self.page.get_pixmap(dpi=300)
        pix.save(str(png_path))
        # Font subsetting + garbage collection + compression keeps each PDF small.
        self.doc.subset_fonts()
        self.doc.save(str(pdf_path), garbage=4, deflate=True)
        self.doc.close()


# ============================================================================
# Data Loaders (Authoritative, Verified Offline Artifacts)
# ============================================================================
def load_all_experimental_data() -> Dict[str, Any]:
    with open(PROJECT_ROOT / "data/experiments/confirmatory_1700/final_manuscript_stats_v1.json", "r", encoding="utf-8") as f:
        stats_v1 = json.load(f)

    with open(PROJECT_ROOT / "data/experiments/confirmatory_1700/manifest_1700.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    trans_recs = []
    with open(PROJECT_ROOT / "data/experiments/confirmatory_1700/transition_records_1700.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                trans_recs.append(json.loads(ln))

    conf_eval_lines = []
    with open(PROJECT_ROOT / "data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                conf_eval_lines.append(json.loads(ln))

    pilot_eval_lines = []
    with open(PROJECT_ROOT / "data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                pilot_eval_lines.append(json.loads(ln))

    # Reconciled 1,700 valid pairs
    valid_conf_by_qid = {}
    for r in conf_eval_lines:
        if r.get("is_valid_pair"):
            valid_conf_by_qid[r["query_id"]] = r
    assert len(valid_conf_by_qid) == 1700

    # Pilot 50 valid pairs
    valid_pilot_by_qid = {}
    for r in pilot_eval_lines:
        if r.get("is_valid_pair"):
            valid_pilot_by_qid[r["query_id"]] = r
    assert len(valid_pilot_by_qid) == 50

    return {
        "stats_v1": stats_v1,
        "manifest": manifest,
        "transition_records": trans_recs,
        "reconciled_conf_records": list(valid_conf_by_qid.values()),
        "reconciled_pilot_records": list(valid_pilot_by_qid.values()),
    }


# ============================================================================
# FIGURE 1: Experimental Pipeline & Evidence-Transition Taxonomy
# ============================================================================
def generate_figure_1(data: Dict[str, Any]) -> Tuple[Path, Path]:
    pdf_path = OUTPUT_DIR / "fig1_experimental_pipeline_and_taxonomy.pdf"
    png_path = OUTPUT_DIR / "fig1_experimental_pipeline_and_taxonomy.png"

    cv = PublicationCanvas(width=780, height=500)

    # Title & Subtitle
    cv.draw_text(30, 32, "Figure 1: Controlled Paired Evaluation Pipeline and Evidence-Transition Taxonomy", fontsize=13, bold=True, color=C_DARK)
    cv.draw_text(30, 48, "Strictly identical retrieval candidate pools (K = 20) with population partition by pre-reranking pool coverage and observed transitions", fontsize=9, italic=True, color=C_SLATE)

    # Panel A: Pipeline Schematic
    cv.draw_text(30, 75, "A", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 75, "Controlled Paired Generation Architecture (N = 1,700 Queries)", fontsize=10.5, bold=True, color=C_DARK)

    # Box 1: Query Input
    cv.draw_card(pymupdf.Rect(30, 90, 150, 170), title="Multi-Hop Query", subtitle="HotpotQA Dev Distractor\nN = 1,700 unique queries\nSeed = 42 (Frozen)")

    # Arrow 1 -> 2
    cv.draw_arrow((150, 130), (166, 130), color=C_SLATE, width=1.5)

    # Box 2: Candidate Pool
    cv.draw_card(pymupdf.Rect(166, 90, 306, 170), title="First-Stage Retrieval", subtitle="BM25 over Wikipedia\nFixed Candidate Pool K = 20\nSHA-256 Pool Fingerprint")

    # Fork Arrows 2 -> 3 (Upper: No-CE, Lower: CE)
    cv.draw_arrow((306, 115), (334, 110), color=C_SLATE, width=1.4)
    cv.draw_arrow((306, 145), (334, 156), color=C_NAVY, width=1.4)

    # Box 3A: No-CE Context
    cv.draw_card(pymupdf.Rect(334, 84, 516, 130), title="No-CE Baseline Branch", subtitle="Top N = 5 lexical ranks [1..5]\n(Zero cross-encoder compute)", fill=(0.95, 0.95, 0.97), border=C_SLATE, sub_size=8.0)

    # Box 3B: CE Context
    cv.draw_card(pymupdf.Rect(334, 138, 516, 186), title="Cross-Encoder (CE) Branch", subtitle="cross-encoder/ms-marco-MiniLM-L-6-v2\nFull 20 candidates scored -> Top 5", fill=(0.90, 0.94, 0.98), border=C_NAVY, sub_size=8.0)

    # Merge Arrows -> Generator
    cv.draw_arrow((516, 107), (544, 120), color=C_SLATE, width=1.4)
    cv.draw_arrow((516, 162), (544, 140), color=C_NAVY, width=1.4)

    # Box 4: Generator LLM
    cv.draw_card(pymupdf.Rect(544, 90, 672, 170), title="Generator LLM", subtitle="gemini-2.5-flash (T = 0.0)\nGreedy, max_tokens = 1024\nIdentical prompt template", sub_size=8.0)

    # Arrow -> Evaluation
    cv.draw_arrow((672, 130), (686, 130), color=C_DARK, width=1.5)

    # Box 5: Evaluation
    cv.draw_card(pymupdf.Rect(686, 90, 766, 170), title="Paired QA", subtitle="Exact Match\nToken F1\nExact McNemar\nPratt Wilcoxon", sub_size=8.0)

    # Divider line
    cv.draw_line((30, 192), (766, 192), color=C_GRID, width=1.0)

    # Panel B: Population Partition & Taxonomy
    cv.draw_text(30, 205, "B", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 205, "Population Partition: Pre-Reranking Evidence Coverage & Transition Taxonomy", fontsize=10.5, bold=True, color=C_DARK)

    # Level 1: Root Total Sample
    cv.draw_card(pymupdf.Rect(270, 220, 510, 258), title="Confirmatory Sample: N = 1,700", subtitle="3,400 paired branch generations (100% complete)", fill=(0.96, 0.96, 0.98), border=C_DARK)

    # Branching lines from Root to Level 2
    cv.draw_line((390, 258), (390, 275), color=C_DARK, width=1.2)
    cv.draw_line((225, 275), (595, 275), color=C_DARK, width=1.2)
    cv.draw_arrow((225, 275), (225, 288), color=C_NAVY, width=1.2)
    cv.draw_arrow((595, 275), (595, 288), color=C_SLATE, width=1.2)

    # Level 2A: Complete Pool
    cv.draw_card(
        pymupdf.Rect(90, 288, 360, 332),
        title="Complete Evidence Pool: n = 1,111 (65.35%)",
        subtitle="Both required gold documents present in BM25 top 20 pool",
        fill=(0.90, 0.95, 0.99),
        border=C_NAVY,
    )

    # Level 2B: Incomplete Pool
    cv.draw_card(
        pymupdf.Rect(440, 288, 750, 332),
        title="Incomplete Evidence Pool: n = 589 (34.65%)",
        subtitle=">= 1 required gold document missing from top 20 candidate pool",
        fill=(0.96, 0.96, 0.96),
        border=C_SLATE,
    )

    # Branching lines from Complete Pool into 4 transition categories
    cv.draw_line((225, 332), (225, 350), color=C_NAVY, width=1.2)
    cv.draw_line((75, 350), (375, 350), color=C_NAVY, width=1.2)
    t_xs = [75, 175, 275, 375]
    for tx in t_xs:
        cv.draw_arrow((tx, 350), (tx, 362), color=C_NAVY, width=1.1)

    # Transition Categories under Complete Pool (4 equal-width boxes, 100 pt pitch)
    # 1. PROMOTED
    cv.draw_card(
        pymupdf.Rect(30, 362, 120, 435),
        title="PROMOTED",
        subtitle="n = 380 (22.4%)\nMissing gold\npromoted from\nranks 6-20 to top 5",
        fill=(0.88, 0.96, 0.92),
        border=C_GREEN,
    )
    # 2. ALREADY_SATURATED
    cv.draw_card(
        pymupdf.Rect(130, 362, 220, 435),
        title="SATURATED",
        subtitle="n = 566 (33.3%)\nAll gold already\nin BM25 top 5;\nCE retains all",
        fill=(0.92, 0.95, 0.99),
        border=C_NAVY,
    )
    # 3. UNRECOVERED
    cv.draw_card(
        pymupdf.Rect(230, 362, 320, 435),
        title="UNRECOVERED",
        subtitle="n = 131 (7.7%)\nGold in pool,\nbut CE failed\nto promote all",
        fill=(0.98, 0.95, 0.90),
        border=C_AMBER,
        title_size=9.0,
    )
    # 4. DEMOTED
    cv.draw_card(
        pymupdf.Rect(330, 362, 420, 435),
        title="DEMOTED",
        subtitle="n = 34 (2.0%)\nGold in BM25\ntop 5 displaced\nout by CE",
        fill=(0.98, 0.90, 0.90),
        border=C_RED,
    )

    # Level 2B transition mapping: INCOMPLETE_POOL category
    cv.draw_line((595, 332), (595, 362), color=C_SLATE, width=1.2)
    cv.draw_arrow((595, 350), (595, 362), color=C_SLATE, width=1.2)
    cv.draw_card(
        pymupdf.Rect(440, 362, 750, 435),
        title="INCOMPLETE_POOL Transition Stratum",
        subtitle="n = 589 (34.65% of benchmark)\nFirst-stage retrieval starvation ceiling:\nDownstream reranking cannot synthesize missing facts",
        fill=(0.95, 0.95, 0.95),
        border=C_SLATE,
    )

    # Verification Arithmetic Strip & Note
    cv.draw_rect(pymupdf.Rect(30, 450, 766, 485), fill=(0.97, 0.98, 0.99), stroke=C_BORDER, radius=3.0)
    cv.draw_text(40, 465, "Partition Arithmetic: 380 (PROMOTED) + 566 (ALREADY_SATURATED) + 131 (UNRECOVERED) + 34 (DEMOTED) = 1,111 (Complete Pool); 1,111 + 589 = 1,700 Total", fontsize=8.5, bold=True, color=C_DARK)
    cv.draw_text(40, 477, "Methodological Note: Post-reranking transition categories are observational decompositions conditional on document movement, not independently randomized arms.", fontsize=8.0, italic=True, color=C_SLATE)

    cv.save(pdf_path, png_path)
    return pdf_path, png_path


# ============================================================================
# FIGURE 2: Overall Paired Performance (N = 1,700)
# ============================================================================
def generate_figure_2(data: Dict[str, Any]) -> Tuple[Path, Path]:
    pdf_path = OUTPUT_DIR / "fig2_overall_paired_performance.pdf"
    png_path = OUTPUT_DIR / "fig2_overall_paired_performance.png"

    stats = data["stats_v1"]["primary_paired_comparison"]

    cv = PublicationCanvas(width=760, height=440)

    # Title
    cv.draw_text(30, 32, "Figure 2: Overall Paired Generation Performance (N = 1,700 Multi-Hop Queries)", fontsize=13, bold=True, color=C_DARK)
    cv.draw_text(30, 48, "Greedy decoding (temperature 0.0, 1024-token budget) using gemini-2.5-flash (harness ID: gemini-3.8-flash); within-query paired comparisons", fontsize=9, italic=True, color=C_SLATE)

    # Panel A: Absolute Benchmark Accuracy
    cv.draw_text(30, 75, "A", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 75, "Absolute Accuracy: No-CE vs. Cross-Encoder Reranking", fontsize=10.5, bold=True, color=C_DARK)

    # Plot area for Panel A
    plot_a = pymupdf.Rect(50, 95, 340, 340)
    cv.draw_rect(plot_a, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Gridlines & Y-ticks (0% to 60%)
    for pct in [0, 10, 20, 30, 40, 50, 60]:
        y = plot_a.y1 - (pct / 60.0) * (plot_a.height - 30)
        cv.draw_line((plot_a.x0, y), (plot_a.x1, y), color=C_GRID, width=0.8)
        cv.draw_text(plot_a.x0 - 8, y + 3, f"{pct}%", fontsize=8.5, color=C_SLATE, align="right")
    cv.draw_text(plot_a.x0 - 28, (plot_a.y0 + plot_a.y1) / 2.0, "Score (%)", fontsize=9.5, bold=True, color=C_DARK, align="center")

    # Bar positions
    # Group 1: Exact Match (No-CE = 32.00%, CE = 40.12%)
    # Group 2: Token F1 (No-CE = 40.94%, CE = 51.46%)
    bar_w = 40.0
    group_centers = [120.0, 260.0]

    # Group 1 Bars
    y_zero = plot_a.y1
    h_em_no = (stats["no_ce_em_pct"] / 60.0) * (plot_a.height - 30)
    h_em_ce = (stats["ce_em_pct"] / 60.0) * (plot_a.height - 30)

    x1_no = group_centers[0] - bar_w - 3
    x1_ce = group_centers[0] + 3
    cv.draw_rect(pymupdf.Rect(x1_no, y_zero - h_em_no, x1_no + bar_w, y_zero), fill=C_SLATE, stroke=C_DARK, width=1.0)
    cv.draw_rect(pymupdf.Rect(x1_ce, y_zero - h_em_ce, x1_ce + bar_w, y_zero), fill=C_NAVY, stroke=C_DARK, width=1.0)

    cv.draw_text(x1_no + bar_w / 2.0, y_zero - h_em_no - 5, f"{stats['no_ce_em_pct']:.1f}%", fontsize=8.5, bold=True, color=C_SLATE, align="center")
    cv.draw_text(x1_ce + bar_w / 2.0, y_zero - h_em_ce - 5, f"{stats['ce_em_pct']:.1f}%", fontsize=8.5, bold=True, color=C_NAVY, align="center")

    # Group 2 Bars
    h_f1_no = (stats["no_ce_f1_pct"] / 60.0) * (plot_a.height - 30)
    h_f1_ce = (stats["ce_f1_pct"] / 60.0) * (plot_a.height - 30)

    x2_no = group_centers[1] - bar_w - 3
    x2_ce = group_centers[1] + 3
    cv.draw_rect(pymupdf.Rect(x2_no, y_zero - h_f1_no, x2_no + bar_w, y_zero), fill=C_SLATE, stroke=C_DARK, width=1.0)
    cv.draw_rect(pymupdf.Rect(x2_ce, y_zero - h_f1_ce, x2_ce + bar_w, y_zero), fill=C_NAVY, stroke=C_DARK, width=1.0)

    cv.draw_text(x2_no + bar_w / 2.0, y_zero - h_f1_no - 5, f"{stats['no_ce_f1_pct']:.1f}%", fontsize=8.5, bold=True, color=C_SLATE, align="center")
    cv.draw_text(x2_ce + bar_w / 2.0, y_zero - h_f1_ce - 5, f"{stats['ce_f1_pct']:.1f}%", fontsize=8.5, bold=True, color=C_NAVY, align="center")

    # Group labels
    cv.draw_text(group_centers[0], plot_a.y1 + 16, "Exact Match (EM)", fontsize=10, bold=True, color=C_DARK, align="center")
    cv.draw_text(group_centers[0], plot_a.y1 + 28, f"+8.12 pp (p = 3.5e-20)", fontsize=8.5, color=C_NAVY, align="center")

    cv.draw_text(group_centers[1], plot_a.y1 + 16, "Token F1 Score", fontsize=10, bold=True, color=C_DARK, align="center")
    cv.draw_text(group_centers[1], plot_a.y1 + 28, f"+10.52 pp (p = 4.3e-29)", fontsize=8.5, color=C_NAVY, align="center")

    # Legend for Panel A
    leg_x, leg_y = plot_a.x0 + 10, plot_a.y0 + 10
    cv.draw_rect(pymupdf.Rect(leg_x, leg_y, leg_x + 130, leg_y + 40), fill=(1, 1, 1), stroke=C_BORDER, radius=3.0)
    cv.draw_rect(pymupdf.Rect(leg_x + 8, leg_y + 8, leg_x + 20, leg_y + 18), fill=C_SLATE, stroke=C_DARK)
    cv.draw_text(leg_x + 26, leg_y + 16, "No-CE (BM25 Top-5)", fontsize=8.5, color=C_DARK)
    cv.draw_rect(pymupdf.Rect(leg_x + 8, leg_y + 24, leg_x + 20, leg_y + 34), fill=C_NAVY, stroke=C_DARK)
    cv.draw_text(leg_x + 26, leg_y + 32, "Cross-Encoder (CE)", fontsize=8.5, color=C_DARK)

    # Panel B: Paired Effect Sizes & Win/Loss Breakdown
    cv.draw_text(410, 75, "B", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(425, 75, "Paired Treatment Effects & Discordant Outcome Breakdown", fontsize=10.5, bold=True, color=C_DARK)

    # Card 1: Paired Effect Estimates with 95% Bootstrap CIs
    card_b1 = pymupdf.Rect(410, 95, 730, 220)
    cv.draw_rect(card_b1, fill=C_WHITE, stroke=C_BORDER, width=1.0)
    cv.draw_text(card_b1.x0 + 12, card_b1.y0 + 18, "Paired Mean Difference (CE - No-CE) with 95% Bootstrap CIs", fontsize=9.5, bold=True, color=C_DARK)

    # Scale for Forest line: from 0 to +14 pp
    f_x0, f_x1 = card_b1.x0 + 118, card_b1.x1 - 22
    for tick_val in [0, 4, 8, 12, 16]:
        tx = f_x0 + (tick_val / 16.0) * (f_x1 - f_x0)
        cv.draw_line((tx, card_b1.y0 + 35), (tx, card_b1.y1 - 15), color=C_GRID, width=0.8)
        cv.draw_text(tx, card_b1.y1 - 4, f"+{tick_val}" if tick_val > 0 else "0", fontsize=8.0, color=C_SLATE, align="center")
    cv.draw_text((f_x0 + f_x1) / 2.0, card_b1.y1 + 8, "Paired delta (percentage points)", fontsize=8.0, italic=True, color=C_SLATE, align="center")

    # Zero line
    cv.draw_line((f_x0, card_b1.y0 + 30), (f_x0, card_b1.y1 - 15), color=C_SLATE, width=1.2, dashes="[2 2] 0")

    # EM Effect row
    y_em = card_b1.y0 + 55
    cv.draw_text(card_b1.x0 + 12, y_em + 3, "Delta EM", fontsize=9.5, bold=True, color=C_DARK)
    ci_em_l = f_x0 + (stats["ci_delta_em_95_pp"][0] / 16.0) * (f_x1 - f_x0)
    ci_em_u = f_x0 + (stats["ci_delta_em_95_pp"][1] / 16.0) * (f_x1 - f_x0)
    pt_em = f_x0 + (stats["delta_em_pp"] / 16.0) * (f_x1 - f_x0)
    cv.draw_line((ci_em_l, y_em), (ci_em_u, y_em), color=C_NAVY, width=2.0)
    cv.draw_line((ci_em_l, y_em - 5), (ci_em_l, y_em + 5), color=C_NAVY, width=1.5)
    cv.draw_line((ci_em_u, y_em - 5), (ci_em_u, y_em + 5), color=C_NAVY, width=1.5)
    cv.draw_circle((pt_em, y_em), radius=4.5, fill=C_NAVY, stroke=C_DARK)
    cv.draw_text(card_b1.x0 + 12, y_em + 14, f"+8.12 pp [{stats['ci_delta_em_95_pp'][0]:.2f}, {stats['ci_delta_em_95_pp'][1]:.2f}]", fontsize=8.0, bold=True, color=C_NAVY)

    # F1 Effect row
    y_f1 = card_b1.y0 + 90
    cv.draw_text(card_b1.x0 + 12, y_f1 + 3, "Delta Token F1", fontsize=9.5, bold=True, color=C_DARK)
    ci_f1_l = f_x0 + (stats["ci_delta_f1_95_pp"][0] / 16.0) * (f_x1 - f_x0)
    ci_f1_u = f_x0 + (stats["ci_delta_f1_95_pp"][1] / 16.0) * (f_x1 - f_x0)
    pt_f1 = f_x0 + (stats["delta_f1_pp"] / 16.0) * (f_x1 - f_x0)
    cv.draw_line((ci_f1_l, y_f1), (ci_f1_u, y_f1), color=C_GREEN, width=2.0)
    cv.draw_line((ci_f1_l, y_f1 - 5), (ci_f1_l, y_f1 + 5), color=C_GREEN, width=1.5)
    cv.draw_line((ci_f1_u, y_f1 - 5), (ci_f1_u, y_f1 + 5), color=C_GREEN, width=1.5)
    cv.draw_diamond((pt_f1, y_f1), radius=5.0, fill=C_GREEN, stroke=C_DARK)
    cv.draw_text(card_b1.x0 + 12, y_f1 + 14, f"+10.52 pp [{stats['ci_delta_f1_95_pp'][0]:.2f}, {stats['ci_delta_f1_95_pp'][1]:.2f}]", fontsize=8.0, bold=True, color=C_GREEN)

    # Card 2: Paired Win / Loss / Tie Outcome Breakdown
    card_b2 = pymupdf.Rect(410, 238, 730, 412)
    cv.draw_rect(card_b2, fill=C_WHITE, stroke=C_BORDER, width=1.0)
    cv.draw_text(card_b2.x0 + 12, card_b2.y0 + 18, "Paired Query Outcome Breakdown (N = 1,700)", fontsize=9.5, bold=True, color=C_DARK)

    # Exact Match Stacked Bar
    em_y = card_b2.y0 + 40
    cv.draw_text(card_b2.x0 + 12, em_y + 12, "EM Discordant", fontsize=9.0, bold=True, color=C_DARK)
    sb_w = card_b2.width - 150
    sb_x0 = card_b2.x0 + 130
    w_ce_em = (stats["b_ce_em_wins"] / 1700.0) * sb_w
    w_no_em = (stats["c_no_ce_em_wins"] / 1700.0) * sb_w
    w_tie_em = (stats["em_ties"] / 1700.0) * sb_w

    cv.draw_rect(pymupdf.Rect(sb_x0, em_y, sb_x0 + w_ce_em, em_y + 20), fill=C_GREEN, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(sb_x0 + w_ce_em, em_y, sb_x0 + w_ce_em + w_no_em, em_y + 20), fill=C_RED, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(sb_x0 + w_ce_em + w_no_em, em_y, sb_x0 + sb_w, em_y + 20), fill=C_LIGHT_GRAY, stroke=C_BORDER)

    cv.draw_text(sb_x0, em_y - 4, f"187 CE Wins ({stats['b_ce_em_wins']/17:.1f}%)", fontsize=8.0, bold=True, color=C_GREEN)
    cv.draw_text(sb_x0, em_y + 31, f"{stats['c_no_ce_em_wins']} Losses ({stats['c_no_ce_em_wins']/17:.1f}%)", fontsize=8.0, bold=True, color=C_RED)
    cv.draw_text(sb_x0 + w_ce_em + w_no_em + w_tie_em / 2.0, em_y + 14, f"1,464 Concordant Ties (86.1%)", fontsize=8.0, color=C_SLATE, align="center")
    cv.draw_text(card_b2.x0 + 12, em_y + 25, "Ratio: 3.82 : 1", fontsize=8.0, italic=True, color=C_GREEN)

    # Token F1 Stacked Bar
    f1_y = card_b2.y0 + 98
    cv.draw_text(card_b2.x0 + 12, f1_y + 12, "Token F1 Wins", fontsize=9.0, bold=True, color=C_DARK)
    w_ce_f1 = (stats["f1_ce_wins"] / 1700.0) * sb_w
    w_no_f1 = (stats["f1_ce_losses"] / 1700.0) * sb_w
    w_tie_f1 = (stats["f1_ties"] / 1700.0) * sb_w

    cv.draw_rect(pymupdf.Rect(sb_x0, f1_y, sb_x0 + w_ce_f1, f1_y + 20), fill=C_GREEN, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(sb_x0 + w_ce_f1, f1_y, sb_x0 + w_ce_f1 + w_no_f1, f1_y + 20), fill=C_RED, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(sb_x0 + w_ce_f1 + w_no_f1, f1_y, sb_x0 + sb_w, f1_y + 20), fill=C_LIGHT_GRAY, stroke=C_BORDER)

    cv.draw_text(sb_x0, f1_y - 4, f"283 CE Wins ({stats['f1_ce_wins']/17:.1f}%)", fontsize=8.0, bold=True, color=C_GREEN)
    cv.draw_text(sb_x0, f1_y + 31, f"{stats['f1_ce_losses']} Losses ({stats['f1_ce_losses']/17:.1f}%)", fontsize=8.0, bold=True, color=C_RED)
    cv.draw_text(sb_x0 + w_ce_f1 + w_no_f1 + w_tie_f1 / 2.0, f1_y + 14, f"1,342 Ties (78.9%)", fontsize=8.0, color=C_SLATE, align="center")
    cv.draw_text(card_b2.x0 + 12, f1_y + 25, "Ratio: 3.77 : 1", fontsize=8.0, italic=True, color=C_GREEN)

    # Note
    cv.draw_text(card_b2.x0 + 12, card_b2.y1 - 21, "Win/Loss ratios (3.8:1) demonstrate consistent asymmetric", fontsize=8.0, italic=True, color=C_SLATE)
    cv.draw_text(card_b2.x0 + 12, card_b2.y1 - 10, "benefit across the benchmark.", fontsize=8.0, italic=True, color=C_SLATE)

    # Bottom Caption Note
    cv.draw_text(30, 430, "Note: Values derived from 1,700 reconciled valid pairs. Error bars represent 95% paired percentile bootstrap confidence intervals (B = 2,000, seed = 42).", fontsize=8.0, italic=True, color=C_SLATE)

    cv.save(pdf_path, png_path)
    return pdf_path, png_path


# ============================================================================
# FIGURE 3: Pre-Reranking Evidence Coverage & Granular Fractions
# ============================================================================
def generate_figure_3(data: Dict[str, Any]) -> Tuple[Path, Path]:
    pdf_path = OUTPUT_DIR / "fig3_coverage_completeness_and_fractions.pdf"
    png_path = OUTPUT_DIR / "fig3_coverage_completeness_and_fractions.png"

    sec2 = data["stats_v1"]["secondary_analyses"]["table2_evidence_coverage"]

    cv = PublicationCanvas(width=780, height=460)

    # Title
    cv.draw_text(30, 32, "Figure 3: Downstream Effect by Pre-Reranking Candidate Pool Evidence Coverage", fontsize=13, bold=True, color=C_DARK)
    cv.draw_text(30, 48, "Cross-encoder downstream accuracy gains are strictly gated by whether the first-stage pool captured required evidence", fontsize=9, italic=True, color=C_SLATE)

    # Panel A: Parent Coverage Partition
    cv.draw_text(30, 75, "A", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 75, "Binary Pre-Reranking Pool Completeness Partition (N = 1,700)", fontsize=10.5, bold=True, color=C_DARK)

    box_a = pymupdf.Rect(30, 95, 360, 410)
    cv.draw_rect(box_a, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Sub-panel A: Complete vs Incomplete Pool
    # Forest Plot X range: -4 to +22 pp
    x_min, x_max = -4.0, 22.0
    scale_a = lambda val: box_a.x0 + 150 + ((val - x_min) / (x_max - x_min)) * (box_a.width - 165)

    # Gridlines
    for t_val in [-4, 0, 5, 10, 15, 20]:
        gx = scale_a(t_val)
        cv.draw_line((gx, box_a.y0 + 25), (gx, box_a.y1 - 35), color=C_GRID, width=0.8)
        cv.draw_text(gx, box_a.y1 - 22, f"{t_val:+} pp" if t_val != 0 else "0", fontsize=8.0, color=C_SLATE, align="center")

    cv.draw_line((scale_a(0), box_a.y0 + 20), (scale_a(0), box_a.y1 - 35), color=C_SLATE, width=1.2, dashes="[2 2] 0")

    # Complete Evidence Pool (n=1111)
    cp = sec2["Complete Evidence Pool"]
    y_cp = box_a.y0 + 60
    cv.draw_text(box_a.x0 + 12, y_cp - 12, "Complete Pool (n = 1,111)", fontsize=9.5, bold=True, color=C_NAVY)
    cv.draw_text(box_a.x0 + 12, y_cp + 2, "All gold docs in BM25 top-20", fontsize=8.0, color=C_SLATE)

    # EM (Complete)
    y_cp_em = y_cp + 22
    cv.draw_text(box_a.x0 + 25, y_cp_em + 3, "Delta EM", fontsize=8.5, color=C_DARK)
    l_x, u_x = scale_a(cp["ci_delta_em_95_pp"][0]), scale_a(cp["ci_delta_em_95_pp"][1])
    p_x = scale_a(cp["delta_em_pp"])
    cv.draw_line((l_x, y_cp_em), (u_x, y_cp_em), color=C_NAVY, width=2.0)
    cv.draw_circle((p_x, y_cp_em), radius=4.0, fill=C_NAVY, stroke=C_DARK)
    cv.draw_text(p_x, y_cp_em - 6, f"+{cp['delta_em_pp']:.2f}", fontsize=8.0, bold=True, color=C_NAVY, align="center")

    # F1 (Complete)
    y_cp_f1 = y_cp + 42
    cv.draw_text(box_a.x0 + 25, y_cp_f1 + 3, "Delta F1", fontsize=8.5, color=C_DARK)
    l_x, u_x = scale_a(cp["ci_delta_f1_95_pp"][0]), scale_a(cp["ci_delta_f1_95_pp"][1])
    p_x = scale_a(cp["delta_f1_pp"])
    cv.draw_line((l_x, y_cp_f1), (u_x, y_cp_f1), color=C_GREEN, width=2.0)
    cv.draw_diamond((p_x, y_cp_f1), radius=4.5, fill=C_GREEN, stroke=C_DARK)
    cv.draw_text(p_x, y_cp_f1 - 6, f"+{cp['delta_f1_pp']:.2f}", fontsize=8.0, bold=True, color=C_GREEN, align="center")

    # Incomplete Evidence Pool (n=589)
    ip = sec2["Incomplete Evidence Pool"]
    y_ip = box_a.y0 + 170
    cv.draw_text(box_a.x0 + 12, y_ip - 12, "Incomplete Pool (n = 589)", fontsize=9.5, bold=True, color=C_RED)
    cv.draw_text(box_a.x0 + 12, y_ip + 2, ">= 1 gold doc missing from pool", fontsize=8.0, color=C_SLATE)

    # EM (Incomplete)
    y_ip_em = y_ip + 22
    cv.draw_text(box_a.x0 + 25, y_ip_em + 3, "Delta EM", fontsize=8.5, color=C_DARK)
    l_x, u_x = scale_a(ip["ci_delta_em_95_pp"][0]), scale_a(ip["ci_delta_em_95_pp"][1])
    p_x = scale_a(ip["delta_em_pp"])
    cv.draw_line((l_x, y_ip_em), (u_x, y_ip_em), color=C_NAVY, width=2.0)
    cv.draw_circle((p_x, y_ip_em), radius=4.0, fill=C_NAVY, stroke=C_DARK)
    cv.draw_text(p_x, y_ip_em - 6, f"+{ip['delta_em_pp']:.2f}", fontsize=8.0, bold=True, color=C_NAVY, align="center")

    # F1 (Incomplete)
    y_ip_f1 = y_ip + 42
    cv.draw_text(box_a.x0 + 25, y_ip_f1 + 3, "Delta F1", fontsize=8.5, color=C_DARK)
    l_x, u_x = scale_a(ip["ci_delta_f1_95_pp"][0]), scale_a(ip["ci_delta_f1_95_pp"][1])
    p_x = scale_a(ip["delta_f1_pp"])
    cv.draw_line((l_x, y_ip_f1), (u_x, y_ip_f1), color=C_GREEN, width=2.0)
    cv.draw_diamond((p_x, y_ip_f1), radius=4.5, fill=C_GREEN, stroke=C_DARK)
    cv.draw_text(p_x, y_ip_f1 - 6, f"+{ip['delta_f1_pp']:.2f}", fontsize=8.0, bold=True, color=C_GREEN, align="center")

    # Statistical takeaway box
    takeaway_rect = pymupdf.Rect(box_a.x0 + 10, box_a.y0 + 260, box_a.x1 - 10, box_a.y1 - 10)
    cv.draw_rect(takeaway_rect, fill=(0.96, 0.97, 0.99), stroke=C_BORDER, radius=3.0)
    cv.draw_text(takeaway_rect.x0 + 8, takeaway_rect.y0 + 16, "Key Finding: Retrieval Ceiling Invariance", fontsize=9.0, bold=True, color=C_DARK)
    cv.draw_text(takeaway_rect.x0 + 8, takeaway_rect.y0 + 28, "- Complete: +12.06 pp EM (p = 2.7e-20; 97.1% of net wins)", fontsize=8.0, color=C_NAVY)
    cv.draw_text(takeaway_rect.x0 + 8, takeaway_rect.y0 + 40, "- Incomplete: +0.68 pp EM (95% CI [-0.51, +1.87], p = 0.42)", fontsize=8.0, color=C_SLATE)

    # Panel B: Granular Coverage Fractions
    cv.draw_text(400, 75, "B", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(415, 75, "Granular Coverage Fractions (Secondary Pre-Reranking Strata)", fontsize=10.5, bold=True, color=C_DARK)

    box_b = pymupdf.Rect(400, 95, 755, 410)
    cv.draw_rect(box_b, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Granular fractions scale: -5 to +25 pp; value text lives in a dedicated right margin column
    gx_min, gx_max = -5.0, 25.0
    plot_x0, plot_x1 = box_b.x0 + 100, box_b.x0 + 262
    scale_b = lambda val: plot_x0 + ((val - gx_min) / (gx_max - gx_min)) * (plot_x1 - plot_x0)
    margin_x0 = scale_b(25.0) + 14  # text column starts strictly right of the +25 pp bound

    for gt in [-5, 0, 5, 10, 15, 20, 25]:
        bx = scale_b(gt)
        cv.draw_line((bx, box_b.y0 + 25), (bx, box_b.y1 - 35), color=C_GRID, width=0.8)
        cv.draw_text(bx, box_b.y1 - 22, f"{gt:+}" if gt != 0 else "0", fontsize=8.0, color=C_SLATE, align="center")
    cv.draw_text((plot_x0 + plot_x1) / 2.0, box_b.y1 - 9, "Paired delta (percentage points)", fontsize=8.0, italic=True, color=C_SLATE, align="center")
    cv.draw_line((margin_x0 - 7, box_b.y0 + 25), (margin_x0 - 7, box_b.y1 - 35), color=C_BORDER, width=0.8)
    cv.draw_text(box_b.x1 - 8, box_b.y0 + 18, "Estimate", fontsize=8.0, bold=True, color=C_DARK, align="right")

    cv.draw_line((scale_b(0), box_b.y0 + 20), (scale_b(0), box_b.y1 - 35), color=C_SLATE, width=1.2, dashes="[2 2] 0")

    # Legend for Panel B
    cv.draw_circle((box_b.x0 + 105, box_b.y0 + 15), radius=3.5, fill=C_NAVY, stroke=C_DARK)
    cv.draw_text(box_b.x0 + 115, box_b.y0 + 18, "Delta EM", fontsize=8.0, bold=True, color=C_NAVY)
    cv.draw_diamond((box_b.x0 + 170, box_b.y0 + 15), radius=4.0, fill=C_GREEN, stroke=C_DARK)
    cv.draw_text(box_b.x0 + 180, box_b.y0 + 18, "Delta Token F1", fontsize=8.0, bold=True, color=C_GREEN)

    # Granular Rows
    strata_order = [
        ("Coverage 2/2", "2/2 (n = 733)", True),
        ("Coverage 3/3", "3/3 (n = 271)", True),
        ("Coverage 4/4", "4/4 (n = 88)", True),
        ("Coverage 1/2", "1/2 (n = 401)", False),
        ("Coverage 2/3", "2/3 (n = 80)", False),
    ]

    for idx, (st_key, label, is_complete) in enumerate(strata_order):
        row = sec2[st_key]
        ry = box_b.y0 + 45 + idx * 48

        # Alternating background band
        if idx % 2 == 1:
            cv.draw_rect(pymupdf.Rect(box_b.x0 + 2, ry - 14, box_b.x1 - 2, ry + 28), fill=(0.98, 0.98, 0.99), stroke=None)

        cv.draw_text(box_b.x0 + 10, ry + 2, label, fontsize=9.0, bold=True, color=C_NAVY if is_complete else C_SLATE)
        cv.draw_text(box_b.x0 + 10, ry + 14, "Complete" if is_complete else "Starved", fontsize=7.5, italic=True, color=C_GREEN if is_complete else C_RED)

        # EM
        y_m = ry - 3
        el, eu = scale_b(row["ci_delta_em_95_pp"][0]), scale_b(row["ci_delta_em_95_pp"][1])
        ep = scale_b(row["delta_em_pp"])
        cv.draw_line((el, y_m), (eu, y_m), color=C_NAVY, width=1.8)
        cv.draw_circle((ep, y_m), radius=3.5, fill=C_NAVY, stroke=C_DARK)

        # F1
        y_f = ry + 11
        fl, fu = scale_b(row["ci_delta_f1_95_pp"][0]), scale_b(row["ci_delta_f1_95_pp"][1])
        fp = scale_b(row["delta_f1_pp"])
        cv.draw_line((fl, y_f), (fu, y_f), color=C_GREEN, width=1.8)
        cv.draw_diamond((fp, y_f), radius=4.0, fill=C_GREEN, stroke=C_DARK)

        # Value label
        cv.draw_text(box_b.x1 - 8, y_m + 3, f"EM: {row['delta_em_pp']:+.1f} pp", fontsize=7.5, color=C_NAVY, align="right")
        cv.draw_text(box_b.x1 - 8, y_f + 3, f"F1: {row['delta_f1_pp']:+.1f} pp", fontsize=7.5, color=C_GREEN, align="right")

    # Bottom caption note
    cv.draw_text(30, 442, "Note: Complete evidence fractions (2/2, 3/3) yield large positive gains (+9.9 to +13.6 pp EM); starved pools (1/2, 2/3) show zero or negligible gains.", fontsize=8.0, italic=True, color=C_SLATE)

    cv.save(pdf_path, png_path)
    return pdf_path, png_path


# ============================================================================
# FIGURE 4: Transition Decomposition & Context Change (Forest Plot)
# ============================================================================
def generate_figure_4(data: Dict[str, Any]) -> Tuple[Path, Path]:
    pdf_path = OUTPUT_DIR / "fig4_transition_and_context_forest_plot.pdf"
    png_path = OUTPUT_DIR / "fig4_transition_and_context_forest_plot.png"

    sec3 = data["stats_v1"]["secondary_analyses"]["table3_transition_categories"]
    sec5 = data["stats_v1"]["secondary_analyses"]["table5_context_change"]

    cv = PublicationCanvas(width=800, height=520)

    # Title
    cv.draw_text(30, 30, "Figure 4: Post-Reranking Evidence Transition & Context-Change Forest Plot", fontsize=13, bold=True, color=C_DARK)
    cv.draw_text(30, 45, "Empirical decomposition of downstream effects across observed document movements and context alterations (N = 1,700)", fontsize=9, italic=True, color=C_SLATE)

    # Panel A: Transition Categories
    cv.draw_text(30, 70, "A", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 70, "Evidence Transition Categories (Decomposition of Complete vs. Incomplete Pools)", fontsize=10.5, bold=True, color=C_DARK)

    box_a = pymupdf.Rect(30, 85, 770, 290)
    cv.draw_rect(box_a, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # X scale: -75 pp to +65 pp
    x_min, x_max = -75.0, 65.0
    scale_a = lambda v: box_a.x0 + 170 + ((v - x_min) / (x_max - x_min)) * (box_a.width - 330)

    # Gridlines
    for tv in [-60, -40, -20, 0, 20, 40, 60]:
        gx = scale_a(tv)
        cv.draw_line((gx, box_a.y0 + 20), (gx, box_a.y1 - 25), color=C_GRID, width=0.8)
        cv.draw_text(gx, box_a.y1 - 12, f"{tv:+} pp" if tv != 0 else "0", fontsize=8.0, color=C_SLATE, align="center")

    cv.draw_line((scale_a(0), box_a.y0 + 15), (scale_a(0), box_a.y1 - 25), color=C_SLATE, width=1.2, dashes="[2 2] 0")

    # Legend inside Panel A
    cv.draw_circle((box_a.x0 + 175, box_a.y0 + 12), radius=3.5, fill=C_NAVY, stroke=C_DARK)
    cv.draw_text(box_a.x0 + 185, box_a.y0 + 15, "Delta EM with 95% CI", fontsize=8.0, bold=True, color=C_NAVY)
    cv.draw_diamond((box_a.x0 + 300, box_a.y0 + 12), radius=4.0, fill=C_GREEN, stroke=C_DARK)
    cv.draw_text(box_a.x0 + 310, box_a.y0 + 15, "Delta Token F1 with 95% CI", fontsize=8.0, bold=True, color=C_GREEN)

    t3_order = [
        ("PROMOTED", "PROMOTED (n = 380, 22.4%)", C_GREEN),
        ("UNRECOVERED", "UNRECOVERED (n = 131, 7.7%)", C_AMBER),
        ("INCOMPLETE_POOL", "INCOMPLETE_POOL (n = 589, 34.6%)", C_SLATE),
        ("ALREADY_SATURATED", "ALREADY_SATURATED (n = 566, 33.3%)", C_NAVY),
        ("DEMOTED", "DEMOTED (n = 34, 2.0%)", C_RED),
    ]

    for idx, (cat_key, cat_label, cat_color) in enumerate(t3_order):
        row = sec3[cat_key]
        ry = box_a.y0 + 36 + idx * 32

        # Background zebra
        if idx % 2 == 1:
            cv.draw_rect(pymupdf.Rect(box_a.x0 + 2, ry - 10, box_a.x1 - 2, ry + 20), fill=(0.98, 0.98, 0.99), stroke=None)

        cv.draw_text(box_a.x0 + 10, ry + 4, cat_label, fontsize=8.5, bold=True, color=cat_color)

        # EM
        y_em = ry - 1
        l_em, u_em = scale_a(row["ci_delta_em_95_pp"][0]), scale_a(row["ci_delta_em_95_pp"][1])
        p_em = scale_a(row["delta_em_pp"])
        cv.draw_line((l_em, y_em), (u_em, y_em), color=C_NAVY, width=1.8)
        cv.draw_circle((p_em, y_em), radius=3.5, fill=C_NAVY, stroke=C_DARK)

        # F1
        y_f1 = ry + 9
        l_f1, u_f1 = scale_a(row["ci_delta_f1_95_pp"][0]), scale_a(row["ci_delta_f1_95_pp"][1])
        p_f1 = scale_a(row["delta_f1_pp"])
        cv.draw_line((l_f1, y_f1), (u_f1, y_f1), color=C_GREEN, width=1.8)
        cv.draw_diamond((p_f1, y_f1), radius=4.0, fill=C_GREEN, stroke=C_DARK)

        # Numbers on right
        cv.draw_text(box_a.x1 - 10, y_em + 3, f"EM: {row['delta_em_pp']:+.2f} pp [{row['ci_delta_em_95_pp'][0]:+.1f}, {row['ci_delta_em_95_pp'][1]:+.1f}]", fontsize=7.5, color=C_NAVY, align="right")
        cv.draw_text(box_a.x1 - 10, y_f1 + 3, f"F1: {row['delta_f1_pp']:+.2f} pp [{row['ci_delta_f1_95_pp'][0]:+.1f}, {row['ci_delta_f1_95_pp'][1]:+.1f}]", fontsize=7.5, color=C_GREEN, align="right")

    # Panel B: Context-Change Categories
    cv.draw_text(30, 310, "B", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 310, "Context-Change Dynamics: Set Replacement vs. Order Permutation", fontsize=10.5, bold=True, color=C_DARK)

    box_b = pymupdf.Rect(30, 325, 770, 480)
    cv.draw_rect(box_b, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Scale for Panel B: -8 to +16 pp
    bx_min, bx_max = -8.0, 16.0
    scale_b = lambda v: box_b.x0 + 170 + ((v - bx_min) / (bx_max - bx_min)) * (box_b.width - 330)

    for bv in [-8, -4, 0, 4, 8, 12, 16]:
        gx = scale_b(bv)
        cv.draw_line((gx, box_b.y0 + 20), (gx, box_b.y1 - 25), color=C_GRID, width=0.8)
        cv.draw_text(gx, box_b.y1 - 12, f"{bv:+} pp" if bv != 0 else "0", fontsize=8.0, color=C_SLATE, align="center")

    cv.draw_line((scale_b(0), box_b.y0 + 15), (scale_b(0), box_b.y1 - 25), color=C_SLATE, width=1.2, dashes="[2 2] 0")

    cc_order = [
        ("DIFFERENT_TOP_N_SET", "DIFFERENT_TOP_N_SET (n = 1,603, 94.3%)", C_NAVY),
        ("REORDERED_ONLY", "REORDERED_ONLY (n = 93, 5.5%)", C_AMBER),
        ("EXACT_ORDER_TIE", "EXACT_ORDER_TIE (n = 4, 0.2%)", C_SLATE),
    ]

    for idx, (cc_key, cc_label, cc_color) in enumerate(cc_order):
        row = sec5[cc_key]
        ry = box_b.y0 + 38 + idx * 36

        if idx % 2 == 1:
            cv.draw_rect(pymupdf.Rect(box_b.x0 + 2, ry - 10, box_b.x1 - 2, ry + 22), fill=(0.98, 0.98, 0.99), stroke=None)

        cv.draw_text(box_b.x0 + 10, ry + 4, cc_label, fontsize=8.5, bold=True, color=cc_color)

        # EM
        y_em = ry - 1
        l_em, u_em = scale_b(row["ci_delta_em_95_pp"][0]), scale_b(row["ci_delta_em_95_pp"][1])
        p_em = scale_b(row["delta_em_pp"])
        cv.draw_line((l_em, y_em), (u_em, y_em), color=C_NAVY, width=1.8)
        cv.draw_circle((p_em, y_em), radius=3.5, fill=C_NAVY, stroke=C_DARK)

        # F1
        y_f1 = ry + 11
        l_f1, u_f1 = scale_b(row["ci_delta_f1_95_pp"][0]), scale_b(row["ci_delta_f1_95_pp"][1])
        p_f1 = scale_b(row["delta_f1_pp"])
        cv.draw_line((l_f1, y_f1), (u_f1, y_f1), color=C_GREEN, width=1.8)
        cv.draw_diamond((p_f1, y_f1), radius=4.0, fill=C_GREEN, stroke=C_DARK)

        cv.draw_text(box_b.x1 - 10, y_em + 3, f"EM: {row['delta_em_pp']:+.2f} pp [{row['ci_delta_em_95_pp'][0]:+.1f}, {row['ci_delta_em_95_pp'][1]:+.1f}]", fontsize=7.5, color=C_NAVY, align="right")
        cv.draw_text(box_b.x1 - 10, y_f1 + 3, f"F1: {row['delta_f1_pp']:+.2f} pp [{row['ci_delta_f1_95_pp'][0]:+.1f}, {row['ci_delta_f1_95_pp'][1]:+.1f}]", fontsize=7.5, color=C_GREEN, align="right")

    # Bottom notes
    cv.draw_text(30, 498, "Safeguards: Transition categories are observational post-treatment strata, not randomized arms. REORDERED_ONLY delta EM is exactly 0.00 pp", fontsize=7.5, italic=True, color=C_SLATE)
    cv.draw_text(30, 508, "(2 wins, 2 losses, 89 ties); within-window position invariance applies strictly to this 5-document budget and greedy generator configuration.", fontsize=7.5, italic=True, color=C_SLATE)

    cv.save(pdf_path, png_path)
    return pdf_path, png_path


# ============================================================================
# FIGURE 5: Bridge vs. Comparison Stratification & Hop Counts
# ============================================================================
def generate_figure_5(data: Dict[str, Any]) -> Tuple[Path, Path]:
    pdf_path = OUTPUT_DIR / "fig5_bridge_vs_comparison_stratification.pdf"
    png_path = OUTPUT_DIR / "fig5_bridge_vs_comparison_stratification.png"

    trans_recs = data["transition_records"]
    sec4 = data["stats_v1"]["secondary_analyses"]["table4_question_and_hop"]

    # Verify counts directly from transition records
    bridge_cp = [r for r in trans_recs if r.get("question_type") == "bridge" and r["pool_is_complete"]]
    comp_cp = [r for r in trans_recs if r.get("question_type") == "comparison" and r["pool_is_complete"]]
    n_b_cp = len(bridge_cp)  # 833
    n_c_cp = len(comp_cp)    # 278
    assert n_b_cp == 833
    assert n_c_cp == 278
    assert n_b_cp + n_c_cp == 1111

    # Counts
    b_prom = sum(1 for r in bridge_cp if r["transition_category"] == "PROMOTED")      # 231 (27.73%)
    b_sat = sum(1 for r in bridge_cp if r["transition_category"] == "ALREADY_SATURATED") # 450 (54.02%)
    b_unrec = sum(1 for r in bridge_cp if r["transition_category"] == "UNRECOVERED")   # 118 (14.17%)
    b_dem = sum(1 for r in bridge_cp if r["transition_category"] == "DEMOTED")        # 34 (4.08%)

    c_prom = sum(1 for r in comp_cp if r["transition_category"] == "PROMOTED")        # 149 (53.60%)
    c_sat = sum(1 for r in comp_cp if r["transition_category"] == "ALREADY_SATURATED")   # 116 (41.73%)
    c_unrec = sum(1 for r in comp_cp if r["transition_category"] == "UNRECOVERED")     # 13 (4.68%)
    c_dem = sum(1 for r in comp_cp if r["transition_category"] == "DEMOTED")          # 0 (0.00%)

    cv = PublicationCanvas(width=800, height=480)

    # Title
    cv.draw_text(30, 32, "Figure 5: Question Topology, Complete-Pool Transitions, and Hop-Count Stratification", fontsize=13, bold=True, color=C_DARK)
    cv.draw_text(30, 48, "Comparison queries exhibit ~2x higher evidence promotion and zero demotion compared to bridge queries", fontsize=9, italic=True, color=C_SLATE)

    # Panel A: Complete-Pool Transition Proportions
    cv.draw_text(30, 75, "A", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 75, "Complete-Pool Transitions (n = 1,111)", fontsize=10.5, bold=True, color=C_DARK)

    box_a = pymupdf.Rect(30, 95, 370, 420)
    cv.draw_rect(box_a, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Two big stacked horizontal bars for Bridge vs Comparison complete pools
    bar_y_b = box_a.y0 + 40
    bar_y_c = box_a.y0 + 130
    bar_h = 36.0
    bar_w = box_a.width - 50
    bx0 = box_a.x0 + 25

    # Bridge Bar (n=833)
    cv.draw_text(bx0, bar_y_b - 8, f"Bridge Complete Pool (n = {n_b_cp})", fontsize=10, bold=True, color=C_DARK)
    p_bp = (b_prom / n_b_cp) * bar_w
    p_bs = (b_sat / n_b_cp) * bar_w
    p_bu = (b_unrec / n_b_cp) * bar_w
    p_bd = (b_dem / n_b_cp) * bar_w

    cv.draw_rect(pymupdf.Rect(bx0, bar_y_b, bx0 + p_bp, bar_y_b + bar_h), fill=C_GREEN, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(bx0 + p_bp, bar_y_b, bx0 + p_bp + p_bs, bar_y_b + bar_h), fill=C_NAVY, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(bx0 + p_bp + p_bs, bar_y_b, bx0 + p_bp + p_bs + p_bu, bar_y_b + bar_h), fill=C_AMBER, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(bx0 + p_bp + p_bs + p_bu, bar_y_b, bx0 + bar_w, bar_y_b + bar_h), fill=C_RED, stroke=C_DARK)

    cv.draw_text(bx0 + p_bp / 2.0, bar_y_b + 22, f"Promoted\n27.7%", fontsize=8.0, bold=True, color=C_WHITE, align="center")
    cv.draw_text(bx0 + p_bp + p_bs / 2.0, bar_y_b + 22, f"Saturated\n54.0%", fontsize=8.0, bold=True, color=C_WHITE, align="center")
    cv.draw_text(bx0 + p_bp + p_bs + p_bu / 2.0, bar_y_b + 22, f"14.2%", fontsize=7.5, bold=True, color=C_WHITE, align="center")
    # Narrow DEMOTED segment: leader line + label below the bar (keeps text inside the panel)
    dem_cx = bx0 + bar_w - p_bd / 2.0
    cv.draw_line((dem_cx, bar_y_b + bar_h), (dem_cx, bar_y_b + bar_h + 8), color=C_RED, width=1.0)
    cv.draw_text(bx0 + bar_w, bar_y_b + bar_h + 18, f"DEMOTED {b_dem / n_b_cp * 100:.1f}% ({b_dem})", fontsize=8.0, bold=True, color=C_RED, align="right")

    # Comparison Bar (n=278)
    cv.draw_text(bx0, bar_y_c - 8, f"Comparison Complete Pool (n = {n_c_cp})", fontsize=10, bold=True, color=C_DARK)
    p_cp = (c_prom / n_c_cp) * bar_w
    p_cs = (c_sat / n_c_cp) * bar_w
    p_cu = (c_unrec / n_c_cp) * bar_w

    cv.draw_rect(pymupdf.Rect(bx0, bar_y_c, bx0 + p_cp, bar_y_c + bar_h), fill=C_GREEN, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(bx0 + p_cp, bar_y_c, bx0 + p_cp + p_cs, bar_y_c + bar_h), fill=C_NAVY, stroke=C_DARK)
    cv.draw_rect(pymupdf.Rect(bx0 + p_cp + p_cs, bar_y_c, bx0 + bar_w, bar_y_c + bar_h), fill=C_AMBER, stroke=C_DARK)

    cv.draw_text(bx0 + p_cp / 2.0, bar_y_c + 22, f"Promoted: 53.60% (149 / 278)", fontsize=8.5, bold=True, color=C_WHITE, align="center")
    cv.draw_text(bx0 + p_cp + p_cs / 2.0, bar_y_c + 22, f"Saturated: 41.73%", fontsize=8.0, bold=True, color=C_WHITE, align="center")
    # Narrow UNRECOVERED segment: leader line + label below the bar
    unr_cx = bx0 + bar_w - p_cu / 2.0
    cv.draw_line((unr_cx, bar_y_c + bar_h), (unr_cx, bar_y_c + bar_h + 8), color=C_AMBER, width=1.0)
    cv.draw_text(bx0 + bar_w, bar_y_c + bar_h + 18, f"UNRECOVERED {c_unrec / n_c_cp * 100:.1f}% ({c_unrec})", fontsize=8.0, bold=True, color=(0.60, 0.40, 0.00), align="right")

    # Legend for Panel A (dynamic, tight spacing; must remain inside the panel border)
    leg_y = bar_y_c + bar_h + 34
    leg_items = [
        ("PROMOTED", C_GREEN),
        ("SATURATED", C_NAVY),
        ("UNRECOVERED", C_AMBER),
        ("DEMOTED (0 in comp)", C_RED),
    ]
    cur_x = box_a.x0 + 12
    for lab, colr in leg_items:
        cv.draw_rect(pymupdf.Rect(cur_x, leg_y, cur_x + 9, leg_y + 9), fill=colr, stroke=C_DARK)
        cv.draw_text(cur_x + 13, leg_y + 8, lab, fontsize=7.5, color=C_DARK)
        cur_x += 13 + cv.text_width(lab, 7.5) + 10
    assert cur_x - 10 <= box_a.x1 - 8, f"Fig5 legend overflows panel: {cur_x}"

    # Narrative callout in Panel A
    callout_a = pymupdf.Rect(box_a.x0 + 15, leg_y + 25, box_a.x1 - 15, box_a.y1 - 15)
    cv.draw_rect(callout_a, fill=(0.96, 0.98, 0.99), stroke=C_BORDER, radius=3.0)
    cv.draw_text(callout_a.x0 + 8, callout_a.y0 + 16, "Why Comparison Queries Gain More (+18.4 pp vs +5.5 pp EM):", fontsize=8.5, bold=True, color=C_NAVY)
    cv.draw_text(callout_a.x0 + 8, callout_a.y0 + 28, "1. Promotion Rate: 53.6% in Comparison vs. 27.7% in Bridge.", fontsize=8.0, color=C_DARK)
    cv.draw_text(callout_a.x0 + 8, callout_a.y0 + 40, "2. Demotions: 0 / 278 in Comparison vs. 4.1% (34 / 833) in Bridge.", fontsize=8.0, color=C_DARK)
    cv.draw_text(callout_a.x0 + 8, callout_a.y0 + 52, "Dual-entity balance in comparison questions is highly amenable to cross-attention.", fontsize=8.0, italic=True, color=C_SLATE)

    # Panel B: Downstream Paired Effects
    cv.draw_text(415, 75, "B", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(430, 75, "Downstream Paired Effects (Delta EM & Delta F1 with 95% CIs)", fontsize=10.5, bold=True, color=C_DARK)

    box_b = pymupdf.Rect(415, 95, 770, 420)
    cv.draw_rect(box_b, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Scale for Panel B: 0 to +26 pp
    sx_min, sx_max = 0.0, 26.0
    scale_b = lambda v: box_b.x0 + 140 + ((v - sx_min) / (sx_max - sx_min)) * (box_b.width - 245)

    for sv in [0, 5, 10, 15, 20, 25]:
        gx = scale_b(sv)
        cv.draw_line((gx, box_b.y0 + 25), (gx, box_b.y1 - 30), color=C_GRID, width=0.8)
        cv.draw_text(gx, box_b.y1 - 18, f"+{sv}" if sv > 0 else "0", fontsize=8.0, color=C_SLATE, align="center")
    cv.draw_text((scale_b(0) + scale_b(25)) / 2.0, box_b.y1 - 6, "Paired Delta (percentage points)", fontsize=8.0, italic=True, color=C_SLATE, align="center")

    cv.draw_line((scale_b(0), box_b.y0 + 20), (scale_b(0), box_b.y1 - 30), color=C_SLATE, width=1.2, dashes="[2 2] 0")

    # Legend for Panel B
    cv.draw_circle((box_b.x0 + 140, box_b.y0 + 14), radius=3.5, fill=C_NAVY, stroke=C_DARK)
    cv.draw_text(box_b.x0 + 150, box_b.y0 + 17, "Delta EM", fontsize=8.0, bold=True, color=C_NAVY)
    cv.draw_diamond((box_b.x0 + 210, box_b.y0 + 14), radius=4.0, fill=C_GREEN, stroke=C_DARK)
    cv.draw_text(box_b.x0 + 220, box_b.y0 + 17, "Delta Token F1", fontsize=8.0, bold=True, color=C_GREEN)

    b_rows = [
        ("Comparison Questions", "Comparison (n = 342)", True),
        ("Bridge Questions", "Bridge (n = 1,358)", True),
        ("2-Hop Queries", "2-Hop Units (n = 1,145)", False),
        ("3-Hop Queries", "3-Hop Units (n = 408)", False),
        ("4+-Hop Queries", "4+-Hop Units (n = 147)", False),
    ]

    for idx, (st_key, label, is_qtype) in enumerate(b_rows):
        row = sec4[st_key]
        ry = box_b.y0 + 42 + idx * 48

        if idx % 2 == 1:
            cv.draw_rect(pymupdf.Rect(box_b.x0 + 2, ry - 14, box_b.x1 - 2, ry + 28), fill=(0.98, 0.98, 0.99), stroke=None)

        cv.draw_text(box_b.x0 + 10, ry + 2, label, fontsize=9.0, bold=True, color=C_PURPLE if is_qtype else C_DARK)
        cv.draw_text(box_b.x0 + 10, ry + 14, "Question Type" if is_qtype else "Evidence Units", fontsize=7.5, italic=True, color=C_SLATE)

        # EM
        y_em = ry - 3
        el, eu = scale_b(row["ci_delta_em_95_pp"][0]), scale_b(row["ci_delta_em_95_pp"][1])
        ep = scale_b(row["delta_em_pp"])
        cv.draw_line((el, y_em), (eu, y_em), color=C_NAVY, width=1.8)
        cv.draw_circle((ep, y_em), radius=3.5, fill=C_NAVY, stroke=C_DARK)

        # F1
        y_f1 = ry + 11
        fl, fu = scale_b(row["ci_delta_f1_95_pp"][0]), scale_b(row["ci_delta_f1_95_pp"][1])
        fp = scale_b(row["delta_f1_pp"])
        cv.draw_line((fl, y_f1), (fu, y_f1), color=C_GREEN, width=1.8)
        cv.draw_diamond((fp, y_f1), radius=4.0, fill=C_GREEN, stroke=C_DARK)

        cv.draw_text(box_b.x1 - 8, y_em + 3, f"EM: +{row['delta_em_pp']:.2f} pp", fontsize=7.5, color=C_NAVY, align="right")
        cv.draw_text(box_b.x1 - 8, y_f1 + 3, f"F1: +{row['delta_f1_pp']:.2f} pp", fontsize=7.5, color=C_GREEN, align="right")

    # Bottom notes
    cv.draw_text(30, 448, "Note: Evidence units represent required gold supporting facts (all 1,700 queries have exactly 2 gold documents).", fontsize=8.0, italic=True, color=C_SLATE)
    cv.draw_text(30, 460, "Discrepancy Resolution: Complete pool sub-totals are exactly Bridge n = 833 and Comparison n = 278 (sum = 1,111).", fontsize=8.0, italic=True, color=C_DARK)

    cv.save(pdf_path, png_path)
    return pdf_path, png_path


# ============================================================================
# FIGURE 6: Thinking-Token & Visible-Completion-Token Telemetry
# ============================================================================
def generate_figure_6(data: Dict[str, Any]) -> Tuple[Path, Path]:
    pdf_path = OUTPUT_DIR / "fig6_thinking_token_starvation_distribution.pdf"
    png_path = OUTPUT_DIR / "fig6_thinking_token_starvation_distribution.png"

    conf_recs = data["reconciled_conf_records"]
    pilot_recs = data["reconciled_pilot_records"]

    # Extract tokens across 3,400 branches
    conf_thinking: List[int] = []
    conf_completion: List[int] = []
    conf_total_output: List[int] = []

    for r in conf_recs:
        for br in (r["no_ce_generation"], r["ce_generation"]):
            th = br.get("thinking_tokens") or 0
            ct = br.get("completion_tokens") or 0
            conf_thinking.append(th)
            conf_completion.append(ct)
            conf_total_output.append(th + ct)

    assert len(conf_thinking) == 3400
    mean_th = float(np.mean(conf_thinking))
    med_th = float(np.median(conf_thinking))
    mean_ct = float(np.mean(conf_completion))
    med_ct = float(np.median(conf_completion))

    cv = PublicationCanvas(width=800, height=480)

    # Title
    cv.draw_text(30, 32, "Figure 6: Thinking-Token and Visible-Completion-Token Telemetry Distributions", fontsize=13, bold=True, color=C_DARK)
    cv.draw_text(30, 48, "Multi-hop reasoning requires extensive internal chain-of-thought tokens (mean 230.1), while entity answers are concise (mean 3.7)", fontsize=9, italic=True, color=C_SLATE)

    # Panel A: Thinking Token Distribution (Histogram)
    cv.draw_text(30, 75, "A", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(45, 75, "Empirical Thinking-Token Distribution (N = 3,400 Branches)", fontsize=10.5, bold=True, color=C_DARK)

    box_a = pymupdf.Rect(30, 95, 370, 310)
    cv.draw_rect(box_a, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Bins for thinking tokens (0 to 800 tokens, 16 bins of 50 tokens)
    bins_th = np.linspace(0, 800, 17)
    counts_th, _ = np.histogram(conf_thinking, bins=bins_th)
    max_count_th = max(counts_th)

    scale_ax = lambda val: box_a.x0 + 35 + (val / 800.0) * (box_a.width - 50)
    scale_ay = lambda cnt: box_a.y1 - 30 - (cnt / float(max_count_th)) * (box_a.height - 65)

    # Y-axis ticks
    for y_cnt in [0, 200, 400, 600, 800]:
        if y_cnt <= max_count_th:
            y_pos = scale_ay(y_cnt)
            cv.draw_line((box_a.x0 + 35, y_pos), (box_a.x1 - 15, y_pos), color=C_GRID, width=0.8)
            cv.draw_text(box_a.x0 + 30, y_pos + 3, str(y_cnt), fontsize=8.0, color=C_SLATE, align="right")

    # X-axis ticks
    for xv in [0, 128, 250, 500, 750]:
        xp = scale_ax(xv)
        cv.draw_line((xp, box_a.y1 - 30), (xp, box_a.y1 - 25), color=C_SLATE, width=1.0)
        cv.draw_text(xp, box_a.y1 - 15, str(xv), fontsize=8.0, color=C_SLATE, align="center")
    cv.draw_text((box_a.x0 + box_a.x1) / 2.0, box_a.y1 - 2, "Thinking Tokens per Request", fontsize=9.0, bold=True, color=C_DARK, align="center")

    # Draw histogram bars
    for i in range(len(counts_th)):
        x_left = scale_ax(bins_th[i])
        x_right = scale_ax(bins_th[i + 1])
        y_top = scale_ay(counts_th[i])
        cv.draw_rect(pymupdf.Rect(x_left + 1, y_top, x_right - 1, box_a.y1 - 30), fill=C_NAVY, stroke=C_DARK, width=0.8)

    # Threshold line: Pilot ceiling at 128 tokens
    xp_128 = scale_ax(128)
    cv.draw_line((xp_128, box_a.y0 + 20), (xp_128, box_a.y1 - 30), color=C_RED, width=1.5, dashes="[3 2] 0")
    # Annotation sits right of the line (data x ~ 280), above the tallest bar, with a short horizontal arrow to x = 128
    ann_x = scale_ax(280)
    cv.draw_arrow((ann_x - 3, box_a.y0 + 27), (xp_128 + 2, box_a.y0 + 27), color=C_RED, width=1.2, arrow_size=5.0)
    cv.draw_text(ann_x, box_a.y0 + 30, "Pilot Output Ceiling (128 Tokens)", fontsize=8.0, bold=True, color=C_RED)
    cv.draw_text(ann_x, box_a.y0 + 41, "36.0% of pilot requests hit ceiling", fontsize=7.5, color=C_RED)

    # Mean annotation
    xp_mean = scale_ax(mean_th)
    cv.draw_line((xp_mean, box_a.y0 + 55), (xp_mean, box_a.y1 - 30), color=C_GREEN, width=1.2, dashes="[2 2] 0")
    cv.draw_text(xp_mean + 4, box_a.y0 + 65, f"Mean: {mean_th:.1f}", fontsize=8.0, bold=True, color=C_GREEN)
    cv.draw_text(xp_mean + 4, box_a.y0 + 75, f"Median: {med_th:.0f}", fontsize=7.5, color=C_GREEN)

    # Panel B: Visible Completion Tokens
    cv.draw_text(415, 75, "B", fontsize=12, bold=True, color=C_DARK)
    cv.draw_text(430, 75, "Visible Completion Tokens (Answer Length Distribution)", fontsize=10.5, bold=True, color=C_DARK)

    box_b = pymupdf.Rect(415, 95, 770, 310)
    cv.draw_rect(box_b, fill=C_WHITE, stroke=C_BORDER, width=1.0)

    # Visible completion tokens range: 0 to 20 tokens (most are 1 to 5 tokens)
    bins_ct = np.arange(0, 22, 1)
    counts_ct, _ = np.histogram(conf_completion, bins=bins_ct)
    max_count_ct = max(counts_ct)

    scale_bx = lambda val: box_b.x0 + 40 + (val / 21.0) * (box_b.width - 55)
    scale_by = lambda cnt: box_b.y1 - 30 - (cnt / float(max_count_ct)) * (box_b.height - 65)

    for y_cnt in [0, 500, 1000, 1500]:
        if y_cnt <= max_count_ct:
            y_pos = scale_by(y_cnt)
            cv.draw_line((box_b.x0 + 40, y_pos), (box_b.x1 - 15, y_pos), color=C_GRID, width=0.8)
            cv.draw_text(box_b.x0 + 35, y_pos + 3, str(y_cnt), fontsize=8.0, color=C_SLATE, align="right")

    for xv in [0, 3, 5, 10, 15, 20]:
        xp = scale_bx(xv)
        cv.draw_line((xp, box_b.y1 - 30), (xp, box_b.y1 - 25), color=C_SLATE, width=1.0)
        cv.draw_text(xp, box_b.y1 - 15, str(xv), fontsize=8.0, color=C_SLATE, align="center")
    cv.draw_text((box_b.x0 + box_b.x1) / 2.0, box_b.y1 - 2, "Visible Completion Tokens per Answer", fontsize=9.0, bold=True, color=C_DARK, align="center")

    for i in range(len(counts_ct)):
        x_left = scale_bx(bins_ct[i])
        x_right = scale_bx(bins_ct[i + 1])
        y_top = scale_by(counts_ct[i])
        cv.draw_rect(pymupdf.Rect(x_left + 1, y_top, x_right - 1, box_b.y1 - 30), fill=C_SKY, stroke=C_DARK, width=0.8)

    # Median / Mean callout
    cv.draw_text(box_b.x0 + 150, box_b.y0 + 35, f"Mean Visible Tokens: {mean_ct:.2f}", fontsize=8.5, bold=True, color=C_DARK)
    cv.draw_text(box_b.x0 + 150, box_b.y0 + 47, f"Median Visible Tokens: {med_ct:.0f} (99% <= 15 tokens)", fontsize=8.0, color=C_SLATE)
    cv.draw_text(box_b.x0 + 150, box_b.y0 + 59, "Answers are concise factual entities", fontsize=8.0, italic=True, color=C_SLATE)

    # Panel C: Protocol comparison (bottom card, full width). Text is word-wrapped to column widths.
    card_c = pymupdf.Rect(30, 322, 770, 450)
    cv.draw_rect(card_c, fill=(0.96, 0.97, 0.99), stroke=C_BORDER, radius=4.0)

    cv.draw_text(card_c.x0 + 15, card_c.y0 + 20, "C", fontsize=11, bold=True, color=C_DARK)
    cv.draw_text(card_c.x0 + 30, card_c.y0 + 20, "Protocol Comparison: Eliminating Truncation Artifacts via 1,024-Token Budget Ceiling", fontsize=10, bold=True, color=C_DARK)

    col1_x, col1_w = card_c.x0 + 18, 232.0
    col2_x, col2_w = card_c.x0 + 268, 232.0
    col3_x, col3_w = card_c.x0 + 518, 204.0
    y_title = card_c.y0 + 40
    y_bul = card_c.y0 + 66
    lh = 10.5

    def bullets(x: float, w: float, items: List[Tuple[str, Tuple[float, float, float], bool]]) -> None:
        yy = y_bul
        for txt, colr, bld in items:
            yy = cv.draw_wrapped(x, yy, txt, w, fontsize=8.0, color=colr, bold=bld, line_height=lh) + 1.5

    cv.draw_wrapped(col1_x, y_title, "Exploratory Pilot Protocol (N = 50, max_tokens = 128)", col1_w, fontsize=9.0, bold=True, color=C_RED, line_height=11, indent=0)
    bullets(col1_x, col1_w, [
        ("- Output budget: 128 tokens (shared thinking + output)", C_DARK, False),
        ("- Ceiling collisions: 36.0% (36 / 100 branches hit the 124-token ceiling)", C_RED, False),
        ("- Consequence: mid-word cutoffs on multi-token entities", C_DARK, False),
        ("- Pilot thinking tokens were inferred (total - prompt - visible); finish_reason was not recorded", C_SLATE, False),
    ])

    cv.draw_wrapped(col2_x, y_title, "Confirmatory Protocol (N = 1,700, max_tokens = 1024)", col2_w, fontsize=9.0, bold=True, color=C_GREEN, line_height=11, indent=0)
    bullets(col2_x, col2_w, [
        ("- Output budget: 1024 tokens (ample reasoning headroom)", C_DARK, False),
        ("- Clean STOP rate: 99.94% (3,398 / 3,400 branches finished STOP)", C_GREEN, False),
        ("- MAX_TOKENS: 0.06% (exactly 2 / 3,400 branches)", C_SLATE, False),
        ("- Thinking tokens and finish_reason were directly recorded from API usage metadata", C_SLATE, False),
    ])

    cv.draw_wrapped(col3_x, y_title, "Billing & Cost Efficiency Finding", col3_w, fontsize=9.0, bold=True, color=C_NAVY, line_height=11, indent=0)
    bullets(col3_x, col3_w, [
        ("- Pay-per-token pricing bills only generated tokens", C_DARK, False),
        ("- Expanding max_tokens headroom added no base cost", C_NAVY, True),
        ("- Total tokens: 3,250,423 ($0.4226 USD / Rs. 35.50 INR formula)", C_SLATE, False),
    ])

    # Bottom notes
    cv.draw_text(30, 468, "Note: Telemetry verified across all 3,400 reconciled branch generations. Confirmatory thinking tokens extracted from Google AI Studio usage metadata.", fontsize=8.0, italic=True, color=C_SLATE)

    cv.save(pdf_path, png_path)
    return pdf_path, png_path


# ============================================================================
# Main Entry Point
# ============================================================================
def generate_all_figures() -> List[Tuple[Path, Path]]:
    print("Loading authoritative experimental data...")
    data = load_all_experimental_data()
    print("Data loaded successfully.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    print("\nGenerating Figure 1: Pipeline & Taxonomy...")
    f1 = generate_figure_1(data)
    generated.append(f1)
    print(f"  -> {f1[0].name}, {f1[1].name}")

    print("\nGenerating Figure 2: Overall Paired Performance...")
    f2 = generate_figure_2(data)
    generated.append(f2)
    print(f"  -> {f2[0].name}, {f2[1].name}")

    print("\nGenerating Figure 3: Coverage Completeness & Fractions...")
    f3 = generate_figure_3(data)
    generated.append(f3)
    print(f"  -> {f3[0].name}, {f3[1].name}")

    print("\nGenerating Figure 4: Transition & Context Forest Plot...")
    f4 = generate_figure_4(data)
    generated.append(f4)
    print(f"  -> {f4[0].name}, {f4[1].name}")

    print("\nGenerating Figure 5: Bridge vs. Comparison Stratification...")
    f5 = generate_figure_5(data)
    generated.append(f5)
    print(f"  -> {f5[0].name}, {f5[1].name}")

    print("\nGenerating Figure 6: Thinking-Token Telemetry Distribution...")
    f6 = generate_figure_6(data)
    generated.append(f6)
    print(f"  -> {f6[0].name}, {f6[1].name}")

    print(f"\nAll {len(generated) * 2} figure files successfully generated in {OUTPUT_DIR}")
    return generated


if __name__ == "__main__":
    generate_all_figures()
