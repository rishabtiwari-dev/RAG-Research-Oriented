# Sprint 9 / 9.1 Report: Programmatic Publication Figures

**Research project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG
**Repository:** `C:\Users\Rishab Tiwari\Desktop\rag-research`
**Generator:** `scripts/generate_sprint9_figures.py` (PyMuPDF; deterministic; reads only local frozen artifacts)
**Status:** PASS (Sprint 9 + Sprint 9.1 layout/overflow/jargon corrections)
**Incremental external spend:** $0.00 (100% offline). No frozen artifact and no `final_manuscript_stats_v1.json` was modified.

---

## 1. Sprint 9.1 Change Log

| Figure | Fix applied |
|---|---|
| All | `doc.subset_fonts()` then `doc.save(..., garbage=4, deflate=True)`; PDFs shrank from ~2.86 MB to 142-160 KB. Card helper now prints a layout warning if any title/subtitle line overflows its box (none fire). |
| 1 | Panel A branch boxes enlarged (182 x 48 pt) with 8 pt sub-labels so "(Zero cross-encoder compute)", "cross-encoder/ms-marco-MiniLM-L-6-v2" and "Full 20 candidates scored -> Top 5" sit inside with padding; Paired QA box widened (80 pt) so "Exact McNemar" / "Pratt Wilcoxon" fit. Panel B: Incomplete Pool and INCOMPLETE_POOL boxes widened to 310 pt; four transition boxes widened to 90 pt and UNRECOVERED title reduced to 9 pt. |
| 2 | Forest axis re-spaced to ticks 0, +4, +8, +12, +16 with a single x-axis title; estimate text moved under each row label. Win/Loss bars: "187 CE Wins (11.0%)" / "283 CE Wins (16.6%)" above the green segment, "49 Losses (2.9%)" / "75 Losses (4.4%)" below, footnote wrapped inside the panel. |
| 3 | Panel B x-range expanded to [-5, +25] pp; EM/F1 estimate text moved to a dedicated right-hand margin column (x > +25 pp) separated by a rule, so no error bar (max +21.29 pp) reaches a label. |
| 4 | Layout unchanged; font subsetting and compression only. |
| 5 | Panel A title shortened to "Complete-Pool Transitions (n = 1,111)". Narrow segments (DEMOTED 4.1%, UNRECOVERED 4.7%) labelled with leader lines below the bars. Legend laid out from measured text widths and asserted to stay inside the panel. Panel B ticks 0, +5, ..., +25 with axis title "Paired Delta (percentage points)". Callout line 2 shortened so it stays inside its box. |
| 6 | Panel A ceiling annotation moved right of the x = 128 line (data x ~ 280) above the tallest bar, with a horizontal arrow to the line. Panel C relabelled "Exploratory Pilot Protocol (N = 50, max_tokens = 128)" / "Confirmatory Protocol (N = 1,700, max_tokens = 1024)", states that pilot thinking tokens were inferred (total - prompt - visible, `finish_reason` not recorded) while confirmatory thinking tokens and `finish_reason` were directly recorded, and all bullets are word-wrapped inside column and card borders. |

### Additional corrections found during verification (not in the request)
- Fig. 6 Panel B said "99% <= 14 tokens"; measured values are 98.88% <= 14 and 99.03% <= 15. Label changed to "99% <= 15 tokens".
- Sprint 9 version of this report contained several numbers that did not match `final_manuscript_stats_v1.json`. They are corrected in Sections 3-4 below (see Section 6).

---

## 2. Figure Inventory

All files are in `paper/figures/`.

| Figure | PDF (bytes) | PNG (bytes) |
|---|---|---|
| fig1_experimental_pipeline_and_taxonomy | 154,033 | 458,529 |
| fig2_overall_paired_performance | 145,428 | 328,155 |
| fig3_coverage_completeness_and_fractions | 149,869 | 319,273 |
| fig4_transition_and_context_forest_plot | 142,225 | 338,816 |
| fig5_bridge_vs_comparison_stratification | 151,592 | 386,850 |
| fig6_thinking_token_starvation_distribution | 159,756 | 370,517 |

PNGs are rendered at 300 DPI. Four PDFs are marginally above the informal 150 KB aspiration; all are far below the 300 KB test threshold.

---

## 3. Data Provenance (values verified against `final_manuscript_stats_v1.json` and raw ledgers)

### 3.1 Overall (Fig. 2), N = 1,700
- EM: No-CE 32.00%, CE 40.12%, delta +8.12 pp (95% CI [+6.41, +9.82]); McNemar p = 3.5e-20; 187 CE wins / 49 losses / 1,464 ties.
- Token F1: No-CE 40.94%, CE 51.46%, delta +10.52 pp (95% CI [+8.75, +12.16]); Wilcoxon p = 4.3e-29; 283 wins / 75 losses / 1,342 ties.

### 3.2 Pool completeness and granular coverage (Fig. 3)
| Stratum | n | delta EM (pp) [95% CI] | delta F1 (pp) [95% CI] |
|---|---|---|---|
| Complete pool | 1,111 | +12.06 [+9.45, +14.58] | +15.45 [+12.99, +17.87] |
| Incomplete pool | 589 | +0.68 [-0.51, +1.87] | +1.23 [-0.07, +2.52] |
| Coverage 2/2 | 733 | +13.64 [+10.37, +16.92] | +18.09 [+15.06, +21.29] |
| Coverage 3/3 | 271 | +9.96 [+4.80, +15.13] | +11.36 [+6.55, +16.69] |
| Coverage 4/4 | 88 | +4.55 [-1.14, +11.36] | +6.08 [-0.58, +12.96] |
| Coverage 1/2 | 401 | +1.00 [-0.50, +2.49] | +1.36 [-0.11, +2.95] |
| Coverage 2/3 | 80 | 0.00 [-3.75, +3.75] | +1.13 [-2.63, +4.88] |

The complete pool accounts for 134 of 138 net EM wins (97.1%, recomputed from the raw evaluation ledger).

### 3.3 Transitions and context change (Fig. 4)
| Category | n | delta EM (pp) [95% CI] | delta F1 (pp) [95% CI] |
|---|---|---|---|
| PROMOTED | 380 | +41.58 [+36.32, +46.58] | +50.14 [+45.08, +54.76] |
| ALREADY_SATURATED | 566 | -2.65 [-4.77, -0.53] | -1.62 [-2.97, -0.22] |
| UNRECOVERED | 131 | +3.82 [-0.76, +8.40] | +6.89 [+2.34, +11.63] |
| DEMOTED | 34 | -41.18 [-58.82, -26.47] | -55.13 [-70.22, -40.74] |
| INCOMPLETE_POOL | 589 | +0.68 [-0.51, +1.87] | +1.23 [-0.07, +2.52] |

| Context change | n | delta EM (pp) [95% CI] | delta F1 (pp) [95% CI] |
|---|---|---|---|
| DIFFERENT_TOP_N_SET | 1,603 | +8.61 [+6.74, +10.42] | +11.18 [+9.28, +12.94] |
| REORDERED_ONLY | 93 | 0.00 [-4.30, +4.30] | -0.31 [-2.57, +1.59] |
| EXACT_ORDER_TIE | 4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

### 3.4 Bridge vs. Comparison (Fig. 5)
Question-type totals (Table 4): **1,358 Bridge** and **342 Comparison** (sum 1,700). Complete-pool subsets (from `transition_records_1700.jsonl`):

| Type | Complete n | PROMOTED | ALREADY_SATURATED | UNRECOVERED | DEMOTED |
|---|---|---|---|---|---|
| Bridge | 833 (61.3% of 1,358) | 231 (27.73%) | 450 (54.02%) | 118 (14.17%) | 34 (4.08%) |
| Comparison | 278 (81.3% of 342) | 149 (53.60%) | 116 (41.73%) | 13 (4.68%) | 0 (0.00%) |

Totals: 833 + 278 = 1,111; promoted 231 + 149 = 380. Whether the higher comparison promotion rate reflects symmetric lexical anchors is a hypothesis, not something this experiment tested.

### 3.5 Token telemetry (Fig. 6)
- Confirmatory, 3,400 branches, `max_tokens = 1024`: prompt 2,455,785; visible completion 12,411 (mean 3.65, median 3, IQR [3, 3], max 51); thinking 782,227 (mean 230.07, median 162, IQR [109, 248], range 45-984); total 3,250,423 (identity holds exactly). `finish_reason`: STOP 3,398 (99.94%), MAX_TOKENS 2 (0.06%). Thinking tokens and `finish_reason` are directly recorded.
- Exploratory pilot, 100 branches (50 valid pairs), `max_tokens = 128`: thinking tokens are inferred as total - prompt - visible; `finish_reason` was not recorded. 36 of 100 branches (36.0%) reached the 124-token total-output ceiling.

---

## 4. Publication-Ready LaTeX Captions

```latex
% --- Figure 1 ---
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig1_experimental_pipeline_and_taxonomy.pdf}
\caption{\textbf{Controlled paired evaluation pipeline and evidence-transition taxonomy.}
\textbf{(A)} For each of $N = 1{,}700$ HotpotQA \texttt{dev\_distractor} queries, one BM25 candidate pool ($K = 20$) is retrieved and shared by both branches. The No-CE branch passes the top $N = 5$ BM25 documents to the generator; the CE branch scores all 20 candidates with \texttt{cross-encoder/ms-marco-MiniLM-L-6-v2} and passes the top 5. Both branches use the same generator (\texttt{gemini-3.8-flash}, greedy decoding, \texttt{max\_tokens} $= 1024$) and prompt template.
\textbf{(B)} Pools containing both gold documents are complete ($n = 1{,}111$, 65.35\%); the remainder are incomplete ($n = 589$, 34.65\%). Complete pools are partitioned by observed document movement into \textsc{Promoted} ($n = 380$), \textsc{Already\_Saturated} ($n = 566$), \textsc{Unrecovered} ($n = 131$) and \textsc{Demoted} ($n = 34$). These strata are observational, not randomized arms.}
\label{fig:pipeline_and_taxonomy}
\end{figure*}

% --- Figure 2 ---
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig2_overall_paired_performance.pdf}
\caption{\textbf{Overall paired generation performance ($N = 1{,}700$).}
\textbf{(A)} Cross-encoder reranking raises Exact Match from 32.00\% to 40.12\% ($+8.12$~pp; McNemar $p = 3.5\times10^{-20}$) and token $F_1$ from 40.94\% to 51.46\% ($+10.52$~pp; Wilcoxon $p = 4.3\times10^{-29}$).
\textbf{(B)} Paired differences with 95\% percentile-bootstrap intervals ($B = 2{,}000$) and discordant outcomes. On EM, CE wins on 187 queries and loses on 49 (1,464 ties); on $F_1$, CE wins on 283 and loses on 75 (1,342 ties).}
\label{fig:overall_performance}
\end{figure*}

% --- Figure 3 ---
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig3_coverage_completeness_and_fractions.pdf}
\caption{\textbf{Downstream effect by pre-reranking evidence coverage.}
\textbf{(A)} When the candidate pool is complete ($n = 1{,}111$), CE improves EM by $+12.06$~pp (95\% CI $[+9.45, +14.58]$), accounting for 134 of 138 net EM wins (97.1\%). When it is incomplete ($n = 589$), the EM effect is $+0.68$~pp (95\% CI $[-0.51, +1.87]$).
\textbf{(B)} Granular coverage strata with 95\% CIs. Fully covered strata show the largest gains (2/2: $+13.64$~pp, $n = 733$; 3/3: $+9.96$~pp, $n = 271$; 4/4: $+4.55$~pp, $n = 88$, CI includes zero), whereas partially covered strata are near zero (1/2: $+1.00$~pp, $n = 401$; 2/3: $0.00$~pp, $n = 80$).}
\label{fig:coverage_stratification}
\end{figure*}

% --- Figure 4 ---
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig4_transition_and_context_forest_plot.pdf}
\caption{\textbf{Treatment effects across evidence transitions and context changes.}
\textbf{(A)} \textsc{Promoted} queries ($n = 380$) gain $+41.58$~pp EM ($+50.14$~pp $F_1$); \textsc{Already\_Saturated} queries ($n = 566$) change by $-2.65$~pp EM ($-1.62$~pp $F_1$); \textsc{Unrecovered} queries ($n = 131$) by $+3.82$~pp EM ($+6.89$~pp $F_1$); and \textsc{Demoted} queries ($n = 34$) lose $-41.18$~pp EM ($-55.13$~pp $F_1$). Strata are post-treatment and observational.
\textbf{(B)} When the top-5 set changes ($n = 1{,}603$) EM improves by $+8.61$~pp; when documents are only reordered ($n = 93$) the EM change is $0.00$~pp (95\% CI $[-4.30, +4.30]$).}
\label{fig:transition_forest_plot}
\end{figure*}

% --- Figure 5 ---
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig5_bridge_vs_comparison_stratification.pdf}
\caption{\textbf{Question topology and hop-count stratification.}
\textbf{(A)} Within complete pools, comparison queries ($n = 278$) have a higher promotion rate than bridge queries ($n = 833$): 53.60\% (149) versus 27.73\% (231), and no demotions (0 versus 34, 4.08\%).
\textbf{(B)} Paired EM and $F_1$ differences with 95\% CIs for comparison ($n = 342$), bridge ($n = 1{,}358$) and hop-count strata over all 1,700 queries.}
\label{fig:topology_stratification}
\end{figure*}

% --- Figure 6 ---
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig6_thinking_token_starvation_distribution.pdf}
\caption{\textbf{Thinking-token and visible-completion-token telemetry.}
\textbf{(A)} Thinking tokens per request in the confirmatory run ($N = 3{,}400$ branches; mean 230.1, median 162). The dashed line marks the 128-token budget of the exploratory pilot.
\textbf{(B)} Visible completion tokens per answer (mean 3.65, median 3; 99\% $\le 15$ tokens).
\textbf{(C)} In the exploratory pilot ($N = 50$ pairs, \texttt{max\_tokens} $= 128$), thinking and visible output share one budget and 36.0\% of branches (36/100) reached the 124-token total-output ceiling; pilot thinking tokens were inferred as total $-$ prompt $-$ visible. In the confirmatory run (\texttt{max\_tokens} $= 1024$), thinking tokens and \texttt{finish\_reason} were directly recorded and 99.94\% of branches ended with \textsc{Stop}.}
\label{fig:thinking_telemetry}
\end{figure*}
```

---

## 5. Verification

- `tests/test_sprint9_figures.py`: 33 passed (file existence, PDF/PNG headers, 300 DPI, numerical traceability to `final_manuscript_stats_v1.json`, CI ordering, token accounting, frozen-artifact SHA-256, **every PDF < 300 KB**, **no "Sprint 5"/"Sprint 6" text in fig1-fig6**, Fig. 6 protocol labels and provenance note).
- Full repository suite (`$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; pytest -v`): **247 passed, 1 skipped, 0 failed, 0 errors (248 collected)**
- Frozen artifacts: all 11 files in `frozen_artifact_inventory.json` byte-identical (SHA-256 test passes).
- No git commit or push was made.

---

## 6. Corrections to the Sprint 9 Version of This Report

| Item | Previously written | Correct (source) |
|---|---|---|
| DEMOTED delta F1 | -45.92 pp | -55.13 pp (CI [-70.22, -40.74]) |
| Bridge / Comparison query totals | 1,368 / 332 | 1,358 / 342 |
| Complete-pool share of totals | 60.89% / 83.73% | 61.3% / 81.3% (833/1,358, 278/342) |
| Complete pool delta F1 | +15.34 | +15.45 |
| Incomplete pool delta F1 | +1.43 (CI [+0.21, +2.67]) | +1.23 (CI [-0.07, +2.52]) |
| ALREADY_SATURATED delta F1 | -1.81 [-3.97, +0.33] | -1.62 [-2.97, -0.22] |
| Granular strata | 0/2 (282), 1/2 (307), 2/2 (1,111) | 2/2 (733), 3/3 (271), 4/4 (88), 1/2 (401), 2/3 (80) |
| REORDERED_ONLY delta F1 | 0.00 | -0.31 [-2.57, +1.59] |
| Overall Wilcoxon statistic (F1) | 101,659.5 | 110,882.0 |
| Generator name in captions | gemini-2.5-flash | gemini-3.8-flash (as shown in the figures) |
| Full-suite count | 235 passed | 247 passed, 1 skipped (Section 5) |
