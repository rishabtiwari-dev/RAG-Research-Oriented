# Sprint 12.1 Final Manuscript Integrity Audit Report

**Manuscript Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*  
**Author:** Rishab Nitin Tiwari  
**Audit Date:** 2026-11-05  
**Execution Mode:** 100% Offline Verification (`$0.00` API Spend, Zero External LLM Calls, Zero Mutations to Frozen Research Artifacts)

---

## 1. Duplicate-Passage, Editorial & Notation Audit (`paper/main.tex` & `paper/sections/01–08.tex`)

Every LaTeX file in `paper/` (`main.tex`, `references.bib`, `sections/01_introduction.tex` through `08_conclusion.tex`, and `tables/table1_overall_benchmark.tex` through `table6_telemetry_and_truncation.tex`) was read in full from disk and audited for duplicate passages, repeated bullets, unescaped special characters, and mathematical notation consistency.

### 1.1 Specific Section Verification

| Target File | Audited Passage / Element | Exact Occurrence Count | Verification Outcome |
| :--- | :--- | :---: | :--- |
| [03_problem_formulation.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/03_problem_formulation.tex#L31) | Formal description of paired context formatting and greedy generator setup (`Both context sets $\mathcal{S}_{\text{No-CE}}(q)$ and $\mathcal{S}_{\text{CE}}(q)$ are formatted... (Figure~\ref{fig:pipeline}).`) | `1` | **PASS** — Single authoritative paragraph retained with `(Figure~\ref{fig:pipeline})` citation. |
| [04_experimental_setup.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/04_experimental_setup.tex#L60) | Statistical protocol `\item \textbf{Confidence Intervals:}` bullet (`PCG64` seeded with `42`, `B = 2,000`, Monte Carlo SE $\approx \pm 0.05\text{ pp}$: $\pm 0.0527\text{ pp}$ EM, $\pm 0.0521\text{ pp}$ $F_1$) | `1` | **PASS** — Single complete bullet retained; fixed unescaped underscore in `\texttt{numpy.random.default\_rng(42)}`. |
| [04_experimental_setup.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/04_experimental_setup.tex#L84) | Telemetry `\item Prompt tokens:` bullet (`$2{,}455{,}785$ (mean $722.29 \pm 162.22$)`) | `1` | **PASS** — Single authoritative bullet retained; zero duplicate bullets. |
| [06_mechanistic_and_truncation_analysis.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/06_mechanistic_and_truncation_analysis.tex#L23) | Confirmatory telemetry summary paragraph (`Table~\ref{tab:telemetry_and_truncation} and Figure~\ref{fig:thinking_tokens} summarize generation telemetry...`) | `1` | **PASS** — Single authoritative paragraph retained. |
| [06_mechanistic_and_truncation_analysis.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/06_mechanistic_and_truncation_analysis.tex#L34) | Exploratory pilot ceiling-collision explanation paragraph (`The Exploratory Pilot ($N = 50$, $100$ branches) used \texttt{max\_output\_tokens} $= 128$...`) | `1` | **PASS** — Single authoritative paragraph retained. |

### 1.2 Mathematical & Taxonomic Notation Audit Across Sections 01–08
- **Mathematical symbols:** Verified consistent usage of $\mathcal{D}$ ($|\mathcal{D}| = 66{,}576$), $\mathcal{C}_K(q)$ / $\mathcal{C}_{20}(q)$, $\mathcal{S}_{\text{No-CE}}(q)$, $\mathcal{S}_{\text{CE}}(q)$, $\mathcal{G}_{\text{doc}}(q)$, $\mathcal{G}_{\text{sent}}(q)$, and $\text{PoolComplete}(q)$ across all sections.
- **Canonical small-caps taxonomy names:** Verified consistent formatting of `\textsc{Promoted}`, `\textsc{Already\_Saturated}`, `\textsc{Unrecovered}`, `\textsc{Demoted}`, `\textsc{Incomplete\_Pool}`, `\textsc{Different\_Top\_N\_Set}`, `\textsc{Reordered\_Only}`, and `\textsc{Exact\_Order\_Tie}` across Sections 01–08 (standardized remaining plain-text occurrences in [07_limitations_and_validity.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/07_limitations_and_validity.tex#L9-L11)).
- **Zero internal engineering jargon:** Confirmed zero occurrences of `Sprint 5`–`Sprint 13`, `Phase 0`–`Phase 5`, or local Windows paths (`C:\Users\...`) anywhere in `paper/`.

---

## 2. Comprehensive 17-Entry Bibliographic Audit (`paper/references.bib`)

All 17 BibTeX entries in [references.bib](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/references.bib) were audited for exact titles, author lists, years, venues vs. preprint status, and arXiv identifiers:
1. **Removal of Withdrawn Preprint `zhang2026dualview` (`arXiv:2605.18767`):** Completely removed from `paper/references.bib`, `paper/sections/01_introduction.tex`, `paper/sections/02_related_work.tex`, and [sprint12_literature_comparison_matrix.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/manuscript_prep/sprint12_literature_comparison_matrix.md). Replaced with the foundational peer-reviewed multi-hop retrieval paper `xiong2021answering` (Xiong et al., ICLR 2021, *Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval*).
2. **Metadata Hardening for Preprints (`levy2026lasagna`, `seetharaman2026scaling`, `nogueira2019passage`):** Verified exact titles, author lists (`Levy, Ido and Shlomov, Segev and Choshen, Leshem and others`; `Seetharaman, Rahul and Dhol{\'e}, Kaustubh and others`), `eprint`, `archivePrefix`, `primaryClass`, and explicit `note={arXiv preprint (not peer-reviewed)}` fields.

| # | BibTeX Key | Authors & Year | Exact Title | Venue / Identifier | Publication Status | Cited In |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `yang2018hotpotqa` | Yang, Qi, Zhang, Bengio, Cohen, Salakhutdinov, & Manning (2018) | *HotpotQA: A Dataset for Diverse, Explainable Multi-Hop Question Answering* | EMNLP 2018, pp. 2369–2380 | **Peer-Reviewed** (Conference) | Sec. 1, 2 |
| 2 | `robertson2009probabilistic` | Robertson & Zaragoza (2009) | *The Probabilistic Relevance Framework: BM25 and Beyond* | FnTIR 3(4), pp. 333–389 | **Peer-Reviewed** (Journal) | Sec. 1, 2 |
| 3 | `karpukhin2020dense` | Karpukhin, Oguz, Min, Lewis, Wu, Edunov, Chen, & Yih (2020) | *Dense Passage Retrieval for Open-Domain Question Answering* | EMNLP 2020, pp. 6769–6781 | **Peer-Reviewed** (Conference) | Sec. 1, 2 |
| 4 | `thakur2021beir` | Thakur, Reimers, Rücklé, Srivastava, & Gurevych (2021) | *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* | NeurIPS Datasets & Benchmarks 2021 | **Peer-Reviewed** (Conference) | Sec. 1, 2 |
| 5 | `lewis2020retrieval` | Lewis, Perez, Piktus, Petroni, Karpukhin, Goyal, et al. (2020) | *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | NeurIPS 2020, Vol. 33, pp. 9459–9474 | **Peer-Reviewed** (Conference) | Sec. 1, 2 |
| 6 | `nogueira2019passage` | Nogueira & Cho (2019) | *Passage Re-ranking with BERT* | `arXiv:1901.04085` (`cs.IR`) | **Preprint** (arXiv) | Sec. 1, 2 |
| 7 | `glass2022re2g` | Glass, Rossiello, Chowdhury, Naik, Cai, & Gliozzo (2022) | *Re2G: Retrieve, Rerank, Generate* | NAACL-HLT 2022, pp. 2701–2715 | **Peer-Reviewed** (Conference) | Sec. 1, 2 |
| 8 | `liu2024lost` | Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, & Liang (2024) | *Lost in the Middle: How Language Models Use Long Contexts* | TACL 2024, Vol. 12, pp. 157–173 | **Peer-Reviewed** (Journal) | Sec. 1, 2 |
| 9 | `cuconasu2024power` | Cuconasu, Trappolini, Siciliano, Filice, Campagnano, Maarek, Tonellotto, & Silvestri (2024) | *The Power of Noise: Redefining Retrieval for RAG Systems* | SIGIR 2024, pp. 719–729 | **Peer-Reviewed** (Conference) | Sec. 1, 2 |
| 10 | `levy2026lasagna` | Levy, Ido, Shlomov, Segev, Choshen, Leshem, et al. (2026) | *Retrieval Augmented Generation Compositionality* | `arXiv:2610.29722` (`cs.CL`) | **Preprint** (arXiv) | Sec. 1, 2 |
| 11 | `seetharaman2026scaling` | Seetharaman, Rahul, Dholé, Kaustubh, et al. (2026) | *Scaling Laws and Candidate Pool Dynamics for Cross-Encoder Reranking* | `arXiv:2603.04816` (`cs.IR`) | **Preprint** (arXiv) | Sec. 1, 2 |
| 12 | `xiong2021answering` | Xiong, Li, Iyer, Du, Lewis, Wang, Mehdad, Yih, Riedel, Kiela, & Oguz (2021) | *Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval* | ICLR 2021 | **Peer-Reviewed** (Conference) | Sec. 1, 2, 6 |
| 13 | `mcnemar1947note` | McNemar, Quinn (1947) | *Note on the sampling error of the difference between correlated proportions or percentages* | Psychometrika 12(2), pp. 153–157 | **Peer-Reviewed** (Journal) | Sec. 2 |
| 14 | `edwards1948note` | Edwards, Allen L. (1948) | *Note on the "correction for continuity" in testing the significance of the difference between correlated proportions* | Psychometrika 13(3), pp. 185–187 | **Peer-Reviewed** (Journal) | Sec. 2 |
| 15 | `pratt1959remarks` | Pratt, John W. (1959) | *Remarks on zeros and ties in the Wilcoxon signed rank procedures* | JASA 54(287), pp. 655–667 | **Peer-Reviewed** (Journal) | Sec. 2 |
| 16 | `holm1979simple` | Holm, Sture (1979) | *A simple sequentially rejective multiple test procedure* | Scand. J. Stat. 6(2), pp. 65–70 | **Peer-Reviewed** (Journal) | Sec. 2 |
| 17 | `efron1993introduction` | Efron & Tibshirani (1993) | *An Introduction to the Bootstrap* | Chapman & Hall/CRC | **Peer-Reviewed** (Monograph) | Sec. 2 |

---

## 3. End-to-End Numerical & Raw-Ledger Verification Across All 27 Strata

Every statistic in [main.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/main.tex), `paper/sections/01–08.tex`, and `paper/tables/table1–table6.tex` was cross-checked against both [final_manuscript_stats_v1.json](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/final_manuscript_stats_v1.json) and direct recomputation from the raw ledgers ([evaluation_records.jsonl](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl), [transition_records_1700.jsonl](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/transition_records_1700.jsonl), [manifest_1700.json](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/manifest_1700.json), and pilot [evaluation_records.jsonl](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl)).

### 3.1 Correction of Four Prose Cohen's $d_z$ Values in `05_empirical_results.tex`
During the cross-check between [05_empirical_results.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/05_empirical_results.tex) and `final_manuscript_stats_v1.json` / `table2`–`table3`, four prose Cohen's $d_z$ values in Section 05 were found to reflect outdated independent-SD values rather than the paired difference $d_z = \bar{\Delta} / s_{\Delta}$ values printed in Tables 2 and 3. All four were corrected in `05_empirical_results.tex` to match `final_manuscript_stats_v1.json` and raw-ledger recomputations exactly:
- **Complete Evidence Pool ($n = 1{,}111$):** Corrected prose from `$d_z = +0.2896$` (EM) and `$d_z = +0.3766$` ($F_1$) to **`$d_z = +0.2801$`** (EM) and **`$d_z = +0.3664$`** ($F_1$).
- **Promoted ($n = 380$):** Corrected prose $F_1$ $d_z$ from `$+1.0592$` to **`$+1.0614$`**.
- **Demoted ($n = 34$):** Corrected prose $F_1$ $d_z$ from `$-1.1685$` to **`$-1.2308$`**.

### 3.2 Complete-Pool Topology Transition Breakdown ($833 + 278 = 1{,}111$)
Recomputed directly from `transition_records_1700.jsonl` and verified across Section 02, Section 05, Section 06, and Table 4 Notes:
- **Complete-Pool Bridge Queries ($n = 833$):**
  - `\textsc{Promoted}`: $231$ ($27.73\%$)
  - `\textsc{Already\_Saturated}`: $450$ ($54.02\%$)
  - `\textsc{Unrecovered}`: $118$ ($14.17\%$)
  - `\textsc{Demoted}`: $34$ ($4.08\%$)
  - Sum: $231 + 450 + 118 + 34 = 833$ ($100.00\%$).
- **Complete-Pool Comparison Queries ($n = 278$):**
  - `\textsc{Promoted}`: $149$ ($53.60\%$)
  - `\textsc{Already\_Saturated}`: $116$ ($41.73\%$)
  - `\textsc{Unrecovered}`: $13$ ($4.68\%$)
  - `\textsc{Demoted}`: $0$ ($0.00\%$)
  - Sum: $149 + 116 + 13 + 0 = 278$ ($100.00\%$).

### 3.3 Master Verification Summary of All 27 Statistical Strata

| Table / Family | Stratum | $n$ | No-CE EM | CE EM | $\Delta\text{EM}$ [95% CI] | EM $p_{\text{HB}}$ | EM $d_z$ | No-CE $F_1$ | CE $F_1$ | $\Delta F_1$ [95% CI] | $F_1$ $p_{\text{HB}}$ | $F_1$ $d_z$ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Table 1 (Fam 1, $m=2$)** | Overall Benchmark | 1,700 | 32.00% | 40.12% | +8.12 pp [+6.41, +9.82] | $3.52 \times 10^{-20}$ | +0.2232 | 40.94% | 51.46% | +10.52 pp [+8.75, +12.16] | $8.53 \times 10^{-29}$ | +0.2925 |
| **Table 2A (Fam 2a, $m=2$)** | Complete Evidence Pool | 1,111 | 43.83% | 55.90% | +12.06 pp [+9.45, +14.58] | $5.30 \times 10^{-20}$ | +0.2801 | 55.52% | 70.97% | +15.45 pp [+12.99, +17.87] | $1.57 \times 10^{-28}$ | +0.3664 |
| **Table 2A (Fam 2a, $m=2$)** | Incomplete Evidence Pool | 589 | 9.68% | 10.36% | +0.68 pp [-0.51, +1.87] | 0.4240 | +0.0441 | 13.43% | 14.66% | +1.23 pp [-0.07, +2.52] | 0.0340 (Jt: 0.0680) | +0.0776 |
| **Table 2B (Fam 2b, $m=5$)** | Coverage 2/2 | 733 | 42.02% | 55.66% | +13.64 pp [+10.37, +16.92] | $3.93 \times 10^{-15}$ | +0.3030 | 53.78% | 71.87% | +18.09 pp [+15.06, +21.29] | $9.58 \times 10^{-24}$ | +0.4204 |
| **Table 2B (Fam 2b, $m=5$)** | Coverage 1/2 | 401 | 7.73% | 8.73% | +1.00 pp [-0.50, +2.49] | 0.8672 | +0.0632 | 11.97% | 13.33% | +1.36 pp [-0.11, +2.95] | 0.2011 | +0.0860 |
| **Table 2B (Fam 2b, $m=5$)** | Coverage 3/3 | 271 | 47.97% | 57.93% | +9.96 pp [+4.80, +15.13] | $5.68 \times 10^{-4}$ | +0.2406 | 59.51% | 70.87% | +11.36 pp [+6.55, +16.69] | $2.16 \times 10^{-4}$ | +0.2711 |
| **Table 2B (Fam 2b, $m=5$)** | Coverage 2/3 | 80 | 20.00% | 20.00% | +0.00 pp [-3.75, +3.75] | 1.0000 | 0.0000 | 25.29% | 26.42% | +1.12 pp [-2.62, +4.88] | 0.3236 | +0.0645 |
| **Table 2B (Fam 2b, $m=5$)** | Coverage 4/4 | 88 | 44.32% | 48.86% | +4.55 pp [-1.14, +11.36] | 0.8672 | +0.1516 | 56.46% | 62.54% | +6.08 pp [-0.58, +12.96] | 0.1374 | +0.1819 |
| **Table 3 (Fam 3, $m=5$)** | `PROMOTED` | 380 | 20.00% | 61.58% | +41.58 pp [+36.32, +46.58] | $3.14 \times 10^{-43}$ | +0.8164 | 26.83% | 76.97% | +50.14 pp [+45.08, +54.76] | $3.99 \times 10^{-46}$ | +1.0614 |
| **Table 3 (Fam 3, $m=5$)** | `ALREADY_SATURATED` | 566 | 64.49% | 61.84% | -2.65 pp [-4.77, -0.53] | 0.05002 | -0.1071 | 80.32% | 78.70% | -1.62 pp [-2.97, -0.22] | 0.1013 | -0.0959 |
| **Table 3 (Fam 3, $m=5$)** | `UNRECOVERED` | 131 | 18.32% | 22.14% | +3.82 pp [-0.76, +8.40] | 0.3594 | +0.1466 | 23.70% | 30.60% | +6.89 pp [+2.34, +11.63] | 0.0308 (Jt: 0.0617) | +0.2499 |
| **Table 3 (Fam 3, $m=5$)** | `DEMOTED` | 34 | 64.71% | 23.53% | -41.18 pp [-58.82, -26.47] | $4.88 \times 10^{-4}$ | -0.8243 | 86.07% | 30.94% | -55.13 pp [-70.22, -40.74] | $2.04 \times 10^{-5}$ | -1.2308 |
| **Table 3 (Fam 3, $m=5$)** | `INCOMPLETE_POOL` | 589 | 9.68% | 10.36% | +0.68 pp [-0.51, +1.87] | 0.4240 | +0.0441 | 13.43% | 14.66% | +1.23 pp [-0.07, +2.52] | 0.0680 | +0.0776 |
| **Table 4A (Fam 4a, $m=2$)** | Bridge Questions | 1,358 | 30.78% | 36.30% | +5.52 pp [+3.83, +7.29] | $4.57 \times 10^{-9}$ | +0.1604 | 40.26% | 48.27% | +8.01 pp [+6.27, +9.75] | $4.20 \times 10^{-16}$ | +0.2372 |
| **Table 4A (Fam 4a, $m=2$)** | Comparison Questions | 342 | 36.84% | 55.26% | +18.42 pp [+14.04, +22.81] | $1.75 \times 10^{-15}$ | +0.4414 | 43.64% | 64.13% | +20.49 pp [+16.02, +24.92] | $4.20 \times 10^{-16}$ | +0.4853 |
| **Table 4B (Fam 4b, $m=3$)** | 2-Hop Evidence Units | 1,145 | 29.78% | 38.78% | +9.00 pp [+6.81, +11.18] | $3.45 \times 10^{-15}$ | +0.2378 | 38.80% | 50.77% | +11.97 pp [+9.83, +14.06] | $2.18 \times 10^{-23}$ | +0.3261 |
| **Table 4B (Fam 4b, $m=3$)** | 3-Hop Evidence Units | 408 | 36.52% | 43.14% | +6.62 pp [+3.19, +10.05] | $3.96 \times 10^{-4}$ | +0.1903 | 45.43% | 53.42% | +7.99 pp [+4.57, +11.60] | $3.53 \times 10^{-5}$ | +0.2253 |
| **Table 4B (Fam 4b, $m=3$)** | 4+-Hop Evidence Units | 147 | 36.73% | 42.18% | +5.44 pp [+0.68, +10.20] | 0.0386 | +0.1934 | 45.14% | 51.43% | +6.29 pp [+1.57, +10.99] | 0.0100 | +0.2042 |
| **Table 4C (Fam 4c, $m=6$)** | 2-Hop Bridge | 882 | 27.32% | 32.99% | +5.67 pp [+3.29, +8.05] | $1.57 \times 10^{-5}$ | +0.1596 | 36.90% | 45.73% | +8.83 pp [+6.66, +11.02] | $7.10 \times 10^{-12}$ | +0.2608 |
| **Table 4C (Fam 4c, $m=6$)** | 2-Hop Comparison | 263 | 38.02% | 58.17% | +20.15 pp [+15.20, +25.86] | $7.14 \times 10^{-13}$ | +0.4693 | 45.15% | 67.65% | +22.50 pp [+17.34, +28.01] | $2.10 \times 10^{-13}$ | +0.5180 |
| **Table 4C (Fam 4c, $m=6$)** | 3-Hop Bridge | 352 | 36.93% | 42.61% | +5.68 pp [+2.27, +9.38] | 0.0115 | +0.1665 | 46.36% | 53.52% | +7.16 pp [+3.60, +10.74] | 0.0013 | +0.2050 |
| **Table 4C (Fam 4c, $m=6$)** | 3-Hop Comparison | 56 | 33.93% | 46.43% | +12.50 pp [+1.79, +23.21] | 0.1172 | +0.3252 | 39.58% | 52.80% | +13.21 pp [+3.21, +23.21] | 0.0349 | +0.3426 |
| **Table 4C (Fam 4c, $m=6$)** | 4+-Hop Bridge | 124 | 37.90% | 41.94% | +4.03 pp [-0.81, +8.87] | 0.3594 | +0.1508 | 46.79% | 51.43% | +4.64 pp [-0.45, +9.85] | 0.0914 | +0.1555 |
| **Table 4C (Fam 4c, $m=6$)** | 4+-Hop Comparison | 23 | 30.43% | 43.48% | +13.04 pp [+0.00, +26.09] | 0.3594 | +0.3788 | 36.23% | 51.45% | +15.22 pp [+4.35, +30.43] | 0.0914 | +0.4330 |
| **Table 5 (Fam 5, $m=3$)** | `DIFFERENT_TOP_N_SET` | 1,603 | 31.75% | 40.36% | +8.61 pp [+6.74, +10.42] | $4.52 \times 10^{-20}$ | +0.2322 | 40.23% | 51.40% | +11.18 pp [+9.28, +12.94] | $7.49 \times 10^{-29}$ | +0.3032 |
| **Table 5 (Fam 5, $m=3$)** | `REORDERED_ONLY` | 93 | 36.56% | 36.56% | +0.00 pp [-4.30, +4.30] | 1.0000 | 0.0000 | 52.26% | 51.95% | -0.31 pp [-2.57, +1.59] | 1.0000 | -0.0301 |
| **Table 5 (Fam 5, $m=3$)** | `EXACT_ORDER_TIE` | 4 | 25.00% | 25.00% | +0.00 pp [+0.00, +0.00] | 1.0000 | undefined | 63.09% | 63.09% | +0.00 pp [+0.00, +0.00] | 1.0000 | undefined |

---

## 4. Statistical & Scientific Language Calibration Audit

All claims across the Abstract and Sections 01–08 were audited against four scientific calibration standards:
1. **Post-Reranking Observational Decompositions:** `PROMOTED`, `DEMOTED`, `ALREADY_SATURATED`, `UNRECOVERED`, `DIFFERENT_TOP_N_SET`, `REORDERED_ONLY`, and `EXACT_ORDER_TIE` are consistently framed as observational decompositions conditional on post-reranking document movement across the top-$5$ boundary, never as independently randomized causal arms (explicitly stated in the Abstract, Section 1.2, Section 3.5, Section 5.3, Section 6, Section 7.1, Section 8, and Table 3 Methodological Note).
2. **Mechanistic Hypothesis Framing:** Explanations regarding latent second-hop entities on Bridge queries and full attention coverage across $N = 5$ documents are explicitly framed as hypotheses consistent with empirical observations rather than directly proven internal mechanisms (Section 6 opening paragraph, Section 6.1, Section 6.2).
3. **Non-Equivalence & Scope-Bounded Null Framing:** Inconclusive/null findings (`Incomplete Evidence Pool` EM $p_{\text{HB}} = 0.4240$, joint $F_1$ $p_{\text{HB,Jt}} = 0.0680$; `ALREADY_SATURATED` EM $p_{\text{HB}} = 0.05002$; `REORDERED_ONLY` EM $p_{\text{HB}} = 1.0000$, 95% CI $[-4.30, +4.30]\text{ pp}$) are explicitly described as absence of statistically significant improvement / inconclusive evidence rather than proof of an exact zero effect, and `REORDERED_ONLY` is strictly scoped to $N = 5$ documents and `gemini-3.8-flash` rather than a refutation of long-context positional biases ($N \ge 20$).
4. **Exploratory Pilot Distinction:** Pilot observations ($N = 50$, $36/100$ ceiling collisions at $124$ tokens from inferred thinking-token accounting, and the $-16.67\text{ pp}$ `ALREADY_SATURATED` EM difference on $n = 18$) are consistently labeled exploratory and distinguished from the directly measured Confirmatory Evaluation ($N = 1{,}700$).

---

## 5. Two-Column Float Formatting & LaTeX Compilation Status

1. **Two-Column Table Width & Float Placement:** All six tables (`table1_overall_benchmark.tex` through `table6_telemetry_and_truncation.tex`) generated by [scripts/generate_sprint10_tables.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/generate_sprint10_tables.py) use `\begin{table*}[t] ... \end{table*}` and wrap every wide `tabular*` block in `\resizebox{\textwidth}{!}{% ... }` so no table can overflow or clip two-column margins.
2. **Local LaTeX Binary Check:** A full scan of `PATH` and standard Windows TeX installation directories (`C:\texlive`, `C:\miktex`, `C:\Program Files*`, `AppData\Local\Programs*`) via [scripts/build_submission_package.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/build_submission_package.py) confirmed that **no local TeX compiler binary (`pdflatex`, `bibtex`, `latexmk`, `xelatex`, `lualatex`, `tectonic`) is installed on this Windows host**. In accordance with strict honesty rules, no PDF compilation was fabricated; instead, an automated static LaTeX syntax, brace/math/environment balance, cross-reference (`48` labels, `20` resolved `\ref` targets), citation (`17` BibTeX keys, `17` resolved citation keys), and table-width audit was executed (`0` errors) and all source files were packaged into `paper/arxiv_submission_package.zip`.

---

## 6. Cryptographic SHA-256 Verification of All Frozen Artifacts

Every one of the 11 frozen research artifacts in [frozen_artifact_inventory.json](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/frozen_artifact_inventory.json), plus [final_manuscript_stats_v1.json](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/final_manuscript_stats_v1.json) and the 4 digests printed in [08_conclusion.tex](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/08_conclusion.tex#L21-L26), was recomputed from live disk bytes:

| # | Artifact Role | Relative Path | Expected & Live Disk SHA-256 Digest | Status |
| :-: | :--- | :--- | :--- | :-: |
| 1 | `corpus_documents` | `data/dataset_preparation/corpus/corpus_documents.jsonl` | `20906d9c48878c9a2ccd2071a79747a6ad389f184e42fb8f14aa84f15351a668` | **EXACT MATCH** |
| 2 | `required_evidence` | `data/dataset_preparation/evidence/required_evidence.jsonl` | `6ce86e1276dff2f1be97cf349cd26f13e20925b90ead722e1dd6be592bc42e6b` | **EXACT MATCH** |
| 3 | `pilot_manifest` | `data/pilot/pilot_manifest.json` | `069fccbfb35d5388d2c38ba22ffbcc915597727030098a6346a123a6239ee641` | **EXACT MATCH** |
| 4 | `pilot_evaluation_records` | `data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl` | `510a5b2bbdaf1f3db1b1811a0af0142f91619c951f25d9e6ff2a4538bda7fb84` | **EXACT MATCH** |
| 5 | `confirmatory_manifest` | `data/experiments/confirmatory_1700/manifest_1700.json` | `a50e172e2a80eb3cc511a579c7c9bc71fe968292d3f5324fbdcc47f0b133d51f` | **EXACT MATCH** |
| 6 | `confirmatory_transition_records` | `data/experiments/confirmatory_1700/transition_records_1700.jsonl` | `23ce3edd0fea27eac96ffe98d92b2dda4b581f1560810b43edf0b746b0e832d5` | **EXACT MATCH** |
| 7 | `confirmatory_run_config` | `data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_config.json` | `83058cd2386871fdf302fdd3e489d5164071eb669e9c5260bb90c9fabc1e702b` | **EXACT MATCH** |
| 8 | `confirmatory_run_manifest` | `data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_manifest.json` | `2021ae10f5a42bbbd3243bce8fc113d6d0f16e565aba9b884c96d6552f7b5b03` | **EXACT MATCH** |
| 9 | `confirmatory_evaluation_records` | `data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl` | `2793decfcbc6be1a0a703b9db7c8f13268f7a973a5574088fbc6ee99d22c276b` | **EXACT MATCH** |
| 10 | `confirmatory_final_stats` | `data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json` | `09b69017dffef5064d5a90450ef6b62aeddfeb442e6a539a453bfb40bf79e69b` | **EXACT MATCH** |
| 11 | `pre_manuscript_audit_report` | `docs/audits/pre_manuscript_audit_20261030.md` | `8058bc061dadf85a93c94a4100b11740c0a685b6fa8c191b72941ab6d0214ca6` | **EXACT MATCH** |
| 12 | `final_manuscript_stats_v1` | `data/experiments/confirmatory_1700/final_manuscript_stats_v1.json` | `1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68` | **EXACT MATCH** |
