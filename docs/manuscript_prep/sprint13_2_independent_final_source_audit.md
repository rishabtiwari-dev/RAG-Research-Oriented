# Sprint 13.2 Independent Final Working-Tree Source Audit

**Manuscript Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*  
**Author:** Rishab Nitin Tiwari (Independent Researcher, Pune, Maharashtra, India — `rishi250111256@gmail.com`)  
**Audit Date:** 2026-11-06  
**Submission Archive:** [`paper/arxiv_submission_package.zip`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/arxiv_submission_package.zip)  
- **Authoritative Byte Size:** `715,434` bytes (`23` packaged files including `main.bbl`, LF-normalized `.tex`/`.bib`/`.bbl` sources)  
- **Authoritative SHA-256 Digest:** `e0e0b0bdb047f9fc424cc83383252f63ca012a5732d63b07878c2eaa154afb93`

---

## 1. Task 1 Verification — Exact EM-Tie Decomposition Arithmetic (`75.65%` vs. `86.12%`)

All query-level Exact Match (EM) win/loss/tie counts across the five post-reranking evidence transition categories in [`data/experiments/confirmatory_1700/final_manuscript_stats_v1.json`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/data/experiments/confirmatory_1700/final_manuscript_stats_v1.json) and [`paper/tables/table3_transition_categories.tex`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/tables/table3_transition_categories.tex) were cross-tabulated and verified:

| Regime | Transition Stratum | Queries ($n$) | Share of $N = 1{,}700$ | CE Wins ($b$) | No-CE Wins ($c$) | Net EM Wins ($b - c$) | Concordant EM Ties ($n_{00} + n_{11}$) | Within-Stratum Tie Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Non-Boundary-Crossing (Static Boundary)** | `INCOMPLETE_POOL` | $589$ | $34.65\%$ | $9$ | $5$ | $+4$ | $575$ ($523 + 52$) | $97.62\%$ ($97.6\%$) |
| **Non-Boundary-Crossing (Static Boundary)** | `ALREADY_SATURATED` | $566$ | $33.29\%$ | $10$ | $25$ | $-15$ | $531$ ($191 + 340$) | $93.82\%$ ($93.8\%$) |
| **Non-Boundary-Crossing (Static Boundary)** | `UNRECOVERED` | $131$ | $7.71\%$ | $7$ | $2$ | $+5$ | $122$ ($100 + 22$) | $93.13\%$ ($93.1\%$) |
| **Subtotal — Static-Boundary Strata** | **3 Strata Combined** | **$1{,}286$** | **$75.65\%$** | **$26$** | **$32$** | **$-6$** | **$1{,}228$** | **$95.49\%$ ($95.5\%$)** |
| **Boundary-Crossing (Dynamic Boundary)** | `PROMOTED` | $380$ | $22.35\%$ | $161$ | $3$ | $+158$ | $216$ ($143 + 73$) | $56.84\%$ |
| **Boundary-Crossing (Dynamic Boundary)** | `DEMOTED` | $34$ | $2.00\%$ | $0$ | $14$ | $-14$ | $20$ ($12 + 8$) | $58.82\%$ |
| **Subtotal — Boundary-Crossing Strata** | **2 Strata Combined** | **$414$** | **$24.35\%$** | **$161$** | **$17$** | **$+144$** | **$236$** | **$57.00\%$** |
| **Total Benchmark ($N = 1{,}700$)** | **All 5 Strata** | **$1{,}700$** | **$100.00\%$** | **$187$** | **$49$** | **$+138$ ($+8.12\text{ pp}$)** | **$1{,}464$** | **$86.12\%$ ($86.1\%$)** |

### Exact Sum Identities Verified Across All Prose Files
1. **Query Partition Identity:** $589 + 566 + 131 = 1{,}286$ static-boundary queries ($34.65\% + 33.29\% + 7.71\% = 75.65\%$) $+$ $380 + 34 = 414$ boundary-crossing queries ($22.35\% + 2.00\% = 24.35\%$) $= 1{,}700$ total queries ($100.00\%$).
2. **Concordant EM-Tie Identity:** $575 + 531 + 122 = 1{,}228$ ties (across the $1{,}286$ static-boundary queries) $+$ $216 + 20 = 236$ ties (across the $414$ boundary-crossing queries) $= 1{,}464 / 1{,}700$ total EM ties ($86.12\%$).
3. **Net Discordant Win Identity:** $+144$ net wins in boundary-crossing strata ($+158 - 14$) $- 6$ net wins in static-boundary strata ($26 - 32$) $= +138$ overall net EM wins ($187 - 49 = +138$, or $\Delta\text{EM} = +8.12\text{ pp}$).

Updated and verified in:
- [`paper/sections/01_introduction.tex`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/01_introduction.tex) (Lines 15 and 35)
- [`paper/sections/02_related_work.tex`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/02_related_work.tex) (Line 26)
- [`paper/sections/06_mechanistic_and_truncation_analysis.tex`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/06_mechanistic_and_truncation_analysis.tex) (Lines 11–17)
- [`docs/manuscript_prep/sprint12_literature_comparison_matrix.md`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/manuscript_prep/sprint12_literature_comparison_matrix.md) (Line 41)

---

## 2. Task 2 Verification — Wording Precision in [`paper/sections/04_experimental_setup.tex`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/sections/04_experimental_setup.tex)

1. **`\paragraph{Cross-Encoder Reranking.}` (Line 32):** Updated to:
   > *"The model scores each of the $20$ candidate documents independently via joint query--passage cross-attention, and the top $N = 5$ ranked candidates form the final context $\mathcal{S}_{\text{CE}}(q)$."*
   (Eliminating any ambiguity with listwise cross-document attention across all 20 passages simultaneously.)
2. **`\paragraph{Generator Model and Decoding Parameters.}` (Line 35):** Updated to:
   > *"Decoding uses fixed greedy parameters ($T = 0.0$, $\text{top\_p} = 1.0$) to eliminate decoding-time sampling variance."*

---

## 3. Task 3 Verification — Independent Working-Tree Source Audit

| Audit Check | Target Files | Verification Result | Status |
| :--- | :--- | :--- | :-: |
| Single `\begin{abstract}` & `\author{` | [`paper/main.tex`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/main.tex) | Exactly `1` `\begin{abstract}`, `1` `\end{abstract}`, and `1` `\author{` block (`Rishab Nitin Tiwari`, `Independent Researcher`, `Pune, Maharashtra, India`, `rishi250111256@gmail.com`) | **PASS** |
| BibTeX & BBL Integrity (`17` keys, zero duplicate fields, zero `and others`) | [`paper/references.bib`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/references.bib) & [`paper/main.bbl`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/main.bbl) | Exactly `17` unique keys (`yang2018hotpotqa`, `robertson2009probabilistic`, `karpukhin2020dense`, `thakur2021beir`, `lewis2020retrieval`, `nogueira2019passage`, `glass2022re2g`, `liu2024lost`, `cuconasu2024power`, `levy2026lasagna`, `seetharaman2026scaling`, `xiong2021answering`, `mcnemar1947note`, `edwards1948note`, `pratt1959remarks`, `holm1979simple`, `efron1993introduction`), `0` duplicate fields inside any entry, `0` occurrences of `and others`, pre-compiled `main.bbl` generated in `plainnat.bst` format | **PASS** |
| Complete Evidence Pool ($n = 1{,}111$) EM $p$-values | `final_manuscript_stats_v1.json`, `table2_evidence_coverage.tex`, `main.tex`, `01`, `05`, `08` | $p_{\text{raw}} = 2.65 \times 10^{-20}$ (`2.652143808538178e-20`) and Family 2a ($m = 2$) $p_{\text{HB}} = 5.30 \times 10^{-20}$ (`5.304287617076356e-20`) match across JSON, Table 2 Panel A, Abstract, Section 01, Section 05, and Section 08 | **PASS** |
| Single Unified `tabular` per `table*` Float & Compact `\twoline` Cells | [`paper/tables/table1–table6.tex`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/tables) | All 6 tables use `\begin{table*}[t]`, `\resizebox{\textwidth}{!}{% ... }`, and exactly `1` `\begin{tabular}` per float; Tables 2–5 use compact 14-column `\twoline` layout | **PASS** |
| Frozen Research Artifacts Immutability | `frozen_artifact_inventory.json` & `final_manuscript_stats_v1.json` | All 11 frozen artifacts + `final_manuscript_stats_v1.json` (`1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68`) bit-identical on disk | **PASS** |
| Rebuilt Submission Package | [`paper/arxiv_submission_package.zip`](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/paper/arxiv_submission_package.zip) | `23` files, `715,434` bytes, SHA-256 `e0e0b0bdb047f9fc424cc83383252f63ca012a5732d63b07878c2eaa154afb93` | **PASS** |
| Full Offline Test Suite | `pytest -v` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) | `348` collected, `347` passed, `1` skipped, `0` failed | **PASS** |
