# Sprint 11.1 — Telemetry Ledger Provenance Verification, LaTeX `\label`/`\ref` Resolution, and Full Repository Test Suite Report

**Research Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*
**Scope:** Independent telemetry ledger recomputation (`evaluation_records.jsonl` for Confirmatory $N=1,700$ and Exploratory Pilot $N=50$), alignment of `table6_telemetry_and_truncation.tex` with Sections 04 and 06, full `\label{...}` / `\ref{...}` resolution across Tables 1–6, Figures 1–6, and Sections 03–07, and test suite verification (`tests/test_sprint11_results_and_discussion.py`).
**Execution Mode:** 100% offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), zero external API calls, \$0.00 spend, zero modifications to frozen artifacts, no automatic git commits.

---

## 1. Task 1 — Independent Telemetry Ledger Recomputations & Alignment

### 1.1 Confirmatory Evaluation ($N = 1,700$ Valid Pairs, $3,400$ Reconciled Branches)
Directly computed from `data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl` (with the 18 empty visible answers recorded as `null` mapped to `0` completion tokens, and sample standard deviation $ddof = 1$):

| Telemetry Metric | Total | Mean | Sample SD ($ddof=1$) | Median | IQR ($[Q_{25}, Q_{75}]$) | 99th Percentile | Min–Max Range |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `prompt_tokens` | $2,455,785$ | $722.2897$ ($722.29$ / $722.3$) | $162.2242$ ($162.22$ / $162.2$) | $708.0$ | $[604.75, 818.0]$ | $1172.02$ | $305\text{--}1443$ |
| `completion_tokens` | $12,411$ | $3.6503$ ($3.65$) | $3.1141$ ($3.11$) | $3.0$ | $[3.0, 3.0]$ | $15.0$ | $0\text{--}51$ |
| `thinking_tokens` | $782,227$ | $230.0668$ ($230.07$) | $204.8586$ ($204.86$) | $162.0$ | $[109.0, 248.0]$ | $982.0$ | $45\text{--}984$ |
| `total_tokens` | $3,250,423$ | $956.0068$ | $258.5999$ | $893.5$ | $[774.0, 1068.0]$ | $1744.01$ | $392\text{--}2175$ |

* **Exact additive identity:** $2,455,785 + 12,411 + 782,227 = 3,250,423$.
* **Consistency alignment:** Updated `scripts/generate_sprint10_tables.py` and regenerated `paper/tables/table6_telemetry_and_truncation.tex` so that the Thinking Tokens row explicitly reports the ledger-verified sample SD and median (`$782{,}227$ ($230.07 \pm 204.86$, Median: $162.0$, Range: $45$--$984$)`) alongside the pilot inferred thinking SD (`$11{,}545$ ($115.5 \pm 10.1$, Range: $75$--$123$)`). Sections 04 and 06 report both two-decimal and one-decimal prompt dispersion (`mean $722.29 \pm 162.22$, or $722.3 \pm 162.2$`) and match `table6_telemetry_and_truncation.tex` across every metric.

### 1.2 Exploratory Pilot ($N = 50$ Valid Pairs, $100$ Branches) & `ALREADY_SATURATED` Verification
Directly computed from `data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl`:

* **Token totals:** `prompt_tokens` $= 72,729$ (mean $727.29 \pm 151.39$), `completion_tokens` $= 294$ (mean $2.94 \pm 1.75$), inferred `thinking_tokens` $= \text{total} - \text{prompt} - \text{completion} = 11,545$ (mean $115.45 \pm 10.10$, range $75\text{--}123$), `total_tokens` $= 84,568$ ($72,729 + 294 + 11,545 = 84,568$).
* **Output ceiling collisions:** Exactly $36 / 100$ branches ($36.0\%$, $15$ No-CE and $21$ CE) hit the observed $124$-token total output ceiling ($\text{total\_tokens} - \text{prompt\_tokens} = 124$) under $\text{max\_tokens} = 128$.
* **Reproducibility of Pilot `ALREADY_SATURATED` $\Delta\text{EM} = -16.67\text{ pp}$:** All $50$ pilot query IDs are present in the frozen `data/experiments/confirmatory_1700/transition_records_1700.jsonl` artifact (deterministic BM25 $K=20$ and Cross-Encoder `ms-marco-MiniLM-L-6-v2` $N=5$ transition categories). Joining the $50$ pilot evaluation records with `transition_records_1700.jsonl` yields $n = 18$ `ALREADY_SATURATED` pilot queries with mean No-CE EM $= 61.11\%$ ($11/18$), mean CE EM $= 44.44\%$ ($8/18$), and paired $\Delta\text{EM} = -3/18 = -16.6667\text{ pp}$ ($-16.67\text{ pp}$). An automated assertion in `test_telemetry_values_recomputed_from_raw_ledgers()` now proves this directly from the frozen files on disk.

---

## 2. Task 2 — LaTeX `\label{...}` and `\ref{...}` Resolution (Tables 1–6, Figures 1–6, Sections 03–07)

All 6 publication tables and all 6 publication figures are placed and referenced across `paper/sections/03_problem_formulation.tex` through `07_limitations_and_validity.tex` with zero unresolved or mismatched references:

| Element | File Defined | `\label{...}` | Referenced In (`\ref{...}`) |
| :--- | :--- | :--- | :--- |
| **Table 1** | `paper/tables/table1_overall_benchmark.tex` | `tab:overall_benchmark` | `05_empirical_results.tex` |
| **Table 2** | `paper/tables/table2_evidence_coverage.tex` | `tab:evidence_coverage` | `05_empirical_results.tex` (×2) |
| **Table 3** | `paper/tables/table3_transition_categories.tex` | `tab:transition_categories` | `05_empirical_results.tex` (×2), `06_mechanistic_and_truncation_analysis.tex` |
| **Table 4** | `paper/tables/table4_question_topology.tex` | `tab:question_topology` | `05_empirical_results.tex` |
| **Table 5** | `paper/tables/table5_context_change.tex` | `tab:context_change` | `05_empirical_results.tex`, `06_mechanistic_and_truncation_analysis.tex` |
| **Table 6** | `paper/tables/table6_telemetry_and_truncation.tex` | `tab:telemetry_and_truncation` | `06_mechanistic_and_truncation_analysis.tex` |
| **Figure 1** | `paper/sections/03_problem_formulation.tex` | `fig:pipeline` | `03_problem_formulation.tex` |
| **Figure 2** | `paper/sections/05_empirical_results.tex` | `fig:overall_paired` | `05_empirical_results.tex` |
| **Figure 3** | `paper/sections/05_empirical_results.tex` | `fig:coverage` | `05_empirical_results.tex` |
| **Figure 4** | `paper/sections/05_empirical_results.tex` | `fig:forest` | `05_empirical_results.tex` |
| **Figure 5** | `paper/sections/05_empirical_results.tex` | `fig:topology` | `05_empirical_results.tex` |
| **Figure 6** | `paper/sections/06_mechanistic_and_truncation_analysis.tex` | `fig:thinking_tokens` | `06_mechanistic_and_truncation_analysis.tex` |

All section/subsection cross-references (`sec:empirical_results`, `subsec:results_coverage`, `sec:limitations`) also resolve cleanly to defined labels.

---

## 3. Task 3 — Test Suite Verification & Immutable Artifact Checksums

### 3.1 Additions to `tests/test_sprint11_results_and_discussion.py`
1. Updated `BAD_QUERY_IDS` to include all four historical erroneous query IDs (`5a8286a15542994ebcfad595`, `5abbc9385542992f0dc3eb5b`, `5a7736bc554299373536021a`, `5a84b2995542994c784dda10`).
2. Added `test_telemetry_values_recomputed_from_raw_ledgers()` to recompute confirmatory ($3,400$ branches) and pilot ($100$ branches) token totals, means, sample SDs, medians, IQRs, 99th percentile, $36/100$ pilot ceiling rate, and the pilot `ALREADY_SATURATED` $\Delta\text{EM} = -16.67\text{ pp}$ directly from the frozen `.jsonl` ledgers and assert consistency across `04_experimental_setup.tex`, `06_mechanistic_and_truncation_analysis.tex`, and `table6_telemetry_and_truncation.tex`.
3. Added `test_all_table_and_figure_refs_resolve()` verifying that all 6 table labels (`tab:*`), all 6 figure labels (`fig:*`), and all `\ref{...}` tags across `paper/tables/*.tex` and `paper/sections/03–07.tex` resolve cleanly.
4. Added `test_frozen_inventory_and_stats_immutable()` verifying all 11 SHA-256 digests in `frozen_artifact_inventory.json` and `final_manuscript_stats_v1.json`.

### 3.2 Full Offline Repository Test Suite Execution
Command executed:
```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; pytest -v
```
* **Result:** `322 passed, 1 skipped, 0 failed, 0 errors in 28.42s` (17/17 tests passing in `tests/test_sprint11_results_and_discussion.py`, 58/58 passing in `tests/test_sprint10_tables_and_methods.py`).
* **Immutability verification:** All 11 SHA-256 checksums in `data/experiments/confirmatory_1700/frozen_artifact_inventory.json` and `final_manuscript_stats_v1.json` (`1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68`) remain 100% unmodified.
