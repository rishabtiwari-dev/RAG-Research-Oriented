# Publication Tables & Methods Sections: Verification and Remediation Report

**Research Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*
**Scope:** Audit and remediation of `scripts/generate_sprint10_tables.py`, `paper/tables/table1-6*.tex`, `paper/sections/03-04*.tex`, this report, and `tests/test_sprint10_tables_and_methods.py`.
**Execution mode:** 100% offline, $0.00 spend, no git commits or pushes.
**Supersedes:** the previous version of this report, which contained fabricated checksums and incorrect Table 5 claims (see §1).

---

## 1. Discrepancies found and corrected

### 1.1 Table 5: REORDERED_ONLY vs. EXACT_ORDER_TIE
The previous report stated that REORDERED_ONLY (n = 93) had 0 wins, 0 losses, CI [0.00, 0.00] and undefined d_z. That was wrong. True values from `final_manuscript_stats_v1.json`:

| Stratum | n | EM CE wins / No-CE wins / ties | ΔEM (95% CI) | EM raw p | EM d_z | ΔF1 (95% CI) | F1 raw p | F1 d_z | Bootstrap degenerate |
| :--- | ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| DIFFERENT_TOP_N_SET | 1,603 | 185 / 47 / 1,371 | +8.61 pp [+6.74, +10.42] | 1.51e-20 | +0.2322 | +11.18 pp [+9.28, +12.94] | 2.50e-29 | +0.3032 | no |
| REORDERED_ONLY | 93 | 2 / 2 / 89 | +0.00 pp [-4.30, +4.30] | 1.0000 | 0.0000 | -0.31 pp [-2.57, +1.59] | 0.5629 | -0.0301 | no |
| EXACT_ORDER_TIE | 4 | 0 / 0 / 4 | +0.00 pp [+0.00, +0.00] | 1.0000 | undefined | +0.00 pp [+0.00, +0.00] | 1.0000 | undefined | yes |

Only EXACT_ORDER_TIE is degenerate. Note: the audit request quoted REORDERED_ONLY F1 d_z = -0.0298. The authoritative JSON value is **-0.030100** (-0.0301 at 4 d.p.), so the table and tests use -0.0301.

**Root cause.** The previous generator hard-coded Table 5 as literal strings, and many literals disagreed with the JSON (e.g. EXACT_ORDER_TIE No-CE EM printed as 50.00% vs. true 25.00%; REORDERED_ONLY No-CE F1 48.06% vs. true 52.26%; DIFFERENT_TOP_N_SET No-CE EM 31.63% vs. true 31.75%). The `.tex` category labels were already canonical; the invented aliases (two non-canonical names) appeared only in the old report and old tests. They are now removed and a test forbids them.

### 1.2 Wider hard-coding problem found during the audit
The audit showed the old generator hard-coded nearly all of Tables 1-5. Comparing against the JSON (and independently against the raw ledgers) found wrong means in Tables 2-5. Example: complete-pool No-CE/CE EM was printed as 43.11% / 55.18% but is **43.83% / 55.90%**; incomplete-pool No-CE/CE EM printed as 11.04% / 11.71% but is **9.68% / 10.36%**. Table 4 Panel C p_HB values for 3-Hop Bridge/Comparison were printed as 0.0087 / 0.0781 but the partition-aligned values are 0.0115 / 0.1172. Table 4 also omitted the 4+-Hop Bridge and Comparison cells. The deltas and CIs happened to be right, but the means were not. Every stratum is now generated programmatically from the JSON and the independent ledger recomputation (n, No-CE and CE means) agrees with the JSON.

### 1.3 Other corrections
* **Table 2 Panel B** is not an exhaustive partition: its five strata (733 + 401 + 271 + 80 + 88) cover **1,573** of 1,700 queries. The caption now says so (the old caption implied exhaustiveness).
* **Table 4 note** claimed gains were significant at all hop levels and used hard-coded promotion counts; both were replaced (promotion/demotion counts recomputed from the frozen transition ledger).
* **Table 5 note** said results "prove" reranker value stems exclusively from document recovery. Replaced with a non-overclaiming statement (REORDERED_ONLY intervals contain zero, which is compatible with a null effect but not proof of equivalence at n = 93).
* **Table 6 / Section 04:** removed an unsupported "Estimated 64.0%" pilot STOP rate and an unsupported "free-tier development quota ($0.00)" claim; the caption no longer says truncation was "completely eradicated" (2 of 3,400 branches still hit MAX_TOKENS). The pilot ceiling hits are now split by branch (15 No-CE, 21 CE) instead of an unverifiable query list.
* **Token dispersion:** the SDs previously printed (prompt ±153.9, completion ±2.45, thinking ±188.7, and pilot SDs) were not reproducible from the ledger. Recomputed from the frozen ledger (sample SD, 3,400 branches, 18 empty-answer branches counted as 0 completion tokens): prompt 722.3 ± 162.2, completion 3.65 ± 3.11, thinking 230.07 ± 204.86. Pilot: prompt 727.3 ± 151.4, completion 2.94 ± 1.75. Totals, medians, IQRs and ranges were already correct.
* **Section 04** now includes: PCG64(seed 42) paired percentile bootstrap with MC SE ≈ ±0.05 pp (±0.0527 EM, ±0.0521 F1); the exact reconciliation 770 + 1 + 2,638 = 3,409 logged calls vs. 3,400 evaluated branches; inferred pilot thinking tokens (total − prompt − completion, max_tokens = 128) vs. recorded confirmatory `thoughts_token_count` / `finish_reason` (max_tokens = 1,024); and a three-way cost disclosure (local estimate / spending-cap observation / provider-billed unverified).

---

## 2. Verified SHA-256 checksums (frozen artifacts)

Recomputed from disk and compared with `data/experiments/confirmatory_1700/frozen_artifact_inventory.json`. **The SHA-256 values and paths printed in the previous version of this report were fabricated and are replaced below.** All 11 match the inventory.

| Role | Path | SHA-256 | Status |
| :--- | :--- | :--- | :--- |
| corpus_documents | `data/dataset_preparation/corpus/corpus_documents.jsonl` | `20906d9c48878c9a2ccd2071a79747a6ad389f184e42fb8f14aa84f15351a668` | MATCH |
| required_evidence | `data/dataset_preparation/evidence/required_evidence.jsonl` | `6ce86e1276dff2f1be97cf349cd26f13e20925b90ead722e1dd6be592bc42e6b` | MATCH |
| pilot_manifest | `data/pilot/pilot_manifest.json` | `069fccbfb35d5388d2c38ba22ffbcc915597727030098a6346a123a6239ee641` | MATCH |
| pilot_evaluation_records | `data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl` | `510a5b2bbdaf1f3db1b1811a0af0142f91619c951f25d9e6ff2a4538bda7fb84` | MATCH |
| confirmatory_manifest | `data/experiments/confirmatory_1700/manifest_1700.json` | `a50e172e2a80eb3cc511a579c7c9bc71fe968292d3f5324fbdcc47f0b133d51f` | MATCH |
| confirmatory_transition_records | `data/experiments/confirmatory_1700/transition_records_1700.jsonl` | `23ce3edd0fea27eac96ffe98d92b2dda4b581f1560810b43edf0b746b0e832d5` | MATCH |
| confirmatory_run_config | `data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_config.json` | `83058cd2386871fdf302fdd3e489d5164071eb669e9c5260bb90c9fabc1e702b` | MATCH |
| confirmatory_run_manifest | `data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/run_manifest.json` | `2021ae10f5a42bbbd3243bce8fc113d6d0f16e565aba9b884c96d6552f7b5b03` | MATCH |
| confirmatory_evaluation_records | `data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900/evaluation_records.jsonl` | `2793decfcbc6be1a0a703b9db7c8f13268f7a973a5574088fbc6ee99d22c276b` | MATCH |
| confirmatory_final_stats | `data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json` | `09b69017dffef5064d5a90450ef6b62aeddfeb442e6a539a453bfb40bf79e69b` | MATCH |
| pre_manuscript_audit_report | `docs/audits/pre_manuscript_audit_20261030.md` | `8058bc061dadf85a93c94a4100b11740c0a685b6fa8c191b72941ab6d0214ca6` | MATCH |

Also verified (not in the 11-file inventory; immutable by policy): `data/experiments/confirmatory_1700/final_manuscript_stats_v1.json` → `1a6187ae70a6a330c0eaa5286210032a4c8e99fdf25bb6b46e289d64b4e43e68`.

Manifest fingerprint `3ca604fb85a444bd83eaa7173a3124986cf6bfed9c7b11129e08a7c1f31b3ca2`; confirmatory configuration fingerprint `184e9d8dd2db2dafd08994cd0f4e8b56bbf94b12d5c939b508009bd58508dd1f`; pilot configuration fingerprint `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`.

---

## 3. Primary results (all values from `final_manuscript_stats_v1.json`)

* **Exact Match:** No-CE 32.00%, CE 40.12%, Δ = +8.12 pp [+6.41, +9.82], d_z = +0.2232, 187 CE wins / 49 No-CE wins, exact McNemar raw p = 3.52e-20.
* **Token F1:** No-CE 40.94%, CE 51.46%, Δ = +10.52 pp [+8.75, +12.16], d_z = +0.2925, 283 / 75, Pratt-Wilcoxon raw p = 4.27e-29, Holm-adjusted p = 8.53e-29.
* **Pool completeness (partition-aligned):** complete pool n = 1,111 (EM 43.83% → 55.90%, Δ +12.06 pp); incomplete pool n = 589 (EM 9.68% → 10.36%, Δ +0.68 pp [-0.51, +1.87], p_HB = 0.4240).

---

## 4. Verification results

* `pytest tests/test_sprint10_tables_and_methods.py -v`: **58 passed** (0 failed). This includes one parametrized test for each of the 26 secondary strata plus the primary stratum (27 total), which assert the exact n, means, deltas, CIs, raw p, partition-aligned p_HB, win/loss/tie counts and d_z in the `.tex` tables; 11 per-artifact SHA-256 tests (disk vs. inventory vs. this report); and the REORDERED_ONLY `[-4.30, +4.30]` / `[-2.57, +1.59]` checks.
* Full offline suite (`$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; pytest -v`): **305 passed, 1 skipped, 0 failed, 0 errors**, 1 third-party Pydantic deprecation warning.
* Frozen-artifact hashes re-verified after all edits: 11/11 match the inventory, and `final_manuscript_stats_v1.json` is unchanged.

## 5. Limitations of this verification

* The expected-string formatters in the tests are written independently of the generator, but both read the same JSON. The JSON itself was independently cross-checked against the raw ledgers only for n, No-CE and CE means in the primary, pool-completeness and context-change strata and the ledger-derived telemetry; p-values and CIs were not re-derived here (that was the scope of earlier statistical verification).
* The LaTeX was checked structurally (balanced environments, booktabs, math-delimiter parity) but was not compiled, since no TeX toolchain was used.
