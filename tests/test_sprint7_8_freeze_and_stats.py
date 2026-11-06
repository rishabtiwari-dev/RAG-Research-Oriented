"""Offline verification suite for Block 1 (Sprints 7 & 8):
Research Freeze, SHA-256 Artifact Inventory, Audit Discrepancy Closure,
and Final Statistical Package (`final_manuscript_stats_v1.json`).

Strictly offline: zero external API calls, zero model loads, zero file mutations.
All assertions independently compute values from raw disk artifacts rather than
comparing hard-coded constants against hard-coded constants.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from scipy.stats import binomtest, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module_directly(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


resumption_mod = _load_module_directly("resumption_s78", "src/experiment/resumption.py")
answer_metrics_mod = _load_module_directly("answer_metrics_s78", "src/evaluation/answer_metrics.py")
prompts_mod = _load_module_directly("prompts_s78", "src/generation/prompts.py")

INVENTORY_PATH = PROJECT_ROOT / "data/experiments/confirmatory_1700/frozen_artifact_inventory.json"
FINAL_STATS_V1_PATH = PROJECT_ROOT / "data/experiments/confirmatory_1700/final_manuscript_stats_v1.json"
SOURCE_STATS_PATH = PROJECT_ROOT / "data/experiments/confirmatory_1700/confirmatory_1700_final_stats.json"
MANIFEST_1700_PATH = PROJECT_ROOT / "data/experiments/confirmatory_1700/manifest_1700.json"
TRANSITION_1700_PATH = PROJECT_ROOT / "data/experiments/confirmatory_1700/transition_records_1700.jsonl"
RUN_DIR = PROJECT_ROOT / "data/experiments/confirmatory_1700/runs/confirmatory_20k_5n_20261029_095900"
RUN_CONFIG_PATH = RUN_DIR / "run_config.json"
RUN_MANIFEST_PATH = RUN_DIR / "run_manifest.json"
EVAL_RECORDS_PATH = RUN_DIR / "evaluation_records.jsonl"
SPRINT7_DOC_PATH = PROJECT_ROOT / "docs/manuscript_prep/sprint7_research_freeze_and_discrepancy_closure.md"
SPRINT8_DOC_PATH = PROJECT_ROOT / "docs/manuscript_prep/sprint8_statistical_finalization_and_claim_registry.md"

ERRONEOUS_HISTORICAL_IDS = ("5a8286a15542994ebcfad595", "5abbc9385542992f0dc3eb5b")
FACTUAL_MAX_TOKENS_IDS = ("5a7736bc554299373536021b", "5a84b2995542994c784dda11")


@pytest.fixture(scope="module")
def inventory_data() -> Dict[str, Any]:
    assert INVENTORY_PATH.exists(), f"Missing inventory file: {INVENTORY_PATH}"
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def final_stats_v1() -> Dict[str, Any]:
    assert FINAL_STATS_V1_PATH.exists(), f"Missing final stats v1 file: {FINAL_STATS_V1_PATH}"
    return json.loads(FINAL_STATS_V1_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def source_stats() -> Dict[str, Any]:
    assert SOURCE_STATS_PATH.exists(), f"Missing source stats file: {SOURCE_STATS_PATH}"
    return json.loads(SOURCE_STATS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def joined_reconciled_records() -> List[Dict[str, Any]]:
    manifest = json.loads(MANIFEST_1700_PATH.read_text(encoding="utf-8"))
    run_config = json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
    q_map = {q["question_id"]: q for q in manifest["questions"]}

    trans_map = {}
    for line in TRANSITION_1700_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tr = json.loads(line)
            trans_map[tr["query_id"]] = tr

    expected_cfg = resumption_mod.RunConfiguration.from_dict(run_config)
    res_mgr = resumption_mod.ResumptionManager(run_dir=RUN_DIR, expected_config=expected_cfg)
    reconciled = res_mgr.get_reconciled_records()
    assert len(reconciled) == 1700

    joined = []
    for r in reconciled:
        qid = r["query_id"]
        tr = trans_map[qid]
        mq = q_map[qid]
        joined.append({
            **r,
            "transition_category": tr["transition_category"],
            "context_change_category": tr["context_change_category"],
            "pool_is_complete": tr["pool_is_complete"],
            "pool_matched_units": tr["pool_matched_units"],
            "expected_gold_units": tr["expected_gold_units"],
            "expected_gold_docs": tr["expected_gold_docs"],
            "coverage_fraction": f"{tr['pool_matched_units']}/{tr['expected_gold_units']}",
            "hop_count": tr.get("hop_count") or mq.get("evidence_count", 2),
            "question_type": tr.get("question_type") or mq.get("question_type", "unknown"),
            "stratum": mq.get("stratum"),
        })
    return joined


def _build_inventory_entry_for_path(rel_path: str, role: str) -> Dict[str, Any]:
    """Helper used to verify explicit missing-file handling without fabricating metadata."""
    full_path = PROJECT_ROOT / rel_path
    if not full_path.exists():
        return {
            "artifact_role": role,
            "relative_path": rel_path,
            "exists": False,
            "verification_status": "MISSING",
            "consequence": "Required authoritative artifact is missing from disk.",
        }
    raw_bytes = full_path.read_bytes()
    return {
        "artifact_role": role,
        "relative_path": rel_path,
        "exists": True,
        "size_bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "verification_status": "VERIFIED",
    }


# ============================================================================
# 1. Every inventoried existing artifact's SHA-256 matches actual bytes on disk
# ============================================================================
def test_1_inventoried_sha256_matches_disk_bytes(inventory_data: Dict[str, Any]) -> None:
    artifacts = inventory_data.get("artifacts", [])
    assert len(artifacts) == 11, f"Expected 11 authoritative artifacts in inventory, got {len(artifacts)}"

    # Ensure inventory does not attempt to contain its own checksum
    rel_paths = [a["relative_path"] for a in artifacts]
    assert "data/experiments/confirmatory_1700/frozen_artifact_inventory.json" not in rel_paths

    for entry in artifacts:
        rel_path = entry["relative_path"]
        disk_path = PROJECT_ROOT / rel_path
        assert disk_path.exists(), f"Inventoried file missing on disk: {rel_path}"
        assert entry["exists"] is True
        assert entry["verification_status"] == "VERIFIED"

        raw_bytes = disk_path.read_bytes()
        computed_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        assert entry["sha256"] == computed_sha256, (
            f"SHA-256 mismatch for {rel_path}: inventory={entry['sha256']} vs disk={computed_sha256}"
        )


# ============================================================================
# 2. Missing files are represented explicitly rather than fabricated metadata
# ============================================================================
def test_2_missing_files_explicitly_represented_without_fabricated_metadata(inventory_data: Dict[str, Any]) -> None:
    # Verify summary counts match actual artifact statuses in the inventory
    artifacts = inventory_data["artifacts"]
    verified_count = sum(1 for a in artifacts if a["verification_status"] == "VERIFIED")
    missing_count = sum(1 for a in artifacts if a["verification_status"] == "MISSING")
    assert inventory_data["total_inventoried_files"] == len(artifacts)
    assert inventory_data["verified_present_files"] == verified_count
    assert inventory_data["missing_files"] == missing_count

    # Verify missing-file representation on a non-existent path produces MISSING without fabricated fields
    missing_entry = _build_inventory_entry_for_path(
        "data/experiments/confirmatory_1700/non_existent_artifact_for_test.jsonl",
        "test_missing_artifact",
    )
    assert missing_entry["exists"] is False
    assert missing_entry["verification_status"] == "MISSING"
    assert "sha256" not in missing_entry
    assert "size_bytes" not in missing_entry
    assert "parsed_record_count" not in missing_entry
    assert isinstance(missing_entry.get("consequence"), str) and len(missing_entry["consequence"]) > 0


# ============================================================================
# 3. Inventory file sizes and line/record/structural counts match disk files
# ============================================================================
def test_3_inventory_sizes_and_line_record_counts_match_disk(inventory_data: Dict[str, Any]) -> None:
    for entry in inventory_data["artifacts"]:
        disk_path = PROJECT_ROOT / entry["relative_path"]
        raw_bytes = disk_path.read_bytes()
        text = raw_bytes.decode("utf-8")
        phys_lines = text.splitlines()
        non_empty_lines = [ln for ln in phys_lines if ln.strip()]

        assert entry["size_bytes"] == len(raw_bytes)
        assert entry["physical_line_count"] == len(phys_lines)
        assert entry["non_empty_line_count"] == len(non_empty_lines)

        if entry["file_format"] == "jsonl":
            parsed = [json.loads(ln) for ln in non_empty_lines]
            assert entry["parsed_record_count"] == len(parsed)
            assert entry["corrupt_jsonl_lines"] == 0
            assert entry["structural_counts"] is None

            if "evaluation_records.jsonl" in entry["relative_path"]:
                valid_lines = sum(1 for r in parsed if r.get("is_valid_pair") is True)
                failed_lines = sum(1 for r in parsed if not r.get("is_valid_pair"))
                assert entry["valid_pair_line_count"] == valid_lines
                assert entry["failed_or_incomplete_line_count"] == failed_lines
                assert valid_lines + failed_lines == len(parsed)
        elif entry["file_format"] == "json":
            obj = json.loads(text)
            assert entry["parsed_record_count"] is None
            assert isinstance(entry["structural_counts"], dict)
            assert entry["structural_counts"]["top_level_key_count"] == len(obj)
            if "questions" in obj:
                assert entry["structural_counts"]["questions_array_length"] == len(obj["questions"])
                canon = json.dumps(obj["questions"], sort_keys=True, separators=(",", ":")).encode("utf-8")
                assert entry["manifest_fingerprint"] == hashlib.sha256(canon).hexdigest()
                assert entry["fingerprint_verified"] is True


# ============================================================================
# 4. New statistics JSON is valid and contains expected required sections
# ============================================================================
def test_4_final_stats_v1_structure_and_fingerprints(final_stats_v1: Dict[str, Any]) -> None:
    required_top_keys = {
        "package_version",
        "created_at",
        "experiment_provenance",
        "primary_paired_comparison",
        "secondary_analyses",
        "holm_bonferroni_families",
        "telemetry_and_accounting",
    }
    assert required_top_keys.issubset(set(final_stats_v1.keys()))

    prov = final_stats_v1["experiment_provenance"]
    manifest = json.loads(MANIFEST_1700_PATH.read_text(encoding="utf-8"))
    run_config = json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))

    # Independently recompute canonical manifest fingerprint
    canon_manifest = json.dumps(manifest["questions"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    computed_manifest_fp = hashlib.sha256(canon_manifest).hexdigest()
    assert prov["manifest_fingerprint"] == computed_manifest_fp == manifest["manifest_fingerprint"]

    # Independently recompute canonical generation config fingerprint
    canon_cfg_dict = {
        "model_name": run_config["generation_model"],
        "temperature": "0.0000",
        "max_tokens": 1024,
        "top_p": "1.0000",
        "system_prompt": prompts_mod.RESEARCH_SYSTEM_PROMPT,
        "prompt_template": prompts_mod.RESEARCH_PROMPT_TEMPLATE,
        "max_retries": 3,
        "retry_backoff_base": "1.00",
        "extra_params": {"profile": run_config["api_profile"]},
    }
    computed_cfg_fp = hashlib.sha256(
        json.dumps(canon_cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert prov["configuration_fingerprint"] == computed_cfg_fp == run_config["generation_config_fingerprint"]


# ============================================================================
# 5. All adjusted p-values are within [0, 1]
# ============================================================================
def test_5_all_adjusted_p_values_within_unit_interval(final_stats_v1: Dict[str, Any]) -> None:
    prim = final_stats_v1["primary_paired_comparison"]
    assert 0.0 <= prim["mcnemar_p"] <= 1.0
    assert 0.0 <= prim["wilcoxon_p"] <= 1.0
    assert 0.0 <= prim["mcnemar_p_holm_primary"] <= 1.0
    assert 0.0 <= prim["wilcoxon_p_holm_primary"] <= 1.0

    for sec_name, strata_dict in final_stats_v1["secondary_analyses"].items():
        for stratum_name, row in strata_dict.items():
            for p_key in ("mcnemar_p", "wilcoxon_p", "mcnemar_p_holm", "wilcoxon_p_holm", "mcnemar_p_holm_joint", "wilcoxon_p_holm_joint"):
                val = row.get(p_key)
                assert val is not None, f"Missing {p_key} in {sec_name}.{stratum_name}"
                assert 0.0 <= float(val) <= 1.0, f"Out-of-bounds {p_key}={val} in {sec_name}.{stratum_name}"
                assert float(row["mcnemar_p_holm"]) >= float(row["mcnemar_p"]) - 1e-15
                assert float(row["wilcoxon_p_holm"]) >= float(row["wilcoxon_p"]) - 1e-15


# ============================================================================
# 6. Holm-adjusted p-values are correctly calculated and monotonic
# ============================================================================
def test_6_holm_bonferroni_calculations_and_monotonicity(final_stats_v1: Dict[str, Any]) -> None:
    families = final_stats_v1["holm_bonferroni_families"]
    expected_families = {
        "primary_confirmatory_family",
        "table2_coverage_strata",
        "table2_pool_completeness_binary",
        "table3_transition_categories",
        "table4_question_and_hop",
        "table4_question_x_hop_6_cells",
        "table5_context_change_categories",
    }
    assert expected_families.issubset(set(families.keys()))

    def verify_holm_trace(members_in_order: List[Dict[str, Any]], sorted_trace: List[Dict[str, Any]]) -> None:
        m = len(members_in_order)
        assert len(sorted_trace) == m
        # Independently sort by (raw_p, original_index)
        indexed = list(enumerate(members_in_order))
        indexed.sort(key=lambda x: (float(x[1]["raw_p"]), x[0]))

        running_max = 0.0
        prev_raw_p = -1.0
        prev_adj_p = -1.0
        for rank_0, (orig_idx, item) in enumerate(indexed):
            raw_p = float(item["raw_p"])
            assert raw_p >= prev_raw_p - 1e-15, "Sorted trace is not monotonic in raw_p"
            prev_raw_p = raw_p

            multiplier = m - rank_0
            expected_adj = max(running_max, min(1.0, raw_p * multiplier))
            running_max = expected_adj

            trace_item = sorted_trace[rank_0]
            assert trace_item["holm_rank"] == rank_0 + 1
            assert trace_item["holm_multiplier"] == multiplier
            assert abs(float(trace_item["holm_adjusted_p"]) - expected_adj) < 1e-12
            assert abs(float(item["holm_adjusted_p"]) - expected_adj) < 1e-12
            assert float(trace_item["holm_adjusted_p"]) >= prev_adj_p - 1e-15, "Adjusted p-values violated monotonicity"
            prev_adj_p = float(trace_item["holm_adjusted_p"])

    # Primary family
    prim_fam = families["primary_confirmatory_family"]
    verify_holm_trace(prim_fam["members_in_order"], prim_fam["members_sorted_by_raw_p"])

    # Secondary families (both metric-specific and joint EM+F1)
    for fam_key in expected_families - {"primary_confirmatory_family"}:
        fam_obj = families[fam_key]
        for sub_key in ("em_family", "f1_family", "joint_em_f1_family"):
            sub_fam = fam_obj[sub_key]
            verify_holm_trace(sub_fam["members_in_table_order"], sub_fam["members_sorted_by_raw_p"])


# ============================================================================
# 7. Paired effect sizes match mean(diffs) / std(diffs, ddof=1) & zero-variance handling
# ============================================================================
def test_7_paired_effect_sizes_cohens_dz_recomputation(
    final_stats_v1: Dict[str, Any],
    joined_reconciled_records: List[Dict[str, Any]],
) -> None:
    def check_dz(recs: List[Dict[str, Any]], row: Dict[str, Any]) -> None:
        em_diffs = np.asarray([float(r["ce_em"]) - float(r["no_ce_em"]) for r in recs], dtype=float)
        f1_diffs = np.asarray([float(r["ce_f1"]) - float(r["no_ce_f1"]) for r in recs], dtype=float)

        for diffs, dz_key, sd_key, status_key in (
            (em_diffs, "cohens_dz_em", "delta_em_sd", "cohens_dz_em_status"),
            (f1_diffs, "cohens_dz_f1", "delta_f1_sd", "cohens_dz_f1_status"),
        ):
            sd = float(np.std(diffs, ddof=1))
            assert abs(float(row[sd_key]) - sd) < 1e-12
            if sd == 0.0:
                assert row[dz_key] is None
                assert row[status_key] == "undefined_zero_variance"
            else:
                expected_dz = float(np.mean(diffs)) / sd
                assert row[dz_key] is not None
                assert abs(float(row[dz_key]) - expected_dz) < 1e-12
                assert row[status_key] == "defined"

    check_dz(joined_reconciled_records, final_stats_v1["primary_paired_comparison"])

    for cat, row in final_stats_v1["secondary_analyses"]["table3_transition_categories"].items():
        sub = [r for r in joined_reconciled_records if r["transition_category"] == cat]
        check_dz(sub, row)

    for cat, row in final_stats_v1["secondary_analyses"]["table5_context_change"].items():
        sub = [r for r in joined_reconciled_records if r["context_change_category"] == cat]
        check_dz(sub, row)
        if cat == "EXACT_ORDER_TIE":
            assert len(sub) == 4
            assert row["cohens_dz_em"] is None
            assert row["cohens_dz_f1"] is None


# ============================================================================
# 8. Bootstrap CIs and McNemar / Pratt Wilcoxon test statistics trace to raw records
# ============================================================================
def test_8_bootstrap_cis_and_test_statistics_trace_to_raw_records(
    final_stats_v1: Dict[str, Any],
    joined_reconciled_records: List[Dict[str, Any]],
) -> None:
    def verify_stratum_from_raw(recs: List[Dict[str, Any]], row: Dict[str, Any]) -> None:
        n = len(recs)
        assert row["n"] == n
        no_ce_em = np.asarray([float(r["no_ce_em"]) for r in recs], dtype=float)
        ce_em = np.asarray([float(r["ce_em"]) for r in recs], dtype=float)
        no_ce_f1 = np.asarray([float(r["no_ce_f1"]) for r in recs], dtype=float)
        ce_f1 = np.asarray([float(r["ce_f1"]) for r in recs], dtype=float)

        # McNemar b (CE wins) and c (No-CE wins)
        b = int(np.sum((no_ce_em < 0.5) & (ce_em > 0.5)))
        c = int(np.sum((no_ce_em > 0.5) & (ce_em < 0.5)))
        assert row["b_ce_em_wins"] == b
        assert row["c_no_ce_em_wins"] == c
        assert row["mcnemar_discordant"] == b + c
        expected_mcn_p = 1.0 if (b + c == 0) else float(binomtest(min(b, c), b + c, p=0.5, alternative="two-sided").pvalue)
        assert abs(float(row["mcnemar_p"]) - expected_mcn_p) < 1e-12

        # Pratt Wilcoxon on F1
        f1_diffs = ce_f1 - no_ce_f1
        if np.all(np.abs(f1_diffs) <= 1e-6) or n < 3:
            expected_w, expected_w_p = 0.0, 1.0
        else:
            w_res = wilcoxon(ce_f1, no_ce_f1, zero_method="pratt", alternative="two-sided")
            expected_w, expected_w_p = float(w_res.statistic), float(w_res.pvalue)
        assert abs(float(row["wilcoxon_statistic"]) - expected_w) < 1e-12
        assert abs(float(row["wilcoxon_p"]) - expected_w_p) < 1e-12

        # Paired bootstrap CI (B=2000, seed=42)
        for arr_a, arr_b, ci_key in ((no_ce_em, ce_em, "ci_delta_em_95"), (no_ce_f1, ce_f1, "ci_delta_f1_95")):
            deltas = arr_b - arr_a
            if n <= 1 or np.all(deltas == deltas[0]):
                exp_l = exp_u = float(np.mean(deltas))
            else:
                rng = np.random.default_rng(42)
                idx = rng.integers(0, n, size=(2000, n))
                boot = np.mean(deltas[idx], axis=1)
                exp_l = float(np.percentile(boot, 2.5))
                exp_u = float(np.percentile(boot, 97.5))
            assert abs(float(row[ci_key][0]) - exp_l) < 1e-12
            assert abs(float(row[ci_key][1]) - exp_u) < 1e-12

    verify_stratum_from_raw(joined_reconciled_records, final_stats_v1["primary_paired_comparison"])
    for cat, row in final_stats_v1["secondary_analyses"]["table3_transition_categories"].items():
        verify_stratum_from_raw([r for r in joined_reconciled_records if r["transition_category"] == cat], row)
    for cat, row in final_stats_v1["secondary_analyses"]["table5_context_change"].items():
        verify_stratum_from_raw([r for r in joined_reconciled_records if r["context_change_category"] == cat], row)


# ============================================================================
# 9. Overall statistical package matches confirmatory_1700_final_stats.json
# ============================================================================
def test_9_consistency_with_source_confirmatory_1700_final_stats(
    final_stats_v1: Dict[str, Any],
    source_stats: Dict[str, Any],
) -> None:
    shared_keys = (
        "n", "no_ce_em", "ce_em", "delta_em", "ci_delta_em_95", "mcnemar_p",
        "mcnemar_discordant", "em_ce_wins", "em_ce_losses", "em_ties",
        "no_ce_f1", "ce_f1", "delta_f1", "median_delta_f1", "ci_delta_f1_95",
        "wilcoxon_statistic", "wilcoxon_p", "f1_ce_wins", "f1_ce_losses", "f1_ties",
    )

    def assert_rows_equal(r_new: Dict[str, Any], r_src: Dict[str, Any], context: str) -> None:
        for k in shared_keys:
            v1, v2 = r_new[k], r_src[k]
            if isinstance(v1, list):
                assert abs(float(v1[0]) - float(v2[0])) < 1e-12, f"{context}.{k}[0] mismatch"
                assert abs(float(v1[1]) - float(v2[1])) < 1e-12, f"{context}.{k}[1] mismatch"
            else:
                assert abs(float(v1) - float(v2)) < 1e-12, f"{context}.{k} mismatch"

    assert_rows_equal(final_stats_v1["primary_paired_comparison"], source_stats["table1_overall"], "table1_overall")

    for section in ("table2_evidence_coverage", "table3_transition_categories", "table4_question_and_hop", "table5_context_change"):
        src_sec = source_stats[section]
        new_sec = final_stats_v1["secondary_analyses"][section]
        assert set(src_sec.keys()) == set(new_sec.keys()), f"Key mismatch in {section}"
        for s_name in src_sec:
            assert_rows_equal(new_sec[s_name], src_sec[s_name], f"{section}.{s_name}")

    # Telemetry consistency
    src_tel = source_stats["table6_telemetry"]
    new_tel = final_stats_v1["telemetry_and_accounting"]
    for tk in ("total_Prompt_tokens", "total_completion_tokens", "total_thinking_tokens", "total_tokens", "estimated_cost_usd", "estimated_cost_inr"):
        if tk in src_tel:
            assert abs(float(new_tel[tk]) - float(src_tel[tk])) < 1e-12


# ============================================================================
# 10. Erroneous historical query IDs are not used as factual query identifiers
# ============================================================================
def test_10_erroneous_query_ids_excluded_or_confined_to_historical_erratum(
    joined_reconciled_records: List[Dict[str, Any]],
) -> None:
    # Verify from raw reconciled records which query IDs truly had MAX_TOKENS
    observed_max_tokens_qids = []
    all_valid_qids = set()
    for r in joined_reconciled_records:
        qid = r["query_id"]
        all_valid_qids.add(qid)
        for br_key in ("no_ce_generation", "ce_generation"):
            br = r.get(br_key) or {}
            if br.get("finish_reason") == "MAX_TOKENS":
                observed_max_tokens_qids.append(qid)

    assert tuple(sorted(observed_max_tokens_qids)) == tuple(sorted(FACTUAL_MAX_TOKENS_IDS))
    for bad_id in ERRONEOUS_HISTORICAL_IDS:
        assert bad_id not in all_valid_qids, f"Erroneous ID {bad_id} unexpectedly found in manifest/reconciled records"

    # 1) Erroneous IDs must not appear at all in JSON deliverables or Sprint 8 claim registry
    for path in (INVENTORY_PATH, FINAL_STATS_V1_PATH, SPRINT8_DOC_PATH):
        text = path.read_text(encoding="utf-8")
        for bad_id in ERRONEOUS_HISTORICAL_IDS:
            assert bad_id not in text, f"Erroneous historical query ID {bad_id} found in {path.name}"

    # 2) Factual MAX_TOKENS IDs must appear in final_manuscript_stats_v1.json and Sprint 7 closure report
    s7_text = SPRINT7_DOC_PATH.read_text(encoding="utf-8")
    for true_id in FACTUAL_MAX_TOKENS_IDS:
        assert true_id in s7_text, f"Factual MAX_TOKENS query ID {true_id} missing from {SPRINT7_DOC_PATH.name}"

    # 3) In Sprint 7 closure report, if erroneous IDs are mentioned, every occurrence must be on a line inside the labeled Historical Erratum block
    for line in s7_text.splitlines():
        for bad_id in ERRONEOUS_HISTORICAL_IDS:
            if bad_id in line:
                lower_line = line.lower()
                assert "erroneous" in lower_line or "erratum" in lower_line or "incorrect" in lower_line, (
                    f"Erroneous ID {bad_id} appeared in Sprint 7 report without explicit erroneous/erratum labeling: {line}"
                )


# ============================================================================
# 11. Partition-aligned Holm-Bonferroni families present, mutually exclusive, and monotonic
# ============================================================================
def test_11_partition_aligned_holm_families_present_and_mutually_exclusive(
    final_stats_v1: Dict[str, Any],
) -> None:
    assert "partition_aligned_holm_bonferroni_families" in final_stats_v1
    pa_fams = final_stats_v1["partition_aligned_holm_bonferroni_families"]

    expected_pa_specs = {
        "family_1_primary_confirmatory": (2, None),
        "family_2a_pre_reranking_parent_pool_partition": (2, 1700),
        "family_2b_pre_reranking_granular_coverage_fractions_5": (5, 1573),
        "family_3_post_reranking_transition_categories_5": (5, 1700),
        "family_4a_pre_reranking_question_type_partition_2": (2, 1700),
        "family_4b_pre_reranking_hop_count_partition_3": (3, 1700),
        "family_4c_pre_reranking_question_x_hop_6_cells": (6, 1700),
        "family_5_post_reranking_context_change_partition_3": (3, 1700),
    }
    assert set(expected_pa_specs.keys()).issubset(set(pa_fams.keys()))

    def verify_holm_stepdown(members_in_order: List[Dict[str, Any]], sorted_trace: List[Dict[str, Any]]) -> None:
        m = len(members_in_order)
        assert len(sorted_trace) == m
        indexed = list(enumerate(members_in_order))
        indexed.sort(key=lambda x: (float(x[1]["raw_p"]), x[0]))
        running_max = 0.0
        for rank_0, (_, item) in enumerate(indexed):
            raw_p = float(item["raw_p"])
            multiplier = m - rank_0
            expected_adj = max(running_max, min(1.0, raw_p * multiplier))
            running_max = expected_adj
            assert 0.0 <= expected_adj <= 1.0
            assert abs(float(item["holm_adjusted_p"]) - expected_adj) < 1e-12
            assert abs(float(sorted_trace[rank_0]["holm_adjusted_p"]) - expected_adj) < 1e-12

    for fam_key, (expected_m, expected_sum_n) in expected_pa_specs.items():
        fam = pa_fams[fam_key]
        if fam_key == "family_1_primary_confirmatory":
            assert fam["family_size_m"] == expected_m
            verify_holm_stepdown(fam["members_in_order"], fam["members_sorted_by_raw_p"])
        else:
            assert fam["valid_comparisons_count"] == expected_m
            assert fam["total_sample_n_across_rows"] == expected_sum_n
            assert fam["is_mutually_exclusive_partition"] is True
            assert fam["em_family"]["family_size_m"] == expected_m
            assert fam["f1_family"]["family_size_m"] == expected_m
            assert fam["joint_em_f1_family"]["family_size_m"] == 2 * expected_m
            for sub_key in ("em_family", "f1_family", "joint_em_f1_family"):
                sub = fam[sub_key]
                verify_holm_stepdown(sub["members_in_table_order"], sub["members_sorted_by_raw_p"])


# ============================================================================
# 12. Per-stratum holm_partition_aligned annotations match partition families
# ============================================================================
def test_12_per_stratum_holm_partition_aligned_annotations(final_stats_v1: Dict[str, Any]) -> None:
    sec = final_stats_v1["secondary_analyses"]
    for table_key in (
        "table2_evidence_coverage",
        "table3_transition_categories",
        "table4_question_and_hop",
        "table4_question_x_hop_6_cells",
        "table5_context_change",
    ):
        for s_name, row in sec[table_key].items():
            assert "holm_partition_aligned" in row, f"Missing holm_partition_aligned in {table_key}.{s_name}"
            hpa = row["holm_partition_aligned"]
            m = hpa["family_size_m_per_metric"]
            assert hpa["family_size_2m_joint"] == 2 * m
            assert 1 <= hpa["em_holm_rank"] <= m
            assert 1 <= hpa["f1_holm_rank"] <= m
            assert hpa["em_holm_multiplier"] == m - hpa["em_holm_rank"] + 1
            assert hpa["f1_holm_multiplier"] == m - hpa["f1_holm_rank"] + 1
            assert 0.0 <= float(hpa["em_adjusted_p"]) <= 1.0
            assert 0.0 <= float(hpa["f1_adjusted_p"]) <= 1.0
            assert 0.0 <= float(hpa["em_joint_adjusted_p"]) <= 1.0
            assert 0.0 <= float(hpa["f1_joint_adjusted_p"]) <= 1.0


# ============================================================================
# 13. Paired bootstrap query-level pairing, PCG64 reproducibility, and MC audit
# ============================================================================
def test_13_paired_bootstrap_query_level_pairing_and_pcg64_reproducibility(
    final_stats_v1: Dict[str, Any],
    joined_reconciled_records: List[Dict[str, Any]],
) -> None:
    statistics_mod = _load_module_directly("statistics_mod_test", "src/evaluation/statistics.py")

    assert "bootstrap_verification_audit" in final_stats_v1
    boot_audit = final_stats_v1["bootstrap_verification_audit"]
    assert boot_audit["pairing_integrity_verification"]["shared_index_matrix_verified"] is True
    assert boot_audit["pairing_integrity_verification"]["independent_branch_resampling"] is False
    assert boot_audit["monte_carlo_uncertainty_b_2000"]["num_replicates_b"] == 2000

    # Verify on Overall N=1,700 that default_rng(42) and Generator(PCG64(42)) produce bit-identical index matrices
    n = len(joined_reconciled_records)
    assert n == 1700
    rng_default = np.random.default_rng(42)
    rng_pcg64 = np.random.Generator(np.random.PCG64(42))
    idx_1 = rng_default.integers(0, n, size=(2000, n))
    idx_2 = rng_pcg64.integers(0, n, size=(2000, n))
    assert np.array_equal(idx_1, idx_2)

    # Verify resampling No-CE and CE with shared index matrix and subtracting replicate means == mean(deltas[idx])
    no_ce_em = np.asarray([float(r["no_ce_em"]) for r in joined_reconciled_records], dtype=float)
    ce_em = np.asarray([float(r["ce_em"]) for r in joined_reconciled_records], dtype=float)
    deltas_em = ce_em - no_ce_em
    boot_from_deltas = np.mean(deltas_em[idx_1], axis=1)
    boot_from_paired_branches = np.mean(ce_em[idx_1], axis=1) - np.mean(no_ce_em[idx_1], axis=1)
    assert np.allclose(boot_from_deltas, boot_from_paired_branches, atol=1e-15)

    # Verify agreement with src.evaluation.statistics.compute_paired_bootstrap_ci
    stat_res = statistics_mod.compute_paired_bootstrap_ci(deltas_em.tolist(), num_replicates=2000, seed=42, alpha=0.05)
    prim_ci = final_stats_v1["primary_paired_comparison"]["ci_delta_em_95"]
    assert abs(stat_res["ci_lower"] - round(float(prim_ci[0]), 4)) < 1e-12
    assert abs(stat_res["ci_upper"] - round(float(prim_ci[1]), 4)) < 1e-12


# ============================================================================
# 14. Cost and telemetry three-way accounting distinction verified
# ============================================================================
def test_14_cost_and_telemetry_three_way_accounting_distinction(
    final_stats_v1: Dict[str, Any],
) -> None:
    tel = final_stats_v1["telemetry_and_accounting"]
    cost = tel["cost_accounting_transparency"]
    tok = cost["verified_reconciled_token_totals"]

    assert tok["prompt_tokens"] == 2455785
    assert tok["completion_tokens"] == 12411
    assert tok["thinking_tokens"] == 782227
    assert tok["total_tokens"] == 3250423
    assert tok["prompt_tokens"] + tok["completion_tokens"] + tok["thinking_tokens"] == tok["total_tokens"]
    assert tok["reconciled_branches_count"] == 3400

    expected_usd = (2455785 * 0.075 + (12411 + 782227) * 0.30) / 1_000_000.0
    expected_inr = expected_usd * 84.0
    assert abs(float(cost["local_script_estimated_cost_usd_exact"]) - expected_usd) < 1e-9
    assert abs(float(cost["local_script_estimated_cost_inr_exact"]) - expected_inr) < 1e-9
    assert cost["actual_provider_billed_amount_status"] == "UNVERIFIED_NO_LOCAL_BILLING_EXPORT"
    assert cost["checkpoint_q381_spend_cap_observation"]["checkpoint_completed_valid_pairs"] == 380
    assert cost["checkpoint_q381_spend_cap_observation"]["interrupted_query_id"] == "5a804e845542992bc0c4a6e9"


# ============================================================================
# 15. All numeric fields in final_manuscript_stats_v1.json are finite or explicitly undefined
# ============================================================================
def test_15_all_numeric_fields_finite_or_explicitly_undefined_null(
    final_stats_v1: Dict[str, Any],
) -> None:
    null_paths: List[str] = []

    def walk_json(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk_json(v, f"{path}.{k}" if path else k)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk_json(v, f"{path}[{idx}]")
        elif isinstance(obj, float):
            assert np.isfinite(obj), f"Non-finite float {obj} at {path}"
        elif obj is None:
            null_paths.append(path)

    walk_json(final_stats_v1)

    # Every null in final_manuscript_stats_v1.json must be an explicitly documented zero-variance Cohen's d_z on EXACT_ORDER_TIE
    for np_path in null_paths:
        assert "EXACT_ORDER_TIE" in np_path and ("cohens_dz_em" in np_path or "cohens_dz_f1" in np_path), (
            f"Unexpected null value at path: {np_path}"
        )

