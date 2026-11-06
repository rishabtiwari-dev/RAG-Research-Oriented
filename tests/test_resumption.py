"""Unit tests for crash-safe query-level resumption and configuration integrity.

Enforces Sprint 4.6 Workstream B requirements:
1. Restart after successful completion (all valid queries skipped).
2. Restart after partial run (resumes only uncompleted queries).
3. Duplicate query IDs (reconciled safely, keeping latest valid record).
4. Failed branch handling (failed queries reprocessed under skip_valid_only, skipped under skip_all_existing).
5. Corrupt or truncated trailing JSONL line (detected, repaired, valid records preserved).
6. Configuration fingerprint drift rejection (raises ConfigurationMismatchError on mismatch).
7. Manifest fingerprint mismatch rejection (raises ConfigurationMismatchError).
8. Refusal to silently overwrite existing run directories without --resume or --overwrite.
9. Dry-run plan calculation without side effects.
"""

import json
from pathlib import Path
import pytest

from src.exceptions import ConfigurationMismatchError
from src.experiment.resumption import (
    ResumptionManager,
    RunConfiguration,
    sanitize_and_load_records,
)


@pytest.fixture
def base_config() -> RunConfiguration:
    return RunConfiguration(
        run_id="test_run_resumption",
        manifest_path="data/pilot/pilot_manifest.json",
        manifest_fingerprint="abc_manifest_hash_123",
        seed=42,
        k=20,
        n=5,
        retriever_name="BM25Retriever",
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_model="gemini-3.8-flash",
        generation_config_fingerprint="gen_fp_999",
        created_at="2026-10-14T00:00:00Z",
    )


@pytest.fixture
def manifest_questions():
    return [
        {"question_id": f"q_{i}", "question": f"Question {i}?", "gold_answer": f"Answer {i}"}
        for i in range(1, 6)
    ]


def test_initial_run_creation(tmp_path: Path, base_config: RunConfiguration):
    """Verifies that an initial run writes run_config.json cleanly."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config)
    mgr.validate_or_init_run(allow_resume=False, overwrite=False)

    cfg_file = tmp_path / "run_config.json"
    assert cfg_file.exists()
    with open(cfg_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["run_id"] == "test_run_resumption"
    assert data["k"] == 20
    assert data["n"] == 5


def test_refuse_silent_overwrite(tmp_path: Path, base_config: RunConfiguration):
    """Verifies that an existing run cannot be silently reused without --resume or --overwrite."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config)
    mgr.validate_or_init_run(allow_resume=False, overwrite=False)

    # Second invocation without allow_resume or overwrite must raise FileExistsError
    mgr2 = ResumptionManager(run_dir=tmp_path, expected_config=base_config)
    with pytest.raises(FileExistsError):
        mgr2.validate_or_init_run(allow_resume=False, overwrite=False)


def test_resumption_configuration_drift_rejection(tmp_path: Path, base_config: RunConfiguration):
    """Verifies that attempting to resume with modified parameters raises ConfigurationMismatchError."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config)
    mgr.validate_or_init_run(allow_resume=False, overwrite=False)

    # Changed k from 20 to 10
    drifted_config = RunConfiguration(
        run_id="test_run_resumption",
        manifest_path=base_config.manifest_path,
        manifest_fingerprint=base_config.manifest_fingerprint,
        seed=base_config.seed,
        k=10,  # drifted!
        n=5,
        retriever_name=base_config.retriever_name,
        cross_encoder_model=base_config.cross_encoder_model,
        generation_model=base_config.generation_model,
        generation_config_fingerprint=base_config.generation_config_fingerprint,
        created_at=base_config.created_at,
    )
    mgr_drift = ResumptionManager(run_dir=tmp_path, expected_config=drifted_config)
    with pytest.raises(ConfigurationMismatchError) as exc_info:
        mgr_drift.validate_or_init_run(allow_resume=True, overwrite=False)
    assert "k parameter mismatch" in str(exc_info.value)


def test_resumption_manifest_mismatch_rejection(tmp_path: Path, base_config: RunConfiguration):
    """Verifies that attempting to resume with a different manifest raises ConfigurationMismatchError."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config)
    mgr.validate_or_init_run(allow_resume=False, overwrite=False)

    # Changed manifest fingerprint
    drifted_manifest = RunConfiguration(
        run_id="test_run_resumption",
        manifest_path=base_config.manifest_path,
        manifest_fingerprint="DIFFERENT_MANIFEST_FINGERPRINT",  # drifted!
        seed=base_config.seed,
        k=20,
        n=5,
        retriever_name=base_config.retriever_name,
        cross_encoder_model=base_config.cross_encoder_model,
        generation_model=base_config.generation_model,
        generation_config_fingerprint=base_config.generation_config_fingerprint,
        created_at=base_config.created_at,
    )
    mgr_drift = ResumptionManager(run_dir=tmp_path, expected_config=drifted_manifest)
    with pytest.raises(ConfigurationMismatchError) as exc_info:
        mgr_drift.validate_or_init_run(allow_resume=True, overwrite=False)
    assert "Manifest fingerprint mismatch" in str(exc_info.value)


def test_resumption_skips_only_valid_pairs(tmp_path: Path, base_config: RunConfiguration, manifest_questions):
    """Verifies that resumption skips only valid pairs, scheduling failed pairs for reprocessing."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config, recovery_policy="skip_valid_only")
    mgr.validate_or_init_run(allow_resume=False)

    # Write 2 valid records, 1 failed record (out of 5 manifest queries)
    rec_q1 = {"query_id": "q_1", "is_valid_pair": True, "status": "SUCCESS"}
    rec_q2 = {"query_id": "q_2", "is_valid_pair": True, "status": "SUCCESS"}
    rec_q3 = {"query_id": "q_3", "is_valid_pair": False, "status": "GENERATION_ERROR"}

    mgr.append_record(rec_q1)
    mgr.append_record(rec_q2)
    mgr.append_record(rec_q3)

    plan = mgr.build_plan(manifest_questions)
    assert plan.total_manifest_queries == 5
    assert set(plan.queries_to_skip) == {"q_1", "q_2"}
    assert plan.queries_to_reprocess == ["q_3"]  # Failed query is reprocessed under skip_valid_only!
    assert set(plan.queries_to_execute) == {"q_4", "q_5"}


def test_recovery_policy_skip_all_existing(tmp_path: Path, base_config: RunConfiguration, manifest_questions):
    """Verifies skip_all_existing policy skips all existing queries even if invalid."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config, recovery_policy="skip_all_existing")
    mgr.validate_or_init_run(allow_resume=False)

    rec_q1 = {"query_id": "q_1", "is_valid_pair": True, "status": "SUCCESS"}
    rec_q2 = {"query_id": "q_2", "is_valid_pair": False, "status": "GENERATION_ERROR"}
    mgr.append_record(rec_q1)
    mgr.append_record(rec_q2)

    plan = mgr.build_plan(manifest_questions)
    assert set(plan.queries_to_skip) == {"q_1", "q_2"}
    assert plan.queries_to_reprocess == []
    assert set(plan.queries_to_execute) == {"q_3", "q_4", "q_5"}


def test_corrupt_truncated_trailing_line_recovery(tmp_path: Path):
    """Verifies that a truncated trailing line from an abrupt crash is cleanly detected and repaired."""
    records_file = tmp_path / "evaluation_records.jsonl"

    valid_rec_1 = json.dumps({"query_id": "q_1", "is_valid_pair": True, "status": "SUCCESS"})
    valid_rec_2 = json.dumps({"query_id": "q_2", "is_valid_pair": True, "status": "SUCCESS"})
    corrupt_line = '{"query_id": "q_3", "is_valid_pair": false, "status": "GEN'  # truncated mid-write!

    with open(records_file, "w", encoding="utf-8") as f:
        f.write(valid_rec_1 + "\n")
        f.write(valid_rec_2 + "\n")
        f.write(corrupt_line)  # no newline, incomplete JSON

    records, corrupt_count = sanitize_and_load_records(records_file)

    assert corrupt_count == 1
    assert len(records) == 2
    assert records[0]["query_id"] == "q_1"
    assert records[1]["query_id"] == "q_2"

    # Verifies file on disk was cleanly repaired
    with open(records_file, "r", encoding="utf-8") as f:
        repaired_lines = f.readlines()
    assert len(repaired_lines) == 2
    assert "q_3" not in "".join(repaired_lines)


def test_duplicate_query_reconciliation(tmp_path: Path, base_config: RunConfiguration, manifest_questions):
    """Verifies that duplicate query IDs in records are reconciled keeping the latest valid record."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config)
    mgr.validate_or_init_run(allow_resume=False)

    # Query 1 failed first, then retried and succeeded later
    rec_q1_fail = {"query_id": "q_1", "is_valid_pair": False, "status": "GENERATION_ERROR"}
    rec_q1_succ = {"query_id": "q_1", "is_valid_pair": True, "status": "SUCCESS"}
    mgr.append_record(rec_q1_fail)
    mgr.append_record(rec_q1_succ)

    plan = mgr.build_plan(manifest_questions)
    assert "q_1" in plan.queries_to_skip
    assert "q_1" not in plan.queries_to_reprocess

    reconciled = mgr.get_reconciled_records()
    assert len(reconciled) == 1
    assert reconciled[0]["query_id"] == "q_1"
    assert reconciled[0]["is_valid_pair"] is True
    assert reconciled[0]["status"] == "SUCCESS"


def test_dry_run_plan_table(tmp_path: Path, base_config: RunConfiguration, manifest_questions):
    """Verifies that plan.summary_table() produces an accurate, readable report."""
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_config)
    mgr.validate_or_init_run(allow_resume=False)

    rec_q1 = {"query_id": "q_1", "is_valid_pair": True, "status": "SUCCESS"}
    mgr.append_record(rec_q1)

    plan = mgr.build_plan(manifest_questions)
    table = plan.summary_table()

    assert "Total Manifest Queries : 5" in table
    assert "Queries to Skip (Valid): 1" in table
    assert "New Queries to Execute : 4" in table


def test_resumption_reuses_successful_no_ce_branch_without_repeating_call():
    """Verifies that an incomplete query reuses its successful No-CE generation upon resumption.

    Guarantees:
    1. Generator is NOT invoked for the already-completed No-CE branch.
    2. Generator IS invoked for the retried CE branch.
    3. The resulting PairedEvaluationRecord contains the reused No-CE answer and new CE answer.
    4. The pair becomes valid once both branches succeed.
    """
    from unittest.mock import MagicMock
    from src.evaluation.paired_evaluator import PairedEvaluator
    from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
    from src.experiment.selection import ContextSelection, PairedSelectionResult
    from src.generation.paired import BranchID, GenerationConfig, GenerationResult, PairedGenerator

    config = GenerationConfig(model_name="mock-model", temperature=0.0)
    config_fp = config.compute_fingerprint()

    cands = [
        Candidate(
            candidate_id=f"c_{i}",
            document_id=f"doc_{i}",
            chunk_id=f"ch_{i}",
            chunk_index=0,
            text=f"Text {i}",
            retrieval_rank=i + 1,
            retrieval_score=1.0 - (i * 0.1),
            retriever_name="bm25",
        )
        for i in range(5)
    ]
    pool = CandidatePool(
        pool_id="pool_resume_test",
        query_id="q_resume_01",
        query_text="Where is Paris?",
        retriever_name="bm25",
        candidates=tuple(cands),
        requested_k=5,
        achieved_k=5,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )

    no_ce_sel = ContextSelection(
        query_id="q_resume_01",
        n_budget=2,
        selected_candidates=(cands[0], cands[1]),
        selection_policy="NoCE_first_N",
        source_pool_id=pool.pool_id,
        source_pool_hash=pool.content_hash,
    )
    ce_sel = ContextSelection(
        query_id="q_resume_01",
        n_budget=2,
        selected_candidates=(cands[1], cands[0]),
        selection_policy="CE_top_N",
        source_pool_id=pool.pool_id,
        source_pool_hash=pool.content_hash,
    )
    paired_sel = PairedSelectionResult(
        query_id="q_resume_01",
        source_pool_id=pool.pool_id,
        source_pool_hash=pool.content_hash,
        requested_k=5,
        requested_n=2,
        actual_candidate_count=5,
        no_ce_selection=no_ce_sel,
        ce_selection=ce_sel,
        no_ce_candidate_ids=("c_0", "c_1"),
        no_ce_ranks=(1, 2),
        ce_candidate_ids=("c_1", "c_0"),
        ce_original_ranks=(2, 1),
        ce_reranked_ranks=(1, 2),
        ce_scores=(0.95, 0.85),
        reranker_model_name="test-reranker",
        status="SUCCESS",
        is_starved=False,
        config_fingerprint="sel_fp",
    )

    cached_no_ce = GenerationResult(
        query_id="q_resume_01",
        branch_id=BranchID.NO_CE,
        generated_answer="Paris, France",
        model_name="mock-model",
        config_fingerprint=config_fp,
        prompt_fingerprint="prompt_fp_123",
        source_pool_id=pool.pool_id,
        source_pool_hash=pool.content_hash,
        selected_candidate_ids=("c_0", "c_1"),
        status="SUCCESS",
        latency_seconds=1.23,
    )

    mock_generator = MagicMock(spec=PairedGenerator)
    ce_result = GenerationResult(
        query_id="q_resume_01",
        branch_id=BranchID.CE,
        generated_answer="Capital of France is Paris",
        model_name="mock-model",
        config_fingerprint=config_fp,
        prompt_fingerprint="prompt_fp_456",
        source_pool_id=pool.pool_id,
        source_pool_hash=pool.content_hash,
        selected_candidate_ids=("c_1", "c_0"),
        status="SUCCESS",
        latency_seconds=1.45,
    )
    mock_generator.generate_branch.return_value = ce_result

    evaluator = PairedEvaluator(generator=mock_generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_sel,
        query_text="Where is Paris?",
        gold_answers="Paris",
        existing_no_ce_generation=cached_no_ce,
    )

    # Invariant 1: Generator was called ONLY ONCE, for CE branch
    assert mock_generator.generate_branch.call_count == 1
    call_args = mock_generator.generate_branch.call_args[1]
    assert call_args["branch_id"] == BranchID.CE

    # Invariant 2: Result has reused No-CE and newly generated CE
    assert record.no_ce_answer == "Paris, France"
    assert record.ce_answer == "Capital of France is Paris"
    assert record.is_valid_pair is True
    assert record.status == "SUCCESS"

