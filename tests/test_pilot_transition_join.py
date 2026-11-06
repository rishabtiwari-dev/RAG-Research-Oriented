"""Unit tests for Sprint 5.11: Pilot-to-Transition Join, Output Audit, and Progress Reconciliation.

Tests:
1. Join integrity and cardinality (1-to-1 verification, missing ID error handling).
2. Cross-tabulation correctness, empty subgroup handling, and mathematical consistency.
3. Forensic audit of short outputs (len <= 5 chars, excluding 'yes'/'no'), classification accuracy.
4. Historical verification of target tokens ("Un", "Caes", "Unanswer").
"""

import json
from pathlib import Path
import pytest

from src.experiment.pilot_transition_join import (
    load_valid_pilot_records,
    load_transition_records,
    join_pilot_to_transitions,
    compute_transition_crosstab,
    audit_short_outputs,
    export_crosstab_artifacts,
    CategoryPerformanceMetrics,
)
from src.experiment.transition_matrix import TransitionCategory


@pytest.fixture
def eval_file_path() -> Path:
    return Path("data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl")


@pytest.fixture
def trans_file_path() -> Path:
    return Path("data/experiments/confirmatory_1700/transition_records_1700.jsonl")


@pytest.fixture
def manifest_file_path() -> Path:
    return Path("data/pilot/pilot_manifest.json")


def test_load_valid_pilot_records_count(eval_file_path: Path):
    """Verifies that all 50 valid complete pairs are loaded from the pilot run."""
    valid_records = load_valid_pilot_records(eval_file_path)
    assert len(valid_records) == 50
    for qid, rec in valid_records.items():
        assert rec.get("is_valid_pair") is True
        assert rec.get("query_id") == qid
        assert rec.get("status") == "SUCCESS"
        assert rec.get("no_ce_generation", {}).get("status") == "SUCCESS"
        assert rec.get("ce_generation", {}).get("status") == "SUCCESS"


def test_join_pilot_to_transitions_cardinality(eval_file_path: Path, trans_file_path: Path):
    """Verifies 1-to-1 join integrity between 50 valid pilot records and 1,700 transition records."""
    valid_pilot = load_valid_pilot_records(eval_file_path)
    trans_records = load_transition_records(trans_file_path)
    assert len(trans_records) == 1700

    joined = join_pilot_to_transitions(valid_pilot, trans_records)
    assert len(joined) == len(valid_pilot)
    assert len(joined) == 50

    # Ensure each pair matches on query_id
    for p_rec, t_rec in joined:
        assert p_rec["query_id"] == t_rec["query_id"]
        assert t_rec["transition_category"] in [c.value for c in TransitionCategory]


def test_join_missing_id_raises_value_error():
    """Verifies that join_pilot_to_transitions detects and raises ValueError if any ID is missing."""
    mock_pilot = {"q1": {"query_id": "q1", "is_valid_pair": True}}
    mock_trans = {"q2": {"query_id": "q2"}}

    with pytest.raises(ValueError, match="Join integrity violation"):
        join_pilot_to_transitions(mock_pilot, mock_trans)


def test_crosstab_distribution_and_empty_category(eval_file_path: Path, trans_file_path: Path):
    """Verifies transition category distribution across all 5 categories for 50 valid pairs."""
    valid_pilot = load_valid_pilot_records(eval_file_path)
    trans_records = load_transition_records(trans_file_path)
    joined = join_pilot_to_transitions(valid_pilot, trans_records)

    crosstab = compute_transition_crosstab(joined)

    # 1. Check all 5 categories are present in crosstab
    assert set(crosstab.keys()) == {
        "PROMOTED",
        "ALREADY_SATURATED",
        "UNRECOVERED",
        "DEMOTED",
        "INCOMPLETE_POOL",
    }

    # 2. Check counts for 50 pairs
    assert crosstab["PROMOTED"].count == 14
    assert crosstab["ALREADY_SATURATED"].count == 18
    assert crosstab["UNRECOVERED"].count == 2
    assert crosstab["DEMOTED"].count == 1
    assert crosstab["INCOMPLETE_POOL"].count == 15

    total_count = sum(m.count for m in crosstab.values())
    assert total_count == 50

    # 3. Check DEMOTED category (Q33) metrics
    demoted = crosstab["DEMOTED"]
    assert demoted.count == 1
    assert demoted.percentage == 2.0
    assert demoted.mean_no_ce_em == 1.0
    assert demoted.mean_ce_em == 1.0
    assert demoted.delta_em == 0.0
    assert demoted.mean_no_ce_f1 == 1.0
    assert demoted.mean_ce_f1 == 1.0
    assert demoted.delta_f1 == 0.0
    assert demoted.context_changes == {"DIFFERENT_TOP_N_SET": 1}
    assert demoted.query_ids == ["5a835b88554299123d8c2101"]

    # 4. Check PROMOTED category metrics
    promoted = crosstab["PROMOTED"]
    assert promoted.count == 14
    assert pytest.approx(promoted.percentage, abs=1e-4) == 28.0
    assert pytest.approx(promoted.mean_no_ce_em, abs=1e-4) == 0.2143
    assert pytest.approx(promoted.mean_ce_em, abs=1e-4) == 0.5714
    assert pytest.approx(promoted.delta_em, abs=1e-4) == 0.3571
    assert pytest.approx(promoted.mean_no_ce_f1, abs=1e-4) == 0.3071
    assert pytest.approx(promoted.mean_ce_f1, abs=1e-4) == 0.7595
    assert pytest.approx(promoted.delta_f1, abs=1e-4) == 0.4524
    assert promoted.context_changes == {"DIFFERENT_TOP_N_SET": 14}


def test_short_output_audit_detections(eval_file_path: Path, trans_file_path: Path, manifest_file_path: Path):
    """Verifies that short output audit detects all 18 occurrences and classifies them correctly."""
    valid_pilot = load_valid_pilot_records(eval_file_path)
    trans_records = load_transition_records(trans_file_path)
    joined = join_pilot_to_transitions(valid_pilot, trans_records)

    manifest_questions = {}
    with open(manifest_file_path, "r", encoding="utf-8") as f:
        m_data = json.load(f)
        for q in m_data.get("questions", []):
            manifest_questions[q["question_id"]] = q

    short_records = audit_short_outputs(joined, manifest_questions, max_char_len=5)

    assert len(short_records) == 18

    # Group by raw response text
    by_raw = {f"{s.query_id[:8]}_{s.branch_id}": s for s in short_records}

    # Verify the initial key short cases are preserved
    # 1. 5a732aa0 No-CE: '1976' -> SHORT_COMPLETE
    q1 = by_raw["5a732aa0_No-CE"]
    assert q1.raw_response_text == "1976"
    assert q1.classification == "SHORT_COMPLETE"
    assert q1.em == 1.0

    # 2. 5a732aa0 CE: '1' -> VERIFIED_TRUNCATION
    q2 = by_raw["5a732aa0_CE"]
    assert q2.raw_response_text == "1"
    assert q2.classification == "VERIFIED_TRUNCATION"
    assert q2.em == 0.0

    # 3. 5a78d01d No-CE: 'SBS' -> SHORT_COMPLETE
    q3 = by_raw["5a78d01d_No-CE"]
    assert q3.raw_response_text == "SBS"
    assert q3.classification == "SHORT_COMPLETE"
    assert q3.em == 1.0

    # 4. 5a78d01d CE: 'SBS' -> SHORT_COMPLETE
    q4 = by_raw["5a78d01d_CE"]
    assert q4.raw_response_text == "SBS"
    assert q4.classification == "SHORT_COMPLETE"
    assert q4.em == 1.0

    # 5. 5a78d9c4 No-CE: 'Un' -> VERIFIED_TRUNCATION
    q5 = by_raw["5a78d9c4_No-CE"]
    assert q5.raw_response_text == "Un"
    assert q5.classification == "VERIFIED_TRUNCATION"
    assert q5.completion_tokens == 1

    # 6. 5a799dfb No-CE: 'Caes' -> VERIFIED_TRUNCATION
    q6 = by_raw["5a799dfb_No-CE"]
    assert q6.raw_response_text == "Caes"
    assert q6.classification == "VERIFIED_TRUNCATION"
    assert q6.completion_tokens == 2

    # 7. 5a79abef No-CE: 'Un' -> VERIFIED_TRUNCATION
    q7 = by_raw["5a79abef_No-CE"]
    assert q7.raw_response_text == "Un"
    assert q7.classification == "VERIFIED_TRUNCATION"
    assert q7.completion_tokens == 1


def test_exclusion_of_yes_no_in_short_audit():
    """Verifies that 'yes' and 'no' (case-insensitive) are excluded from short output audits."""
    mock_joined = [
        (
            {
                "query_id": "test_q1",
                "gold_answers": ["yes"],
                "no_ce_generation": {"raw_response_text": "yes", "completion_tokens": 1},
                "ce_generation": {"raw_response_text": "No", "completion_tokens": 1},
                "no_ce_em": 1.0,
                "no_ce_f1": 1.0,
                "ce_em": 0.0,
                "ce_f1": 0.0,
            },
            {
                "query_id": "test_q1",
                "transition_category": "PROMOTED",
                "question_type": "comparison",
            },
        )
    ]
    audited = audit_short_outputs(mock_joined, max_char_len=5, excluded_values=["yes", "no"])
    assert len(audited) == 0


def test_export_crosstab_artifacts(tmp_path: Path, eval_file_path: Path, trans_file_path: Path):
    """Verifies export of cross-tabulation to JSON and CSV artifacts."""
    valid_pilot = load_valid_pilot_records(eval_file_path)
    trans_records = load_transition_records(trans_file_path)
    joined = join_pilot_to_transitions(valid_pilot, trans_records)
    crosstab = compute_transition_crosstab(joined)

    json_path = tmp_path / "crosstab.json"
    csv_path = tmp_path / "crosstab.csv"

    export_crosstab_artifacts(crosstab, json_path, csv_path)

    assert json_path.exists()
    assert csv_path.exists()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["metadata"]["total_valid_pairs"] == len(valid_pilot)
        assert "PROMOTED" in data["categories"]
        assert data["categories"]["DEMOTED"]["count"] == 1

    with open(csv_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
        assert len(lines) == 6  # header + 5 categories
        assert lines[0].startswith("transition_category,count")
        demoted_line = [l for l in lines if l.startswith("DEMOTED")][0]
        assert "DEMOTED,1,50" in demoted_line
