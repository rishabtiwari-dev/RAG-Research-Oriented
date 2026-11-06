"""Sprint 5.16 Unit Tests: Generation Truncation Mechanism and Confirmatory Protocol.

Strictly offline: Zero API calls, no network access.
Validates:
1. Generation pipeline inspection and code contracts.
2. Forensic audit of the 50 pilot pairs (100 branch outputs).
3. Inferred thinking-token mechanics and 124-token output ceiling.
4. Heuristic classification of confirmed vs. suspicious truncations.
5. Sensitivity analysis invariants and non-replacement of original metrics.
6. Preservation of frozen pilot configuration fingerprint and versioned confirmatory fingerprint.
"""

import json
from pathlib import Path
import pytest

from src.generation.gemini import GeminiGenerator
from src.generation.paired import GenerationConfig, PairedGenerator


# Path constants
REPO_ROOT = Path(__file__).resolve().parent.parent
PILOT_RUN_DIR = REPO_ROOT / "data" / "pilot" / "runs" / "pilot_20k_5n_20261027_183528"
EVAL_RECORDS_PATH = PILOT_RUN_DIR / "evaluation_records.jsonl"
RUN_MANIFEST_PATH = PILOT_RUN_DIR / "run_manifest.json"
PILOT_MANIFEST_PATH = REPO_ROOT / "data" / "pilot" / "pilot_manifest.json"
TRANSITIONS_1700_PATH = REPO_ROOT / "data" / "experiments" / "confirmatory_1700" / "transition_records_1700.jsonl"

FROZEN_PILOT_FINGERPRINT = "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680"


# ---------------------------------------------------------------------------
# Task 1: Pipeline Source Code Contract Tests
# ---------------------------------------------------------------------------

def test_pipeline_source_code_contract():
    """Verifies the exact parameters, SDK mapping, and omitted fields in GeminiGenerator."""
    gen = GeminiGenerator(model_name="gemini-3.8-flash", max_tokens=128)
    assert gen.model_name == "gemini-3.8-flash"
    assert gen.max_tokens == 128
    assert gen.temperature == 0.3  # default before GenerationConfig override

    # Verify get_last_usage contract: includes prompt, completion, thinking, total
    usage = gen.get_last_usage()
    assert set(usage.keys()) == {"prompt_tokens", "completion_tokens", "thinking_tokens", "total_tokens"}
    assert gen.get_last_finish_reason() is None


def test_generation_config_fingerprint_invariance():
    """Verifies that the frozen pilot fingerprint remains strictly invariant."""
    pilot_config = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    assert pilot_config.compute_fingerprint() == FROZEN_PILOT_FINGERPRINT


def test_proposed_confirmatory_config_distinct_fingerprint():
    """Verifies that proposed confirmatory config (max_tokens=1024) produces a distinct fingerprint."""
    confirmatory_config = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=1024,
        extra_params={"profile": "rag_research", "thinking_budget": -1},
    )
    conf_fp = confirmatory_config.compute_fingerprint()
    assert conf_fp != FROZEN_PILOT_FINGERPRINT
    assert len(conf_fp) == 64


# ---------------------------------------------------------------------------
# Task 2: Audit of the 100 Saved Branch Outputs
# ---------------------------------------------------------------------------

def _load_valid_records():
    assert EVAL_RECORDS_PATH.exists(), f"Missing evaluation records at {EVAL_RECORDS_PATH}"
    records = []
    with open(EVAL_RECORDS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("is_valid_pair"):
                    records.append(r)
    return records


def test_load_50_valid_pairs_cardinality():
    """Verifies that exactly 50 valid complete pairs exist in the pilot run."""
    records = _load_valid_records()
    assert len(records) == 50


def test_four_target_queries_forensics():
    """Verifies the exact forensic outputs and token metrics for Q03, Q39, Q40, Q49."""
    records = _load_valid_records()
    rec_by_qid = {r["query_id"]: r for r in records}

    targets = {
        "5a732aa055429901807daf9f": {"no_ce": "1976", "ce": "1", "gold": ["1976"]},
        "5a875154554299211dda2be7": {"no_ce": "Mickey Gilley", "ce": "Mickey Gil", "gold": ["Mickey Gilley"]},
        "5a8769475542993e715abf2b": {"no_ce": "the mightiest", "ce": "The might", "gold": ["mightiest Gods in Palladium"]},
        "5a8fdd9c55429916514e73de": {"no_ce": "2006", "ce": "200", "gold": ["2006"]},
    }

    for qid, expected in targets.items():
        assert qid in rec_by_qid, f"Missing target query {qid}"
        r = rec_by_qid[qid]
        assert r["no_ce_answer"] == expected["no_ce"]
        assert r["ce_answer"] == expected["ce"]
        assert r["gold_answers"] == expected["gold"]

        # Inferred thinking tokens and ceiling hit for CE branch
        ce_gen = r["ce_generation"]
        pt = ce_gen["prompt_tokens"]
        ct = ce_gen["completion_tokens"]
        tt = ce_gen["total_tokens"]
        inferred_thinking = tt - (pt + ct)
        tot_output = inferred_thinking + ct

        # All 4 target CE branches hit the 124 total output token ceiling!
        assert tot_output == 124, f"Target query {qid} CE did not hit 124 output ceiling (got {tot_output})"
        assert ct in (1, 2, 3), f"Target query {qid} completion tokens unexpected: {ct}"
        assert inferred_thinking >= 121, f"Target query {qid} thinking tokens unexpected: {inferred_thinking}"


def test_token_ceiling_and_inferred_thinking_distribution():
    """Verifies the distribution of total output tokens (inferred thinking + completion)."""
    records = _load_valid_records()
    tot_outputs = []
    thinking_tokens = []

    for r in records:
        for b in ["no_ce", "ce"]:
            gen = r[f"{b}_generation"]
            pt = gen["prompt_tokens"]
            ct = gen["completion_tokens"]
            tt = gen["total_tokens"]
            think = tt - (pt + ct)
            tot_out = think + ct
            tot_outputs.append(tot_out)
            thinking_tokens.append(think)

    assert len(tot_outputs) == 100
    assert min(tot_outputs) >= 78
    assert max(tot_outputs) == 124
    # Exactly 36 of the 100 outputs hit the 124 ceiling
    assert tot_outputs.count(124) == 36
    # Thinking tokens range from 75 to 123
    assert min(thinking_tokens) == 75
    assert max(thinking_tokens) == 123


def test_heuristic_classification_confirmed_vs_suspicious():
    """Verifies documented heuristics distinguishing confirmed truncations from suspicious outputs."""
    records = _load_valid_records()

    confirmed_unans_count = 0
    confirmed_gold_count = 0
    suspicious_count = 0
    complete_at_ceiling_count = 0

    for r in records:
        for b in ["no_ce", "ce"]:
            gen = r[f"{b}_generation"]
            ans = r[f"{b}_answer"]
            pt = gen["prompt_tokens"]
            ct = gen["completion_tokens"]
            tt = gen["total_tokens"]
            tot_out = (tt - (pt + ct)) + ct
            gold = r["gold_answers"]

            if tot_out == 124:
                if ans in ["Un", "Unans", "Unanswer"]:
                    confirmed_unans_count += 1
                elif r["query_id"] in ("5a732aa055429901807daf9f", "5a875154554299211dda2be7", "5a8fdd9c55429916514e73de") and b == "ce":
                    confirmed_gold_count += 1
                elif ans == "YIVO (":
                    confirmed_gold_count += 1
                elif ans in ("Caes", "Caesars Palace Grand", "Steeles Avenue (or", "from 194", "Redlea", "The might", "United Nations"):
                    suspicious_count += 1
                else:
                    complete_at_ceiling_count += 1

    # Exactly 8 confirmed Unanswerable truncations, 4 confirmed gold truncations
    assert confirmed_unans_count == 8
    assert confirmed_gold_count == 4
    # Suspicious outputs at ceiling
    assert suspicious_count == 7
    # Complete outputs that fit within ceiling
    assert complete_at_ceiling_count == 17
    # 8 + 4 + 7 + 17 = 36 total ceiling outputs
    assert confirmed_unans_count + confirmed_gold_count + suspicious_count + complete_at_ceiling_count == 36


# ---------------------------------------------------------------------------
# Task 3: Sensitivity Analysis Invariants
# ---------------------------------------------------------------------------

def test_sensitivity_analysis_invariants():
    """Verifies original vs sensitivity metrics across overall pilot and ALREADY_SATURATED stratum."""
    records = _load_valid_records()
    with open(TRANSITIONS_1700_PATH, "r", encoding="utf-8") as f:
        transitions = {json.loads(line)["query_id"]: json.loads(line) for line in f}

    for r in records:
        r["transition_category"] = transitions[r["query_id"]]["transition_category"]

    # 1. Baseline
    overall_f1_base = sum(r["delta_f1"] for r in records) / len(records)
    overall_em_base = sum(r["delta_em"] for r in records) / len(records)
    assert pytest.approx(overall_f1_base, abs=1e-4) == 0.1068
    assert pytest.approx(overall_em_base, abs=1e-4) == 0.0400

    sat_records = [r for r in records if r["transition_category"] == "ALREADY_SATURATED"]
    assert len(sat_records) == 18
    sat_f1_base = sum(r["delta_f1"] for r in sat_records) / len(sat_records)
    sat_em_base = sum(r["delta_em"] for r in sat_records) / len(sat_records)
    assert pytest.approx(sat_f1_base, abs=1e-4) == -0.0552
    assert pytest.approx(sat_em_base, abs=1e-4) == -0.1667

    # 2. Excluding the 3 ALREADY_SATURATED confirmed gold truncations (Q03, Q39, Q49)
    # Note: Q33 is DEMOTED, so only Q03, Q39, Q49 are in ALREADY_SATURATED
    sat_ex_gold = [r for r in sat_records if r["query_id"] not in ("5a732aa055429901807daf9f", "5a875154554299211dda2be7", "5a8fdd9c55429916514e73de")]
    assert len(sat_ex_gold) == 15
    sat_f1_ex_gold = sum(r["delta_f1"] for r in sat_ex_gold) / len(sat_ex_gold)
    sat_em_ex_gold = sum(r["delta_em"] for r in sat_ex_gold) / len(sat_ex_gold)
    # When excluding confirmed truncations, ALREADY_SATURATED delta EM is exactly 0.0 and delta F1 is +0.1005!
    assert pytest.approx(sat_em_ex_gold, abs=1e-4) == 0.0000
    assert pytest.approx(sat_f1_ex_gold, abs=1e-4) == 0.1005
