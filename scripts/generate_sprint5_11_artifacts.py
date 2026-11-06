"""Sprint 5.11 Execution Script: Generates all artifacts for Sprint 5.11."""

import json
from pathlib import Path
import sys

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment.pilot_transition_join import (
    load_valid_pilot_records,
    load_transition_records,
    join_pilot_to_transitions,
    compute_transition_crosstab,
    audit_short_outputs,
    export_crosstab_artifacts,
)

def main():
    base_dir = Path(".")
    eval_file = base_dir / "data/pilot/runs/pilot_20k_5n_20261027_183528/evaluation_records.jsonl"
    trans_file = base_dir / "data/experiments/confirmatory_1700/transition_records_1700.jsonl"
    manifest_file = base_dir / "data/pilot/pilot_manifest.json"

    json_out = base_dir / "data/experiments/confirmatory_1700/pilot_transition_crosstab.json"
    csv_out = base_dir / "data/experiments/confirmatory_1700/pilot_transition_crosstab.csv"

    print("Step 1: Loading valid pilot records...")
    valid_pilot = load_valid_pilot_records(eval_file)
    print(f"Loaded {len(valid_pilot)} valid complete pairs.")

    print("Step 2: Loading transition records...")
    trans_records = load_transition_records(trans_file)
    print(f"Loaded {len(trans_records)} transition records.")

    print("Step 3: Loading manifest questions...")
    manifest_questions = {}
    with open(manifest_file, "r", encoding="utf-8") as f:
        m_data = json.load(f)
        for q in m_data.get("questions", []):
            manifest_questions[q["question_id"]] = q
    print(f"Loaded {len(manifest_questions)} manifest questions.")

    print("Step 4: Joining pilot to transitions...")
    joined = join_pilot_to_transitions(valid_pilot, trans_records)
    print(f"Successfully joined {len(joined)} valid pairs (1-to-1).")

    print("Step 5: Computing cross-tabulation...")
    crosstab = compute_transition_crosstab(joined)

    print("\n" + "=" * 115)
    print("TASK 1: PILOT DOWNSTREAM PERFORMANCE BY TRANSITION CATEGORY")
    print("=" * 115)
    print(f"{'Category':<18} | {'N':<4} | {'Share':<6} | {'No-CE EM':<9} | {'CE EM':<9} | {'Delta EM':<9} | {'No-CE F1':<9} | {'CE F1':<9} | {'Delta F1':<9} | {'Context Changes'}")
    print("-" * 115)
    for cat, m in crosstab.items():
        em_no = f"{m.mean_no_ce_em:.4f}" if m.mean_no_ce_em is not None else "N/A"
        em_ce = f"{m.mean_ce_em:.4f}" if m.mean_ce_em is not None else "N/A"
        d_em = f"{m.delta_em:+.4f}" if m.delta_em is not None else "N/A"
        f1_no = f"{m.mean_no_ce_f1:.4f}" if m.mean_no_ce_f1 is not None else "N/A"
        f1_ce = f"{m.mean_ce_f1:.4f}" if m.mean_ce_f1 is not None else "N/A"
        d_f1 = f"{m.delta_f1:+.4f}" if m.delta_f1 is not None else "N/A"
        ctx = "; ".join(f"{k}:{v}" for k, v in sorted(m.context_changes.items())) if m.context_changes else "N/A"
        print(f"{cat:<18} | {m.count:<4} | {m.percentage:>5.1f}% | {em_no:<9} | {em_ce:<9} | {d_em:<9} | {f1_no:<9} | {f1_ce:<9} | {d_f1:<9} | {ctx}")

    print("Step 6: Exporting cross-tabulation artifacts...")
    export_crosstab_artifacts(crosstab, json_out, csv_out)
    print(f"Saved JSON: {json_out}")
    print(f"Saved CSV:  {csv_out}")

    print("\n" + "=" * 115)
    print("TASK 2: FORENSIC AUDIT OF SHORT OUTPUTS (<= 5 chars, excluding 'yes'/'no')")
    print("=" * 115)
    short_records = audit_short_outputs(joined, manifest_questions, max_char_len=5)
    print(f"Found {len(short_records)} short outputs across 40 generation instances:")
    for idx, s in enumerate(short_records, start=1):
        print(f"\n[{idx}] Query: {s.query_id[:8]}... | Branch: {s.branch_id} | Class: {s.classification}")
        print(f"    Raw Response: '{s.raw_response_text}' (len={s.char_length}, comp_tokens={s.completion_tokens})")
        print(f"    Gold Answers: {s.gold_answers}")
        print(f"    Question:     '{s.question_text}'")
        print(f"    EM: {s.em} | F1: {s.f1} | Transition: {s.transition_category}")
        print(f"    Notes: {s.classification_notes}")

    # Search specifically for Un, Caes, Unanswer in raw evaluation_records.jsonl
    print("\n" + "=" * 115)
    print("TASK 2 (Continued): Historical Target String Search in evaluation_records.jsonl")
    print("=" * 115)
    all_eval_lines = []
    with open(eval_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_eval_lines.append(json.loads(line))

    historical_occurrences = []
    for line_idx, rec in enumerate(all_eval_lines, start=1):
        for b_name, b_key in [("No-CE", "no_ce_generation"), ("CE", "ce_generation")]:
            b = rec.get(b_key) or {}
            raw = b.get("raw_response_text", "")
            ans = b.get("generated_answer", "")
            for target in ["Un", "Caes", "Unanswer"]:
                if raw == target or ans == target:
                    historical_occurrences.append({
                        "line": line_idx,
                        "query_id": rec.get("query_id"),
                        "branch": b_name,
                        "target": target,
                        "raw": raw,
                        "tokens": b.get("completion_tokens"),
                        "is_valid_pair": rec.get("is_valid_pair", False),
                    })

    print(f"Found {len(historical_occurrences)} historical occurrences of exact targets 'Un', 'Caes', or 'Unanswer':")
    for h in historical_occurrences:
        print(f"  Line {h['line']:<2} | QID: {h['query_id'][:8]} | Branch: {h['branch']:<5} | Target: '{h['target']:<8}' | Tokens: {h['tokens']} | ValidPair: {h['is_valid_pair']}")

if __name__ == "__main__":
    main()
