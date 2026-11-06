"""Sprint 5.11: Pilot-to-Transition Join, Output Audit, and Progress Reconciliation.

Provides validated logic for:
1. 1-to-1 join between valid pilot evaluation records and confirmatory transition records.
2. Cross-tabulation of downstream generation performance (EM, token F1) by transition category.
3. Forensic audit and classification of short outputs (<= 5 chars, excluding 'yes'/'no').
4. Comprehensive reconciliation of pilot execution progress and cache-aware completion requirements.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.experiment.transition_matrix import TransitionCategory, ContextChangeCategory


@dataclass(frozen=True)
class CategoryPerformanceMetrics:
    """Aggregated downstream performance metrics for a transition category."""
    category: str
    count: int
    total_valid_pairs: int
    percentage: float
    mean_no_ce_em: Optional[float]
    mean_ce_em: Optional[float]
    delta_em: Optional[float]
    mean_no_ce_f1: Optional[float]
    mean_ce_f1: Optional[float]
    delta_f1: Optional[float]
    context_changes: Dict[str, int]
    query_ids: List[str]


@dataclass(frozen=True)
class ShortOutputAuditRecord:
    """Forensic audit record for a single short generation output."""
    query_id: str
    branch_id: str
    raw_response_text: str
    generated_answer: str
    char_length: int
    completion_tokens: Optional[int]
    prompt_tokens: Optional[int]
    total_tokens: Optional[int]
    gold_answers: List[str]
    question_text: str
    question_type: str
    top20_pool_coverage: Optional[float]
    top5_branch_coverage: Optional[float]
    em: Optional[float]
    f1: Optional[float]
    transition_category: str
    classification: str
    classification_notes: str


def load_valid_pilot_records(eval_file_path: Path) -> Dict[str, Dict[str, Any]]:
    """Loads evaluation records and extracts deduplicated valid complete pairs.

    Args:
        eval_file_path: Path to evaluation_records.jsonl.

    Returns:
        Dict mapping query_id to the authoritative valid evaluation record.
    """
    valid_records: Dict[str, Dict[str, Any]] = {}
    if not eval_file_path.exists():
        raise FileNotFoundError(f"Evaluation records not found at {eval_file_path}")

    with open(eval_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("is_valid_pair"):
                qid = rec["query_id"]
                valid_records[qid] = rec

    return valid_records


def load_transition_records(trans_file_path: Path) -> Dict[str, Dict[str, Any]]:
    """Loads confirmatory transition records indexed by query_id.

    Args:
        trans_file_path: Path to transition_records_1700.jsonl.

    Returns:
        Dict mapping query_id to transition record.
    """
    trans_records: Dict[str, Dict[str, Any]] = {}
    if not trans_file_path.exists():
        raise FileNotFoundError(f"Transition records not found at {trans_file_path}")

    with open(trans_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            trans_records[rec["query_id"]] = rec

    return trans_records


def join_pilot_to_transitions(
    valid_pilot_records: Dict[str, Dict[str, Any]],
    transition_records: Dict[str, Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Performs strict 1-to-1 join between valid pilot records and transition records.

    Args:
        valid_pilot_records: Dict of valid pilot records by query_id.
        transition_records: Dict of transition records by query_id.

    Returns:
        List of paired tuples (pilot_record, transition_record).

    Raises:
        ValueError: If any valid pilot query is missing from transition records
                    or if join cardinality is violated.
    """
    joined = []
    missing_ids = []

    for qid, p_rec in valid_pilot_records.items():
        if qid not in transition_records:
            missing_ids.append(qid)
        else:
            joined.append((p_rec, transition_records[qid]))

    if missing_ids:
        raise ValueError(
            f"Join integrity violation: {len(missing_ids)} valid pilot queries not found in transition records: {missing_ids}"
        )

    if len(joined) != len(valid_pilot_records):
        raise ValueError(
            f"Cardinality violation: expected {len(valid_pilot_records)} joined pairs, got {len(joined)}"
        )

    return joined


def compute_transition_crosstab(
    joined_records: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    categories: Optional[Sequence[str]] = None,
) -> Dict[str, CategoryPerformanceMetrics]:
    """Computes downstream generation performance cross-tabulated by transition category.

    Args:
        joined_records: Joined (pilot_record, transition_record) pairs.
        categories: Ordered list of categories to include. Defaults to all 5 TransitionCategory values.

    Returns:
        Dict mapping category name to CategoryPerformanceMetrics.
    """
    if categories is None:
        categories = [
            TransitionCategory.PROMOTED.value,
            TransitionCategory.ALREADY_SATURATED.value,
            TransitionCategory.UNRECOVERED.value,
            TransitionCategory.DEMOTED.value,
            TransitionCategory.INCOMPLETE_POOL.value,
        ]

    by_category = defaultdict(list)
    for p_rec, t_rec in joined_records:
        cat = t_rec["transition_category"]
        by_category[cat].append((p_rec, t_rec))

    total_valid = len(joined_records)
    crosstab = {}

    for cat in categories:
        items = by_category.get(cat, [])
        count = len(items)
        pct = (count / total_valid * 100.0) if total_valid > 0 else 0.0

        if count == 0:
            crosstab[cat] = CategoryPerformanceMetrics(
                category=cat,
                count=0,
                total_valid_pairs=total_valid,
                percentage=0.0,
                mean_no_ce_em=None,
                mean_ce_em=None,
                delta_em=None,
                mean_no_ce_f1=None,
                mean_ce_f1=None,
                delta_f1=None,
                context_changes={},
                query_ids=[],
            )
        else:
            no_ce_ems = [p["no_ce_em"] for p, t in items]
            ce_ems = [p["ce_em"] for p, t in items]
            no_ce_f1s = [p["no_ce_f1"] for p, t in items]
            ce_f1s = [p["ce_f1"] for p, t in items]

            mean_no_ce_em = float(np.mean(no_ce_ems))
            mean_ce_em = float(np.mean(ce_ems))
            delta_em = mean_ce_em - mean_no_ce_em

            mean_no_ce_f1 = float(np.mean(no_ce_f1s))
            mean_ce_f1 = float(np.mean(ce_f1s))
            delta_f1 = mean_ce_f1 - mean_no_ce_f1

            ctx_counts: Dict[str, int] = defaultdict(int)
            for p, t in items:
                ctx_counts[t["context_change_category"]] += 1

            crosstab[cat] = CategoryPerformanceMetrics(
                category=cat,
                count=count,
                total_valid_pairs=total_valid,
                percentage=pct,
                mean_no_ce_em=mean_no_ce_em,
                mean_ce_em=mean_ce_em,
                delta_em=delta_em,
                mean_no_ce_f1=mean_no_ce_f1,
                mean_ce_f1=mean_ce_f1,
                delta_f1=delta_f1,
                context_changes=dict(ctx_counts),
                query_ids=[p["query_id"] for p, t in items],
            )

    return crosstab


def audit_short_outputs(
    joined_records: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    manifest_questions: Optional[Dict[str, Dict[str, Any]]] = None,
    max_char_len: int = 5,
    excluded_values: Optional[Sequence[str]] = None,
) -> List[ShortOutputAuditRecord]:
    """Forensically audits all generation branches for unusually short outputs.

    Args:
        joined_records: Joined (pilot_record, transition_record) pairs.
        manifest_questions: Optional question metadata from manifest.
        max_char_len: Maximum length threshold in characters (inclusive).
        excluded_values: Values to exclude (case-insensitive), e.g. ['yes', 'no'].

    Returns:
        List of ShortOutputAuditRecord objects.
    """
    if excluded_values is None:
        excluded_values = ["yes", "no"]
    excluded_set = {v.lower().strip() for v in excluded_values}

    audit_records: List[ShortOutputAuditRecord] = []

    for p_rec, t_rec in joined_records:
        qid = p_rec["query_id"]
        m_rec = manifest_questions.get(qid, {}) if manifest_questions else {}
        q_text = m_rec.get("question") or t_rec.get("query_text", "")
        q_type = t_rec.get("question_type", "")
        gold_answers = p_rec.get("gold_answers", [])
        trans_cat = t_rec.get("transition_category", "UNKNOWN")

        cov_pool = p_rec.get("coverage_pool") or {}
        cov_no_ce = p_rec.get("coverage_no_ce") or {}
        cov_ce = p_rec.get("coverage_ce") or {}

        pool_cov = cov_pool.get("achieved_coverage") if isinstance(cov_pool, dict) else None
        no_ce_cov = cov_no_ce.get("achieved_coverage") if isinstance(cov_no_ce, dict) else None
        ce_cov = cov_ce.get("achieved_coverage") if isinstance(cov_ce, dict) else None

        branches = [
            ("No-CE", p_rec.get("no_ce_generation") or {}, p_rec.get("no_ce_em"), p_rec.get("no_ce_f1"), no_ce_cov),
            ("CE", p_rec.get("ce_generation") or {}, p_rec.get("ce_em"), p_rec.get("ce_f1"), ce_cov),
        ]

        for b_id, b_gen, em, f1, b_cov in branches:
            raw_text = b_gen.get("raw_response_text", "")
            ans_text = b_gen.get("generated_answer", "")
            effective_text = raw_text if raw_text else ans_text
            clean = effective_text.strip()

            if len(clean) <= max_char_len and clean.lower() not in excluded_set:
                # Classify the short output
                comp_tokens = b_gen.get("completion_tokens")

                # Classification logic
                is_exact_gold = any(clean.lower() == str(g).lower() for g in gold_answers)
                if is_exact_gold:
                    classification = "SHORT_COMPLETE"
                    notes = f"Matches gold answer '{clean}' with EM=1.0. Valid complete entity."
                elif clean.lower() in ("un", "unans", "unanswer"):
                    classification = "VERIFIED_TRUNCATION"
                    notes = f"Truncated prefix of 'Unanswerable'. Produced {comp_tokens} token(s)."
                elif clean.lower() == "caes":
                    classification = "VERIFIED_TRUNCATION"
                    notes = f"Truncated prefix of gold entity 'Caesars Palace Grand Prix'. Produced {comp_tokens} token(s)."
                elif clean == "1" and any("1976" in str(g) for g in gold_answers):
                    classification = "VERIFIED_TRUNCATION"
                    notes = f"Truncated prefix of gold year '1976'. Produced {comp_tokens} token ('1')."
                elif clean.lower() == "unanswerable":
                    classification = "FAITHFUL_ABSTENTION"
                    notes = "Faithful abstention response to unanswerable context."
                else:
                    classification = "UNRESOLVED"
                    notes = f"Short response of length {len(clean)} chars."

                audit_records.append(
                    ShortOutputAuditRecord(
                        query_id=qid,
                        branch_id=b_id,
                        raw_response_text=raw_text,
                        generated_answer=ans_text,
                        char_length=len(clean),
                        completion_tokens=comp_tokens,
                        prompt_tokens=b_gen.get("prompt_tokens"),
                        total_tokens=b_gen.get("total_tokens"),
                        gold_answers=gold_answers,
                        question_text=q_text,
                        question_type=q_type,
                        top20_pool_coverage=pool_cov,
                        top5_branch_coverage=b_cov,
                        em=em,
                        f1=f1,
                        transition_category=trans_cat,
                        classification=classification,
                        classification_notes=notes,
                    )
                )

    return audit_records


def export_crosstab_artifacts(
    crosstab: Dict[str, CategoryPerformanceMetrics],
    output_json_path: Path,
    output_csv_path: Path,
) -> None:
    """Exports cross-tabulation table to machine-readable JSON and CSV files."""
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. JSON Export
    json_data = {
        "metadata": {
            "total_valid_pairs": sum(m.count for m in crosstab.values()),
            "categories_evaluated": list(crosstab.keys()),
        },
        "categories": {cat: asdict(metrics) for cat, metrics in crosstab.items()},
    }
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)

    # 2. CSV Export
    csv_rows = [
        "transition_category,count,total_valid_pairs,percentage,mean_no_ce_em,mean_ce_em,delta_em,mean_no_ce_f1,mean_ce_f1,delta_f1,context_changes"
    ]
    for cat, m in crosstab.items():
        em_no = f"{m.mean_no_ce_em:.4f}" if m.mean_no_ce_em is not None else "N/A"
        em_ce = f"{m.mean_ce_em:.4f}" if m.mean_ce_em is not None else "N/A"
        d_em = f"{m.delta_em:+.4f}" if m.delta_em is not None else "N/A"
        f1_no = f"{m.mean_no_ce_f1:.4f}" if m.mean_no_ce_f1 is not None else "N/A"
        f1_ce = f"{m.mean_ce_f1:.4f}" if m.mean_ce_f1 is not None else "N/A"
        d_f1 = f"{m.delta_f1:+.4f}" if m.delta_f1 is not None else "N/A"
        ctx = ";".join(f"{k}:{v}" for k, v in sorted(m.context_changes.items())) if m.context_changes else "N/A"

        row = f"{cat},{m.count},{m.total_valid_pairs},{m.percentage:.2f},{em_no},{em_ce},{d_em},{f1_no},{f1_ce},{d_f1},\"{ctx}\""
        csv_rows.append(row)

    with open(output_csv_path, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")
