"""Computes empirical dataset statistics from raw HotpotQA and 2WikiMultiHopQA files.

Adheres strictly to frozen Sprint 2 S2.4 and S2.5 specifications.
Does NOT fabricate or substitute published figures; computes directly from disk.
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_hotpotqa_statistics(raw_parquet_path: str | Path) -> Dict[str, Any]:
    """Computes exact empirical statistics for HotpotQA dev_distractor."""
    df = pd.read_parquet(raw_parquet_path)
    total_q = len(df)

    evidence_counts = []
    gold_titles_counts = []
    context_para_counts = []
    context_sent_counts = []
    evidence_sent_lengths = []
    context_sent_lengths = []
    evidence_densities = []
    co_location_single_doc = 0
    co_location_multi_doc = 0
    yes_no_count = 0

    ev_count_histogram: Dict[int, int] = {}
    coverage_feasibility: Dict[str, int] = {
        "supports_0_50_100 (m=2)": 0,
        "supports_0_33_67_100 (m=3)": 0,
        "supports_0_25_50_75_100 (m=4)": 0,
        "other_strata": 0
    }

    for _, row in df.iterrows():
        ans = str(row["answer"]).strip().lower()
        if ans in ("yes", "no"):
            yes_no_count += 1

        # Supporting facts
        sup_facts = row["supporting_facts"]
        titles = list(sup_facts["title"])
        sent_ids = list(sup_facts["sent_id"])
        m = len(titles)
        evidence_counts.append(m)
        ev_count_histogram[m] = ev_count_histogram.get(m, 0) + 1

        unique_gold_titles = set(str(t).strip() for t in titles)
        gold_titles_counts.append(len(unique_gold_titles))

        if len(unique_gold_titles) <= 1:
            co_location_single_doc += 1
        else:
            co_location_multi_doc += 1

        if m == 2:
            coverage_feasibility["supports_0_50_100 (m=2)"] += 1
        elif m == 3:
            coverage_feasibility["supports_0_33_67_100 (m=3)"] += 1
        elif m == 4:
            coverage_feasibility["supports_0_25_50_75_100 (m=4)"] += 1
        else:
            coverage_feasibility["other_strata"] += 1

        # Context
        context = row["context"]
        ctx_titles = list(context["title"])
        ctx_sentences = list(context["sentences"])
        context_para_counts.append(len(ctx_titles))

        total_ctx_sents = sum(len(s) for s in ctx_sentences)
        context_sent_counts.append(total_ctx_sents)

        density = m / total_ctx_sents if total_ctx_sents > 0 else 0.0
        evidence_densities.append(density)

        # Sentence lengths (word counts)
        title_to_sents = {str(t).strip(): list(s) for t, s in zip(ctx_titles, ctx_sentences)}
        for t, s_idx in zip(titles, sent_ids):
            t_str = str(t).strip()
            if t_str in title_to_sents and int(s_idx) < len(title_to_sents[t_str]):
                stext = title_to_sents[t_str][int(s_idx)]
                evidence_sent_lengths.append(len(stext.split()))

        for s_list in ctx_sentences:
            for stext in s_list:
                context_sent_lengths.append(len(str(stext).split()))

    ev_arr = np.array(evidence_counts)
    return {
        "dataset_name": "HotpotQA",
        "split": "dev_distractor",
        "num_questions": total_q,
        "yes_no_answers_pct": round(yes_no_count / total_q * 100, 2),
        "context_paragraphs": {
            "mean": round(float(np.mean(context_para_counts)), 3),
            "min": int(np.min(context_para_counts)),
            "max": int(np.max(context_para_counts))
        },
        "context_sentences": {
            "mean": round(float(np.mean(context_sent_counts)), 3),
            "min": int(np.min(context_sent_counts)),
            "max": int(np.max(context_sent_counts))
        },
        "evidence_counts": {
            "mean": round(float(np.mean(ev_arr)), 3),
            "median": float(np.median(ev_arr)),
            "std": round(float(np.std(ev_arr)), 3),
            "min": int(np.min(ev_arr)),
            "max": int(np.max(ev_arr)),
            "histogram": {f"count_{k}": v for k, v in sorted(ev_count_histogram.items())},
            "proportions": {
                "2_facts_pct": round(ev_count_histogram.get(2, 0) / total_q * 100, 2),
                "3_facts_pct": round(ev_count_histogram.get(3, 0) / total_q * 100, 2),
                "4_facts_pct": round(ev_count_histogram.get(4, 0) / total_q * 100, 2),
                "5plus_facts_pct": round(sum(v for k, v in ev_count_histogram.items() if k >= 5) / total_q * 100, 2)
            }
        },
        "evidence_documents_per_question": {
            "mean": round(float(np.mean(gold_titles_counts)), 3),
            "fraction_single_document": round(co_location_single_doc / total_q, 4),
            "fraction_multi_document": round(co_location_multi_doc / total_q, 4)
        },
        "evidence_density": {
            "mean": round(float(np.mean(evidence_densities)), 4),
            "median": round(float(np.median(evidence_densities)), 4)
        },
        "sentence_length_words": {
            "evidence_sentence_mean": round(float(np.mean(evidence_sent_lengths)), 2),
            "context_sentence_mean": round(float(np.mean(context_sent_lengths)), 2)
        },
        "coverage_feasibility_strata": coverage_feasibility
    }


def compute_2wiki_statistics(raw_parquet_path: str | Path) -> Dict[str, Any]:
    """Computes exact empirical statistics for 2WikiMultiHopQA dev."""
    df = pd.read_parquet(raw_parquet_path)
    total_q = len(df)

    evidence_counts = []
    gold_titles_counts = []
    context_para_counts = []
    context_sent_counts = []
    triples_counts = []
    co_location_single_doc = 0
    co_location_multi_doc = 0
    yes_no_count = 0
    ev_count_histogram: Dict[int, int] = {}

    for _, row in df.iterrows():
        ans = str(row["answer"]).strip().lower()
        if ans in ("yes", "no"):
            yes_no_count += 1

        sup_facts = row["supporting_facts"]
        if isinstance(sup_facts, str):
            try:
                sup_facts = json.loads(sup_facts)
            except Exception:
                sup_facts = []

        titles = []
        if isinstance(sup_facts, (list, np.ndarray)):
            for item in sup_facts:
                if isinstance(item, (list, tuple, np.ndarray)) and len(item) > 0:
                    titles.append(item[0])
                elif isinstance(item, dict) and "title" in item:
                    titles.append(item["title"])

        m = len(titles)
        evidence_counts.append(m)
        ev_count_histogram[m] = ev_count_histogram.get(m, 0) + 1

        unique_titles = set(str(t).strip() for t in titles)
        gold_titles_counts.append(len(unique_titles))
        if len(unique_titles) <= 1:
            co_location_single_doc += 1
        else:
            co_location_multi_doc += 1

        # Context
        ctx = row["context"]
        if isinstance(ctx, str):
            try:
                ctx = json.loads(ctx)
            except Exception:
                ctx = []

        if isinstance(ctx, (list, np.ndarray)):
            context_para_counts.append(len(ctx))
            s_count = 0
            for p in ctx:
                if isinstance(p, (list, tuple, np.ndarray)) and len(p) > 1:
                    s_list = p[1]
                    if isinstance(s_list, (list, np.ndarray)):
                        s_count += len(s_list)
            context_sent_counts.append(s_count)

        evidences = row.get("evidences")
        if isinstance(evidences, str):
            try:
                evidences = json.loads(evidences)
            except Exception:
                evidences = []
        if isinstance(evidences, (list, np.ndarray)):
            triples_counts.append(len(evidences))


    ev_arr = np.array(evidence_counts)
    return {
        "dataset_name": "2WikiMultiHopQA",
        "split": "dev",
        "num_questions": total_q,
        "yes_no_answers_pct": round(yes_no_count / total_q * 100, 2),
        "context_paragraphs": {
            "mean": round(float(np.mean(context_para_counts)), 3) if context_para_counts else 0.0
        },
        "context_sentences": {
            "mean": round(float(np.mean(context_sent_counts)), 3) if context_sent_counts else 0.0
        },
        "evidence_counts": {
            "mean": round(float(np.mean(ev_arr)), 3),
            "median": float(np.median(ev_arr)),
            "std": round(float(np.std(ev_arr)), 3),
            "min": int(np.min(ev_arr)),
            "max": int(np.max(ev_arr)),
            "histogram": {f"count_{k}": v for k, v in sorted(ev_count_histogram.items())},
            "proportions": {
                "2_facts_pct": round(ev_count_histogram.get(2, 0) / total_q * 100, 2),
                "3_facts_pct": round(ev_count_histogram.get(3, 0) / total_q * 100, 2),
                "4_facts_pct": round(ev_count_histogram.get(4, 0) / total_q * 100, 2),
                "5plus_facts_pct": round(sum(v for k, v in ev_count_histogram.items() if k >= 5) / total_q * 100, 2)
            }
        },
        "evidence_documents_per_question": {
            "mean": round(float(np.mean(gold_titles_counts)), 3),
            "fraction_single_document": round(co_location_single_doc / total_q, 4),
            "fraction_multi_document": round(co_location_multi_doc / total_q, 4)
        },
        "structured_evidence_triples": {
            "mean": round(float(np.mean(triples_counts)), 3) if triples_counts else 0.0
        }
    }


def generate_all_statistics(output_path: str | Path = "dataset_statistics.json") -> Dict[str, Any]:
    """Generates combined empirical statistics and writes to JSON."""
    hp_path = Path("data/raw/benchmarks/hotpotqa/hotpot_dev_distractor_v1.parquet")
    tw_path = Path("data/raw/benchmarks/2wikimultihopqa/2wiki_dev_v1.parquet")

    logger.info("[Statistics] Computing HotpotQA empirical statistics...")
    hp_stats = compute_hotpotqa_statistics(hp_path)

    logger.info("[Statistics] Computing 2WikiMultiHopQA empirical statistics...")
    tw_stats = compute_2wiki_statistics(tw_path)

    combined = {
        "metadata": {
            "description": "Empirical dataset statistics computed directly from raw benchmark files",
            "computation_timestamp": pd.Timestamp.now().isoformat(),
            "hotpotqa_source": str(hp_path),
            "2wiki_source": str(tw_path)
        },
        "hotpotqa": hp_stats,
        "twowiki_multihopqa": tw_stats
    }

    out_p = Path(output_path)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    logger.info("[Statistics] Written empirical statistics to %s", out_p)

    # Also mirror to data/
    mirror_p = Path("data/dataset_statistics.json")
    with open(mirror_p, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    return combined


if __name__ == "__main__":
    generate_all_statistics()
