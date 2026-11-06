"""Deterministic Pilot Manifest Generator for Sprint 4.4.

Samples N=100 eligible questions from the frozen Sprint 2 HotpotQA dataset substrate,
stratified across evidence-hop counts and question types using a fixed seed (42).
Computes SHA-256 fingerprints of source artifacts and the sampled manifest.
"""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Tuple


def compute_file_sha256(filepath: Path) -> str:
    """Computes SHA-256 checksum of a file on disk."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def sample_pilot_manifest(
    population_path: Path = Path("data/dataset_preparation/eligibility/population.jsonl"),
    questions_path: Path = Path("data/dataset_preparation/questions.jsonl"),
    evidence_path: Path = Path("data/dataset_preparation/evidence/required_evidence.jsonl"),
    corpus_path: Path = Path("data/dataset_preparation/corpus/corpus_documents.jsonl"),
    output_path: Path = Path("data/pilot/pilot_manifest.json"),
    target_n: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generates deterministic, stratified pilot manifest."""
    random.seed(seed)

    # 1. Compute source hashes for provenance
    source_artifacts = {
        "population_jsonl": {
            "path": str(population_path),
            "sha256": compute_file_sha256(population_path),
        },
        "questions_jsonl": {
            "path": str(questions_path),
            "sha256": compute_file_sha256(questions_path),
        },
        "required_evidence_jsonl": {
            "path": str(evidence_path),
            "sha256": compute_file_sha256(evidence_path),
        },
        "corpus_documents_jsonl": {
            "path": str(corpus_path),
            "sha256": compute_file_sha256(corpus_path),
        },
    }

    # 2. Load eligible question IDs from population
    eligible_qids = set()
    with open(population_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("eligible"):
                eligible_qids.add(d["question_id"])

    # 3. Load question metadata
    questions_by_id: Dict[str, Dict[str, Any]] = {}
    with open(questions_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["question_id"] in eligible_qids:
                questions_by_id[d["question_id"]] = d

    # 4. Stratify eligible population
    strata: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for qid in sorted(questions_by_id.keys()):
        q = questions_by_id[qid]
        ev_count = q["evidence_count"]
        q_type = q["question_type"]
        hop_stratum = "2-hop" if ev_count == 2 else ("3-hop" if ev_count == 3 else "4plus-hop")
        strata[(hop_stratum, q_type)].append(qid)

    # Stratum target allocations matching population distribution
    strata_targets = {
        ("2-hop", "bridge"): 52,
        ("2-hop", "comparison"): 15,
        ("3-hop", "bridge"): 21,
        ("3-hop", "comparison"): 3,
        ("4plus-hop", "bridge"): 7,
        ("4plus-hop", "comparison"): 2,
    }

    assert sum(strata_targets.values()) == target_n, f"Allocations sum to {sum(strata_targets.values())}, expected {target_n}"

    selected_questions: List[Dict[str, Any]] = []
    strata_counts: Dict[str, int] = {}

    for stratum_key, target_k in sorted(strata_targets.items()):
        stratum_name = f"{stratum_key[0]}_{stratum_key[1]}"
        pool_qids = strata[stratum_key]
        assert len(pool_qids) >= target_k, f"Insufficient candidates for stratum {stratum_key}: {len(pool_qids)} < {target_k}"

        # Deterministic sample using seeded RNG
        sampled_qids = random.sample(pool_qids, target_k)
        # Sort for stable ordering within stratum
        sampled_qids.sort()

        for qid in sampled_qids:
            q = questions_by_id[qid]
            selected_questions.append({
                "question_id": q["question_id"],
                "question": q["question"],
                "gold_answer": q["answer"],
                "question_type": q["question_type"],
                "difficulty_level": q["difficulty_level"],
                "evidence_count": q["evidence_count"],
                "stratum": stratum_name,
                "evidence_ids": q.get("evidence_ids", []),
            })

        strata_counts[stratum_name] = len(sampled_qids)

    # Sort final question list by question_id for canonical serialization
    selected_questions.sort(key=lambda x: x["question_id"])

    # Compute manifest fingerprint over sorted questions
    canonical_bytes = json.dumps(selected_questions, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_fingerprint = hashlib.sha256(canonical_bytes).hexdigest()

    manifest_data = {
        "manifest_version": "sprint4_4_feasibility_pilot_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "target_n": target_n,
        "total_selected": len(selected_questions),
        "manifest_fingerprint": manifest_fingerprint,
        "strata_counts": strata_counts,
        "source_artifacts": source_artifacts,
        "questions": selected_questions,
    }

    # Write manifest
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)

    return manifest_data


if __name__ == "__main__":
    manifest = sample_pilot_manifest()
    print(f"Generated pilot manifest with {manifest['total_selected']} questions.")
    print(f"Manifest fingerprint: {manifest['manifest_fingerprint']}")
    print(f"Strata breakdown: {manifest['strata_counts']}")
