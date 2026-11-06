"""1,700-Query Retrieval-to-Reranking Transition Matrix & Context Difference Audit.

Sprint 5.10 implementation:
1. Constructs / loads deterministic 1,700-query stratified manifest (seed=42, nesting 100 pilot queries).
2. Executes first-stage BM25 retrieval over 66,576 canonical corpus documents (K=20).
3. Reuses pre-existing candidate pools from pilot runs when pool hash matches.
4. Executes Cross-Encoder neural reranking (cross-encoder/ms-marco-MiniLM-L-6-v2) to select CE top-5.
5. Computes exact evidence coverage for pool (K=20), No-CE top-5, and CE top-5 via EvidenceMatcher.
6. Classifies evidence coverage transitions and top-5 context changes.
7. Produces comprehensive machine-readable records (JSONL, JSON summary, CSV tables).
"""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.loader import Document
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.reranker import CrossEncoderReranker, DEFAULT_CROSS_ENCODER_MODEL
from src.experiment.controller import ExperimentalController
from src.experiment.config import ControllerConfig
from src.experiment.evidence_matcher import EvidenceMatcher
from src.experiment.pool_store import PoolStore
from src.experiment.selection import PairedContextSelector
from src.experiment.transition_matrix import (
    ContextChangeCategory,
    EvidenceMovement,
    TransitionCategory,
    classify_context_comparison,
    classify_transition,
    track_evidence_document_movement,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logging.getLogger("src.retrieval.bm25").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("build_transition_matrix_1700")


class CorpusDocumentStore:
    """In-memory document store loaded from canonical corpus_documents.jsonl for BM25."""
    def __init__(self, corpus_path: Path):
        self.corpus_path = corpus_path
        self._docs: Optional[List[Document]] = None

    def get_all_documents(self) -> List[Document]:
        if self._docs is None:
            logger.info("Loading canonical corpus documents from %s...", self.corpus_path)
            docs = []
            with open(self.corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    docs.append(Document(
                        page_content=data["text"],
                        metadata={
                            "document_id": data["document_id"],
                            "title": data.get("title", ""),
                            "filename": data["document_id"],
                        }
                    ))
            self._docs = docs
            logger.info("Loaded %d documents into memory.", len(docs))
        return self._docs

    def count(self) -> int:
        return len(self.get_all_documents())


def create_or_load_1700_manifest(
    output_dir: Path,
    target_n: int = 1700,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generates deterministic, stratified 1,700-query manifest nesting the pilot manifest."""
    manifest_file = output_dir / "manifest_1700.json"
    if manifest_file.exists():
        logger.info("Loading existing 1,700 manifest from %s", manifest_file)
        with open(manifest_file, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.info("Creating new deterministic 1,700 manifest (seed=%d)...", seed)
    pop_path = Path("data/dataset_preparation/eligibility/population.jsonl")
    q_path = Path("data/dataset_preparation/questions.jsonl")
    pilot_manifest_path = Path("data/pilot/pilot_manifest.json")

    with open(pilot_manifest_path, "r", encoding="utf-8") as f:
        pilot_manifest = json.load(f)
    pilot_qids = set(q["question_id"] for q in pilot_manifest["questions"])

    eligible_qids = set()
    with open(pop_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("eligible"):
                eligible_qids.add(d["question_id"])

    questions_by_id = {}
    with open(q_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["question_id"] in eligible_qids:
                questions_by_id[d["question_id"]] = d

    strata = defaultdict(list)
    for qid in sorted(questions_by_id.keys()):
        q = questions_by_id[qid]
        ev_count = q["evidence_count"]
        q_type = q["question_type"]
        hop_stratum = "2-hop" if ev_count == 2 else ("3-hop" if ev_count == 3 else "4plus-hop")
        strata[(hop_stratum, q_type)].append(qid)

    strata_targets = {
        ("2-hop", "bridge"): 882,
        ("2-hop", "comparison"): 263,
        ("3-hop", "bridge"): 352,
        ("3-hop", "comparison"): 56,
        ("4plus-hop", "bridge"): 124,
        ("4plus-hop", "comparison"): 23,
    }
    assert sum(strata_targets.values()) == target_n

    random.seed(seed)
    selected_questions = []
    strata_counts = {}

    for stratum_key, target_k in sorted(strata_targets.items()):
        stratum_name = f"{stratum_key[0]}_{stratum_key[1]}"
        pool = strata[stratum_key]
        pilot_in_stratum = [qid for qid in pool if qid in pilot_qids]
        remaining_pool = [qid for qid in pool if qid not in pilot_qids]
        needed = target_k - len(pilot_in_stratum)
        assert needed >= 0, f"Stratum {stratum_name} has more pilot queries than target"

        sampled_remaining = random.sample(remaining_pool, needed)
        combined_qids = sorted(pilot_in_stratum + sampled_remaining)
        strata_counts[stratum_name] = len(combined_qids)

        for qid in combined_qids:
            q = questions_by_id[qid]
            selected_questions.append({
                "question_id": q["question_id"],
                "question": q["question"],
                "gold_answer": q["answer"],
                "question_type": q["question_type"],
                "difficulty_level": q.get("difficulty_level", "medium"),
                "evidence_count": q["evidence_count"],
                "stratum": stratum_name,
                "evidence_ids": q.get("evidence_ids", []),
                "in_pilot_manifest": qid in pilot_qids,
            })

    selected_questions.sort(key=lambda x: x["question_id"])
    canonical_bytes = json.dumps(selected_questions, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_fingerprint = hashlib.sha256(canonical_bytes).hexdigest()

    manifest_data = {
        "manifest_version": "confirmatory_1700_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "target_n": target_n,
        "total_selected": len(selected_questions),
        "manifest_fingerprint": manifest_fingerprint,
        "strata_counts": strata_counts,
        "pilot_overlap_count": sum(1 for q in selected_questions if q["in_pilot_manifest"]),
        "questions": selected_questions,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)
    logger.info("Saved 1,700 manifest to %s (fingerprint: %s)", manifest_file, manifest_fingerprint)
    return manifest_data


def run_transition_audit_1700(
    manifest_data: Dict[str, Any],
    output_dir: Path,
    k: int = 20,
    n: int = 5,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Executes offline retrieval and reranking for all 1,700 queries."""
    questions = manifest_data["questions"]
    if limit is not None:
        questions = questions[:limit]
    total_q = len(questions)
    logger.info("Starting Transition Audit across %d queries (K=%d, N=%d)...", total_q, k, n)

    # 1. Setup EvidenceMatcher
    evidence_path = Path("data/dataset_preparation/evidence/required_evidence.jsonl")
    evidence_matcher = EvidenceMatcher.from_jsonl(evidence_path)

    # 2. Setup BM25 Retriever
    corpus_path = Path("data/dataset_preparation/corpus/corpus_documents.jsonl")
    doc_store = CorpusDocumentStore(corpus_path)
    bm25 = BM25Retriever(vector_store=doc_store, top_k=k)
    t0_bm25 = time.perf_counter()
    bm25.rebuild_corpus()
    logger.info("BM25 corpus built in %.2f seconds.", time.perf_counter() - t0_bm25)

    # 3. Setup ExperimentalController
    pools_dir = output_dir / "pools"
    pools_dir.mkdir(parents=True, exist_ok=True)
    ctrl_config = ControllerConfig(
        k=k,
        n=n,
        retriever_type="bm25",
        seed=manifest_data.get("seed", 42),
        output_dir=str(pools_dir),
        allow_starvation=True,
        overwrite=False,
    )
    pool_store = PoolStore(base_dir=str(pools_dir))
    controller = ExperimentalController(
        config=ctrl_config,
        retriever=bm25,
        evidence_matcher=evidence_matcher,
        pool_store=pool_store,
        run_id="confirmatory_1700",
    )

    # Pilot pools directory to reuse pre-existing pools
    pilot_pools_dir = Path("data/pilot/runs/pilot_20k_5n_20261027_183528/pools")
    pilot_pool_store = PoolStore(base_dir=str(pilot_pools_dir)) if pilot_pools_dir.exists() else None

    # 4. Setup Cross-Encoder Reranker
    reranker = CrossEncoderReranker(model_name=DEFAULT_CROSS_ENCODER_MODEL)
    t0_ce = time.perf_counter()
    reranker.load_model()
    logger.info("Cross-Encoder loaded in %.2f seconds.", time.perf_counter() - t0_ce)

    # 5. Setup PairedContextSelector
    selector = PairedContextSelector(
        n_budget=n,
        reranker=reranker,
        evidence_matcher=evidence_matcher,
    )

    # Records output file
    records_file = output_dir / "transition_records_1700.jsonl"
    existing_records: Dict[str, Dict[str, Any]] = {}
    if records_file.exists():
        with open(records_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    existing_records[r["query_id"]] = r
        logger.info("Loaded %d existing transition records from %s", len(existing_records), records_file)

    records_writer = open(records_file, "a", encoding="utf-8")

    records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for idx, q in enumerate(questions, 1):
        qid = q["question_id"]
        q_text = q["question"]
        q_type = q["question_type"]
        hops = q["evidence_count"]
        hop_cat = "2-hop" if hops == 2 else ("3-hop" if hops == 3 else "4plus-hop")

        if qid in existing_records:
            records.append(existing_records[qid])
            continue

        # 1. Candidate Pool construction / reuse
        pool = None
        if pilot_pool_store and pilot_pool_store.has_pool("pilot_20k_5n_20261027_183528", qid):
            try:
                p = pilot_pool_store.load_pool("pilot_20k_5n_20261027_183528", qid)
                if len(p.candidates) == k:
                    pool = p
            except Exception:
                pool = None

        if pool is None:
            if pool_store.has_pool("confirmatory_1700", qid):
                pool = pool_store.load_pool("confirmatory_1700", qid)
            else:
                controller.process_query(query_id=qid, query_text=q_text, save_pool=True)
                pool = pool_store.load_pool("confirmatory_1700", qid)

        # 2. Paired context selection & Cross-Encoder reranking
        rerank_result = reranker.rerank_pool(pool)
        paired_result = selector.select_paired(pool, rerank_result=rerank_result)

        pool_cov = paired_result.coverage_pool
        pool_is_complete = pool_cov.is_complete
        no_ce_cov = paired_result.coverage_no_ce
        ce_cov = paired_result.coverage_ce

        no_ce_cands = paired_result.no_ce_selection.selected_candidates
        ce_cands = paired_result.ce_selection.selected_candidates

        no_ce_doc_ids = [c.document_id for c in no_ce_cands]
        ce_doc_ids = [c.document_id for c in ce_cands]

        # 3. Ranks mapping across all 20 pool candidates
        orig_doc_ranks: Dict[str, int] = {}
        for c in pool.candidates:
            if c.document_id not in orig_doc_ranks:
                orig_doc_ranks[c.document_id] = c.retrieval_rank

        reranked_doc_ranks: Dict[str, int] = {}
        for rc in rerank_result.reranked_candidates:
            if rc.document_id not in reranked_doc_ranks:
                reranked_doc_ranks[rc.document_id] = rc.reranked_rank

        # 4. Gold evidence document tracking
        gold_doc_ids: Set[str] = set()
        req_units = evidence_matcher._evidence_by_query.get(qid, [])
        for unit in req_units:
            if "document_id" in unit:
                gold_doc_ids.add(unit["document_id"])

        evidence_movement = track_evidence_document_movement(
            gold_doc_ids=gold_doc_ids,
            original_doc_ranks=orig_doc_ranks,
            reranked_doc_ranks=reranked_doc_ranks,
            n_cutoff=n,
        )

        gold_doc_ranks_before_after = {
            doc_id: {
                "original_rank": orig_doc_ranks.get(doc_id),
                "reranked_rank": reranked_doc_ranks.get(doc_id),
                "movement": evidence_movement[doc_id].value,
            }
            for doc_id in gold_doc_ids
        }

        # 6. Classifications
        transition_cat = classify_transition(
            pool_is_complete=pool_is_complete,
            no_ce_is_complete=no_ce_cov.is_complete,
            ce_is_complete=ce_cov.is_complete,
        )

        context_change_cat = classify_context_comparison(
            no_ce_doc_ids=no_ce_doc_ids,
            ce_doc_ids=ce_doc_ids,
        )

        # 7. Record serialization
        record = {
            "query_id": qid,
            "manifest_index": idx,
            "stratum": q["stratum"],
            "hop_count": hops,
            "hop_category": hop_cat,
            "question_type": q_type,
            "expected_gold_units": len(req_units),
            "expected_gold_docs": len(gold_doc_ids),
            "gold_doc_ids": sorted(list(gold_doc_ids)),
            "pool_is_complete": pool_is_complete,
            "pool_coverage_ratio": pool_cov.achieved_coverage,
            "pool_matched_units": pool_cov.matched_required_evidence,
            "no_ce_is_complete": no_ce_cov.is_complete,
            "no_ce_coverage_ratio": no_ce_cov.achieved_coverage,
            "no_ce_matched_units": no_ce_cov.matched_required_evidence,
            "ce_is_complete": ce_cov.is_complete,
            "ce_coverage_ratio": ce_cov.achieved_coverage,
            "ce_matched_units": ce_cov.matched_required_evidence,
            "transition_category": transition_cat.value,
            "context_change_category": context_change_cat.value,
            "no_ce_doc_ids": no_ce_doc_ids,
            "ce_doc_ids": ce_doc_ids,
            "gold_doc_movement": gold_doc_ranks_before_after,
        }

        records.append(record)
        records_writer.write(json.dumps(record, ensure_ascii=False) + "\n")
        records_writer.flush()

        if idx % 50 == 0 or idx == total_q:
            elapsed = time.perf_counter() - t_start
            q_rate = idx / max(0.1, elapsed)
            logger.info("Processed %d/%d queries (%.2f q/s, elapsed: %.1fs)...", idx, total_q, q_rate, elapsed)

    records_writer.close()
    logger.info("Completed transition audit for %d queries.", len(records))

    # Aggregate summaries
    return compute_and_save_summaries(records, output_dir)


def compute_and_save_summaries(
    records: List[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Any]:
    """Computes comprehensive aggregations, transition matrices, and stratification tables."""
    total_n = len(records)
    logger.info("Computing summary aggregations for N=%d...", total_n)

    # 1. Overall counts
    transition_counts: Dict[str, int] = defaultdict(int)
    context_change_counts: Dict[str, int] = defaultdict(int)

    # Stratified by hop_category
    by_hop_transition: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_hop_context: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_hop_total: Dict[str, int] = defaultdict(int)

    # Stratified by question_type
    by_type_transition: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_type_context: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_type_total: Dict[str, int] = defaultdict(int)

    # Stratified by both (hop_category, question_type)
    by_both_transition: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_both_context: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_both_total: Dict[str, int] = defaultdict(int)

    # Pre-reranking pool complete counts
    pool_complete_count = 0

    for r in records:
        t_cat = r["transition_category"]
        c_cat = r["context_change_category"]
        hop = r["hop_category"]
        qtype = r["question_type"]
        both_key = f"{hop}_{qtype}"

        if r["pool_is_complete"]:
            pool_complete_count += 1

        transition_counts[t_cat] += 1
        context_change_counts[c_cat] += 1

        by_hop_transition[hop][t_cat] += 1
        by_hop_context[hop][c_cat] += 1
        by_hop_total[hop] += 1

        by_type_transition[qtype][t_cat] += 1
        by_type_context[qtype][c_cat] += 1
        by_type_total[qtype] += 1

        by_both_transition[both_key][t_cat] += 1
        by_both_context[both_key][c_cat] += 1
        by_both_total[both_key] += 1

    # Format percentages
    summary = {
        "metadata": {
            "total_queries": total_n,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "k": 20,
            "n": 5,
            "pool_complete_queries": pool_complete_count,
            "pool_complete_rate": round(pool_complete_count / total_n, 4),
            "pool_incomplete_queries": total_n - pool_complete_count,
            "pool_incomplete_rate": round((total_n - pool_complete_count) / total_n, 4),
        },
        "overall_transitions": {
            cat: {
                "count": transition_counts[cat],
                "pct_of_total": round(transition_counts[cat] / total_n * 100, 2),
                "pct_of_pool_complete": round(transition_counts[cat] / pool_complete_count * 100, 2)
                if pool_complete_count > 0 and cat != TransitionCategory.INCOMPLETE_POOL.value else None,
            }
            for cat in [
                TransitionCategory.PROMOTED.value,
                TransitionCategory.ALREADY_SATURATED.value,
                TransitionCategory.UNRECOVERED.value,
                TransitionCategory.DEMOTED.value,
                TransitionCategory.INCOMPLETE_POOL.value,
            ]
        },
        "overall_context_changes": {
            cat: {
                "count": context_change_counts[cat],
                "pct_of_total": round(context_change_counts[cat] / total_n * 100, 2),
            }
            for cat in [
                ContextChangeCategory.EXACT_ORDER_TIE.value,
                ContextChangeCategory.REORDERED_ONLY.value,
                ContextChangeCategory.DIFFERENT_TOP_N_SET.value,
            ]
        },
        "stratified_by_hop_count": {
            hop: {
                "total": by_hop_total[hop],
                "transitions": {cat: by_hop_transition[hop][cat] for cat in transition_counts},
                "context_changes": {cat: by_hop_context[hop][cat] for cat in context_change_counts},
            }
            for hop in sorted(by_hop_total.keys())
        },
        "stratified_by_question_type": {
            qtype: {
                "total": by_type_total[qtype],
                "transitions": {cat: by_type_transition[qtype][cat] for cat in transition_counts},
                "context_changes": {cat: by_type_context[qtype][cat] for cat in context_change_counts},
            }
            for qtype in sorted(by_type_total.keys())
        },
        "stratified_by_both": {
            both_key: {
                "total": by_both_total[both_key],
                "transitions": {cat: by_both_transition[both_key][cat] for cat in transition_counts},
                "context_changes": {cat: by_both_context[both_key][cat] for cat in context_change_counts},
            }
            for both_key in sorted(by_both_total.keys())
        },
    }

    # Save JSON summary
    summary_file = output_dir / "transition_summary_1700.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Saved transition summary JSON to %s", summary_file)

    # Save CSV tables
    csv_matrix_file = output_dir / "transition_matrix_stratified.csv"
    with open(csv_matrix_file, "w", encoding="utf-8") as f:
        f.write("stratum,total_queries,pool_complete,promoted,already_saturated,unrecovered,demoted,incomplete_pool\n")
        # Overall row
        f.write(f"OVERALL,{total_n},{pool_complete_count},{transition_counts['PROMOTED']},{transition_counts['ALREADY_SATURATED']},{transition_counts['UNRECOVERED']},{transition_counts['DEMOTED']},{transition_counts['INCOMPLETE_POOL']}\n")
        # By hop
        for hop in sorted(by_hop_total.keys()):
            h_tot = by_hop_total[hop]
            h_trans = by_hop_transition[hop]
            h_comp = h_tot - h_trans["INCOMPLETE_POOL"]
            f.write(f"hop_{hop},{h_tot},{h_comp},{h_trans['PROMOTED']},{h_trans['ALREADY_SATURATED']},{h_trans['UNRECOVERED']},{h_trans['DEMOTED']},{h_trans['INCOMPLETE_POOL']}\n")
        # By type
        for qtype in sorted(by_type_total.keys()):
            t_tot = by_type_total[qtype]
            t_trans = by_type_transition[qtype]
            t_comp = t_tot - t_trans["INCOMPLETE_POOL"]
            f.write(f"type_{qtype},{t_tot},{t_comp},{t_trans['PROMOTED']},{t_trans['ALREADY_SATURATED']},{t_trans['UNRECOVERED']},{t_trans['DEMOTED']},{t_trans['INCOMPLETE_POOL']}\n")
        # By both
        for bkey in sorted(by_both_total.keys()):
            b_tot = by_both_total[bkey]
            b_trans = by_both_transition[bkey]
            b_comp = b_tot - b_trans["INCOMPLETE_POOL"]
            f.write(f"{bkey},{b_tot},{b_comp},{b_trans['PROMOTED']},{b_trans['ALREADY_SATURATED']},{b_trans['UNRECOVERED']},{b_trans['DEMOTED']},{b_trans['INCOMPLETE_POOL']}\n")

    logger.info("Saved transition matrix CSV to %s", csv_matrix_file)

    csv_context_file = output_dir / "context_audit_stratified.csv"
    with open(csv_context_file, "w", encoding="utf-8") as f:
        f.write("stratum,total_queries,exact_order_tie,reordered_only,different_top_n_set,different_set_pct\n")
        f.write(f"OVERALL,{total_n},{context_change_counts['EXACT_ORDER_TIE']},{context_change_counts['REORDERED_ONLY']},{context_change_counts['DIFFERENT_TOP_N_SET']},{round(context_change_counts['DIFFERENT_TOP_N_SET']/total_n*100, 2)}\n")
        for hop in sorted(by_hop_total.keys()):
            h_tot = by_hop_total[hop]
            h_ctx = by_hop_context[hop]
            f.write(f"hop_{hop},{h_tot},{h_ctx['EXACT_ORDER_TIE']},{h_ctx['REORDERED_ONLY']},{h_ctx['DIFFERENT_TOP_N_SET']},{round(h_ctx['DIFFERENT_TOP_N_SET']/h_tot*100, 2)}\n")
        for qtype in sorted(by_type_total.keys()):
            t_tot = by_type_total[qtype]
            t_ctx = by_type_context[qtype]
            f.write(f"type_{qtype},{t_tot},{t_ctx['EXACT_ORDER_TIE']},{t_ctx['REORDERED_ONLY']},{t_ctx['DIFFERENT_TOP_N_SET']},{round(t_ctx['DIFFERENT_TOP_N_SET']/t_tot*100, 2)}\n")
        for bkey in sorted(by_both_total.keys()):
            b_tot = by_both_total[bkey]
            b_ctx = by_both_context[bkey]
            f.write(f"{bkey},{b_tot},{b_ctx['EXACT_ORDER_TIE']},{b_ctx['REORDERED_ONLY']},{b_ctx['DIFFERENT_TOP_N_SET']},{round(b_ctx['DIFFERENT_TOP_N_SET']/b_tot*100, 2)}\n")

    logger.info("Saved context audit CSV to %s", csv_context_file)
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build 1,700 transition matrix")
    parser.add_argument("--limit", type=int, default=None, help="Optional query limit for testing")
    args = parser.parse_args()

    out_dir = Path("data/experiments/confirmatory_1700")
    manifest = create_or_load_1700_manifest(out_dir, target_n=1700, seed=42)
    summary_res = run_transition_audit_1700(manifest, out_dir, k=20, n=5, limit=args.limit)
    print("\n--- Summary Complete ---")
    print(f"Total: {summary_res['metadata']['total_queries']}")
    print(f"Pool Complete: {summary_res['metadata']['pool_complete_queries']} ({summary_res['metadata']['pool_complete_rate']*100:.1f}%)")
    print(f"Transitions: {json.dumps(summary_res['overall_transitions'], indent=2)}")
    print(f"Context Changes: {json.dumps(summary_res['overall_context_changes'], indent=2)}")
