"""Experimental Controller core for Sprint 3.

Orchestrates pre-reranking candidate pool construction, snapshotting, and evaluation:
- Queries first-stage retrievers (Dense, BM25, Hybrid) to construct observational pools.
- Enforces independent candidate depth K and context budget N.
- Evaluates exact evidence coverage (k / m) via EvidenceMatcher.
- Computes Track A (Rank-Region) and Track B (Spacing/Span) distribution metrics.
- Detects and logs candidate starvation (|C_q| < K).
- Enforces the Class A allowlist firewall before presenting candidates to downstream models.
- Serializes immutable candidate pools and creates experimental run manifests.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.experiment.config import ControllerConfig
from src.experiment.distribution import DistributionResult, compute_distribution_metrics
from src.experiment.evidence_matcher import CoverageResult, EvidenceMatcher
from src.experiment.pool_store import PoolStore, RunManifest
from src.experiment.randomness import (
    generate_candidate_id,
    generate_pool_id,
    seed_everything,
    stable_content_hash,
)
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.experiment.selection import (
    ContextSelection,
    ModelFacingCandidate,
    NoCESelectionPolicy,
    sanitize_candidate_for_model,
)
from src.ingestion.loader import Document
from src.retrieval.base import BaseRetriever

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryResult:
    """Complete experimental evaluation result for a single query."""
    query_id: str
    pool_id: str
    pool_origin: str
    retriever_name: str
    requested_k: int
    achieved_k: int
    is_starved: bool
    coverage: CoverageResult
    distribution: DistributionResult
    context_selection: ContextSelection
    safe_model_inputs: Tuple[ModelFacingCandidate, ...]
    pool_fingerprint: str
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Serializes query result for experiment reporting."""
        return {
            "query_id": self.query_id,
            "pool_id": self.pool_id,
            "pool_origin": self.pool_origin,
            "retriever_name": self.retriever_name,
            "requested_k": self.requested_k,
            "achieved_k": self.achieved_k,
            "is_starved": self.is_starved,
            "pool_fingerprint": self.pool_fingerprint,
            "coverage": self.coverage.to_dict(),
            "distribution": self.distribution.to_dict(),
            "safe_model_inputs": [c.to_dict() for c in self.safe_model_inputs],
            "warnings": list(self.warnings),
        }


class ExperimentalController:
    """Experimental Controller orchestrating candidate pools, coverage, and context selection."""

    def __init__(
        self,
        config: ControllerConfig,
        retriever: Optional[BaseRetriever] = None,
        evidence_matcher: Optional[EvidenceMatcher] = None,
        pool_store: Optional[PoolStore] = None,
        run_id: Optional[str] = None,
    ):
        """Initializes ExperimentalController.

        Args:
            config: Validated ControllerConfig.
            retriever: Concrete BaseRetriever instance.
            evidence_matcher: EvidenceMatcher instance loaded with gold evidence.
            pool_store: PoolStore instance for persisting pools and manifests.
            run_id: Optional custom run identifier.
        """
        self.config = config
        self.retriever = retriever
        self.evidence_matcher = evidence_matcher or EvidenceMatcher()
        self.pool_store = pool_store or PoolStore(base_dir=config.output_dir)
        
        # Centralized seeding
        seed_everything(self.config.seed)
        
        # Selection policy (No-CE baseline)
        self.selection_policy = NoCESelectionPolicy(n_budget=self.config.n)

        # Generate run identifier
        now_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id or f"run_{self.config.retriever_type}_k{self.config.k}_n{self.config.n}_{now_ts}"

    def normalize_documents_to_candidates(
        self,
        documents: Sequence[Document],
        retriever_name: str
    ) -> List[Candidate]:
        """Converts raw retriever Document outputs into normalized, immutable Candidates."""
        candidates: List[Candidate] = []
        for idx, doc in enumerate(documents):
            meta = doc.metadata or {}
            doc_id = (
                meta.get("document_id")
                or meta.get("filename")
                or meta.get("source")
                or f"doc_idx_{idx}"
            )
            chunk_idx = meta.get("chunk_index", idx)
            cand_id = meta.get("chunk_id") or generate_candidate_id(doc_id, chunk_idx)
            rank = meta.get("retrieval_rank", idx + 1)
            score = meta.get("retrieval_score", meta.get("similarity_score"))

            # Filter metadata to permitted public items
            clean_meta = {
                k: v for k, v in meta.items()
                if not any(f in k.lower() for f in [
                    "gold", "answer", "supporting", "target", "intervention", "condition"
                ])
            }

            cand = Candidate(
                candidate_id=cand_id,
                document_id=doc_id,
                chunk_id=cand_id,
                chunk_index=chunk_idx,
                text=doc.page_content,
                retrieval_rank=rank,
                retrieval_score=score,
                retriever_name=retriever_name,
                metadata=clean_meta,
            )
            candidates.append(cand)

        return candidates

    def process_query(
        self,
        query_id: str,
        query_text: str,
        gold_evidence: Optional[List[Dict[str, Any]]] = None,
        retrieved_documents: Optional[Sequence[Document]] = None,
        save_pool: bool = True,
    ) -> QueryResult:
        """Processes a single query through retrieval, candidate pooling, coverage, and selection.

        Args:
            query_id: Unique question identifier.
            query_text: User question string.
            gold_evidence: Optional explicit gold evidence units for this query.
            retrieved_documents: Optional pre-retrieved Document objects (for testing or mocks).
            save_pool: Whether to serialize the CandidatePool to the PoolStore.

        Returns:
            QueryResult containing coverage, distribution, selection, and safe model inputs.
        """
        retriever_name = type(self.retriever).__name__ if self.retriever else self.config.retriever_type.capitalize()
        warnings: List[str] = []

        # 1. First-Stage Retrieval (or accept pre-retrieved docs)
        if retrieved_documents is not None:
            raw_docs = list(retrieved_documents)
        elif self.retriever is not None:
            raw_docs = self.retriever.retrieve(query_text, k=self.config.k)
        else:
            raise ValueError(
                "No retriever configured and no retrieved_documents provided to process_query."
            )

        # 2. Normalize to Candidate sequence
        candidates = self.normalize_documents_to_candidates(raw_docs, retriever_name)

        # Check for starvation
        achieved_k = len(candidates)
        is_starved = achieved_k < self.config.k
        if is_starved:
            msg = (
                f"Candidate starvation detected for query '{query_id}': "
                f"achieved {achieved_k} < requested {self.config.k}."
            )
            warnings.append(msg)
            logger.warning(f"[{self.__class__.__name__}] {msg}")
            if not self.config.allow_starvation:
                raise ValueError(msg)

        # 3. Create CandidatePool snapshot
        pool_id = generate_pool_id(
            query_id=query_id,
            retriever_name=retriever_name,
            k=self.config.k,
            origin=self.config.pool_origin.value,
            seed=self.config.seed
        )

        pool = CandidatePool(
            pool_id=pool_id,
            query_id=query_id,
            query_text=query_text,
            retriever_name=retriever_name,
            candidates=tuple(candidates),
            requested_k=self.config.k,
            achieved_k=achieved_k,
            pool_origin=self.config.pool_origin,
            dataset_version=self.config.dataset_version,
            seed=self.config.seed,
            metadata={"created_at": datetime.now(timezone.utc).isoformat()},
        )

        # 4. Save CandidatePool to disk
        if save_pool:
            self.pool_store.save_pool(pool, run_id=self.run_id, overwrite=self.config.overwrite)

        # 5. Operational Evidence Coverage Evaluation
        coverage = self.evidence_matcher.evaluate_pool(pool, gold_evidence)

        # 6. Distribution Analysis
        matched_ranks = []
        for rank_list in coverage.evidence_to_ranks.values():
            matched_ranks.extend(rank_list)

        pool_depth = max(1, achieved_k)
        distribution = compute_distribution_metrics(
            query_id=query_id,
            evidence_ranks=matched_ranks,
            pool_k=pool_depth
        )

        # 7. Context Selection (No-CE Baseline: top-N in retrieval order)
        selection = self.selection_policy.select(pool)

        # 8. Firewall Sanitization (Class A allowlist)
        safe_model_inputs = selection.to_safe_model_inputs()

        return QueryResult(
            query_id=query_id,
            pool_id=pool.pool_id,
            pool_origin=pool.pool_origin.value,
            retriever_name=retriever_name,
            requested_k=self.config.k,
            achieved_k=achieved_k,
            is_starved=is_starved,
            coverage=coverage,
            distribution=distribution,
            context_selection=selection,
            safe_model_inputs=safe_model_inputs,
            pool_fingerprint=pool.content_hash,
            warnings=tuple(warnings),
        )

    def create_interventional_pool(
        self,
        query_id: str,
        query_text: str,
        gold_candidates: Sequence[Candidate],
        distractor_candidates: Sequence[Candidate],
        target_evidence_count: int,
        target_distribution: Optional[str] = None,
        save_pool: bool = True,
    ) -> CandidatePool:
        """Constructs a controlled interventional candidate pool with exact coverage.

        Maintains constant depth K by combining exact target gold candidates with distractors.

        Args:
            query_id: Query identifier.
            query_text: Query text.
            gold_candidates: Pool of candidate chunks containing gold evidence.
            distractor_candidates: Pool of confirmed distractor chunks.
            target_evidence_count: Desired number of gold evidence chunks to include.
            target_distribution: Optional placement target ('HEAD', 'MID', 'TAIL').
            save_pool: Whether to save pool snapshot to disk.

        Returns:
            Constructed interventional CandidatePool.

        Raises:
            ValueError: If target conditions cannot be feasibly constructed.
        """
        k = self.config.k
        if target_evidence_count > len(gold_candidates):
            raise ValueError(
                f"Infeasible intervention: requested {target_evidence_count} gold chunks, "
                f"but only {len(gold_candidates)} available."
            )
        
        needed_distractors = k - target_evidence_count
        if needed_distractors > len(distractor_candidates):
            raise ValueError(
                f"Infeasible intervention: need {needed_distractors} distractors to fill K={k}, "
                f"but only {len(distractor_candidates)} available."
            )

        selected_gold = list(gold_candidates[:target_evidence_count])
        selected_distractors = list(distractor_candidates[:needed_distractors])

        # Arrange by target distribution if specified
        if target_distribution == "HEAD":
            combined = selected_gold + selected_distractors
        elif target_distribution == "TAIL":
            combined = selected_distractors + selected_gold
        elif target_distribution == "MID":
            half_dist = len(selected_distractors) // 2
            combined = selected_distractors[:half_dist] + selected_gold + selected_distractors[half_dist:]
        else:
            combined = selected_gold + selected_distractors

        # Re-assign 1-based ranks
        reordered_cands: List[Candidate] = []
        for rank, cand in enumerate(combined, start=1):
            reordered = Candidate(
                candidate_id=cand.candidate_id,
                document_id=cand.document_id,
                chunk_id=cand.chunk_id,
                chunk_index=cand.chunk_index,
                text=cand.text,
                retrieval_rank=rank,
                retrieval_score=cand.retrieval_score,
                retriever_name=cand.retriever_name,
                metadata=cand.metadata,
            )
            reordered_cands.append(reordered)

        pool_id = generate_pool_id(
            query_id=query_id,
            retriever_name="Interventional",
            k=k,
            origin="interventional",
            seed=self.config.seed
        )

        pool = CandidatePool(
            pool_id=pool_id,
            query_id=query_id,
            query_text=query_text,
            retriever_name="InterventionalController",
            candidates=tuple(reordered_cands),
            requested_k=k,
            achieved_k=len(reordered_cands),
            pool_origin=PoolOrigin.INTERVENTIONAL,
            dataset_version=self.config.dataset_version,
            seed=self.config.seed,
            metadata={
                "target_evidence_count": target_evidence_count,
                "target_distribution": target_distribution,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        if save_pool:
            self.pool_store.save_pool(pool, run_id=self.run_id, overwrite=self.config.overwrite)

        return pool

    def run_batch(
        self,
        questions: Sequence[Dict[str, Any]],
        gold_evidence_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        retrieved_docs_map: Optional[Dict[str, Sequence[Document]]] = None,
        save_pools: bool = True,
    ) -> Tuple[List[QueryResult], RunManifest]:
        """Runs the controller across a batch of questions, saving pools and a run manifest.

        Args:
            questions: List of question dicts with 'question_id' and 'question'.
            gold_evidence_map: Optional mapping of question_id -> gold evidence records.
            retrieved_docs_map: Optional mapping of question_id -> pre-retrieved Document objects.
            save_pools: Whether to write pools and manifest to disk.

        Returns:
            Tuple of (List[QueryResult], RunManifest).
        """
        results: List[QueryResult] = []
        starved_count = 0
        pool_fingerprints: Dict[str, str] = {}
        all_warnings: List[str] = []

        for q in questions:
            q_id = q["question_id"]
            q_text = q["question"]
            ev_units = gold_evidence_map.get(q_id) if gold_evidence_map else None
            retrieved_docs = retrieved_docs_map.get(q_id) if retrieved_docs_map else None

            res = self.process_query(
                query_id=q_id,
                query_text=q_text,
                gold_evidence=ev_units,
                retrieved_documents=retrieved_docs,
                save_pool=save_pools
            )
            results.append(res)
            pool_fingerprints[q_id] = res.pool_fingerprint
            if res.is_starved:
                starved_count += 1
            all_warnings.extend(res.warnings)

        manifest = RunManifest(
            run_id=self.run_id,
            retriever_name=self.config.retriever_type,
            requested_k=self.config.k,
            n_context=self.config.n,
            pool_origin=self.config.pool_origin.value,
            dataset_version=self.config.dataset_version,
            seed=self.config.seed,
            total_queries=len(questions),
            successful_pools=len(results),
            starved_pools=starved_count,
            pool_fingerprints=pool_fingerprints,
            created_at=datetime.now(timezone.utc).isoformat(),
            warnings=all_warnings,
        )

        if save_pools:
            self.pool_store.save_manifest(manifest, overwrite=self.config.overwrite)

        return results, manifest
