"""Experimental framework package for Sprint 3.

Provides formal candidate pool schemas, deterministic randomness utilities,
evidence matching, distribution analysis, pool snapshot storage, context selection,
and the Experimental Controller core.
"""

from src.experiment.config import ControllerConfig
from src.experiment.controller import ExperimentalController, QueryResult
from src.experiment.distribution import DistributionResult, compute_distribution_metrics
from src.experiment.evidence_matcher import CoverageResult, EvidenceMatcher
from src.experiment.pool_store import PoolCorruptionError, PoolNotFoundError, PoolStore, RunManifest
from src.experiment.randomness import (
    generate_candidate_id,
    generate_pool_id,
    seed_everything,
    stable_content_hash,
)
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.experiment.selection import (
    BaseSelectionPolicy,
    CESelectionPolicy,
    ContextSelection,
    ModelFacingCandidate,
    NoCESelectionPolicy,
    PairedContextSelector,
    PairedSelectionResult,
    run_paired_selection,
    sanitize_candidate_for_model,
)

__all__ = [
    "Candidate",
    "CandidatePool",
    "PoolOrigin",
    "ControllerConfig",
    "EvidenceMatcher",
    "CoverageResult",
    "DistributionResult",
    "compute_distribution_metrics",
    "PoolStore",
    "RunManifest",
    "PoolCorruptionError",
    "PoolNotFoundError",
    "BaseSelectionPolicy",
    "NoCESelectionPolicy",
    "CESelectionPolicy",
    "ContextSelection",
    "ModelFacingCandidate",
    "PairedSelectionResult",
    "PairedContextSelector",
    "run_paired_selection",
    "sanitize_candidate_for_model",
    "ExperimentalController",
    "QueryResult",
    "seed_everything",
    "stable_content_hash",
    "generate_candidate_id",
    "generate_pool_id",
]
