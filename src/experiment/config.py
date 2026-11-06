"""Validated configuration models for the Sprint 3 Experimental Controller.

Separates research/experiment configuration from baseline application configuration.
Validates K and N constraints, target coverage boundaries, and sampling universes.
"""

from typing import Optional
from pydantic import BaseModel, Field, model_validator

from src.experiment.schema import PoolOrigin


class ControllerConfig(BaseModel):
    """Pydantic configuration for the Experimental Controller."""
    dataset_version: str = Field(
        default="HotpotQA_dev_distractor_s2.12",
        description="Frozen dataset substrate version."
    )
    retriever_type: str = Field(
        default="dense",
        description="First-stage retrieval strategy: 'dense', 'bm25', or 'hybrid'."
    )
    k: int = Field(
        default=20,
        description="Pre-reranking candidate pool depth K (K >= 1)."
    )
    n: int = Field(
        default=5,
        description="Final selected context budget N (1 <= N <= K)."
    )
    seed: int = Field(
        default=42,
        description="Centralized random seed for reproducible sampling."
    )
    pool_origin: PoolOrigin = Field(
        default=PoolOrigin.OBSERVATIONAL,
        description="Pool mode: 'observational' or 'interventional'."
    )
    target_coverage: Optional[float] = Field(
        default=None,
        description="Target coverage ratio in [0.0, 1.0] for interventional pools."
    )
    distribution_strategy: Optional[str] = Field(
        default=None,
        description="Target distribution strategy ('HEAD', 'MID', 'TAIL') for interventions."
    )
    distractor_universe: str = Field(
        default="intra_example",
        description="Distractor sampling source: 'intra_example' or 'global_corpus'."
    )
    output_dir: str = Field(
        default="data/pools",
        description="Filesystem root directory for candidate pool snapshots."
    )
    allow_starvation: bool = Field(
        default=True,
        description="If True, permits pools with achieved_k < k while logging starvation warnings."
    )
    overwrite: bool = Field(
        default=False,
        description="Whether to overwrite existing candidate pool snapshots on disk."
    )

    @model_validator(mode="after")
    def validate_budget_constraints(self) -> "ControllerConfig":
        if self.k < 1:
            raise ValueError(f"Candidate pool depth k must be >= 1, got {self.k}.")
        if self.n < 1:
            raise ValueError(f"Context budget n must be >= 1, got {self.n}.")
        if self.n > self.k:
            raise ValueError(
                f"Context budget n ({self.n}) cannot exceed candidate pool depth k ({self.k}). "
                "Enforces the research invariant: 1 <= N <= K."
            )
        if self.retriever_type.lower() not in ("dense", "bm25", "hybrid"):
            raise ValueError(
                f"Invalid retriever_type '{self.retriever_type}'. Must be 'dense', 'bm25', or 'hybrid'."
            )
        if self.target_coverage is not None:
            if not (0.0 <= self.target_coverage <= 1.0):
                raise ValueError(
                    f"target_coverage must be in [0.0, 1.0], got {self.target_coverage}."
                )
        if self.distractor_universe not in ("intra_example", "global_corpus"):
            raise ValueError(
                f"Invalid distractor_universe '{self.distractor_universe}'. "
                "Must be 'intra_example' or 'global_corpus'."
            )
        return self
