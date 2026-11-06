"""Candidate pool snapshot and persistence engine for Sprint 3.

Adheres strictly to the frozen research contract:
- Serializes and deserializes immutable CandidatePool objects to canonical JSONL.
- Verifies SHA-256 content fingerprints upon loading to guarantee pool integrity.
- Manages run manifests for experimental provenance.
- Refuses to overwrite historical pools unless explicitly commanded.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from src.exceptions import RAGBaseException
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin


class PoolCorruptionError(RAGBaseException):
    """Raised when a stored candidate pool fails fingerprint verification or integrity checks."""
    pass


class PoolNotFoundError(RAGBaseException):
    """Raised when a requested candidate pool snapshot cannot be located."""
    pass


@dataclass
class RunManifest:
    """Provenance manifest for an experimental run containing multiple candidate pools."""
    run_id: str
    retriever_name: str
    requested_k: int
    n_context: int
    pool_origin: str
    dataset_version: str
    seed: Optional[int]
    total_queries: int
    successful_pools: int
    starved_pools: int
    pool_fingerprints: Dict[str, str]   # Maps query_id -> SHA-256 fingerprint
    created_at: str
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PoolStore:
    """Filesystem-based persistence store for pre-reranking candidate pools."""

    def __init__(self, base_dir: Union[str, Path] = "data/pools"):
        """Initializes PoolStore with target base directory.

        Args:
            base_dir: Directory path under which runs are saved.
        """
        self.base_dir = Path(base_dir)

    def _get_run_dir(self, run_id: str) -> Path:
        return self.base_dir / run_id

    def save_pool(
        self,
        pool: CandidatePool,
        run_id: str,
        overwrite: bool = False
    ) -> Path:
        """Saves a candidate pool to disk as a self-contained canonical JSONL file.

        File layout:
            Line 1: Pool header metadata (pool_id, query_id, content_hash, etc.)
            Lines 2..K+1: One candidate JSON object per line.

        Args:
            pool: The CandidatePool instance to serialize.
            run_id: Identifier of the experimental run.
            overwrite: If False, raises FileExistsError if the pool file exists.

        Returns:
            Path to the written candidate pool file.
        """
        run_dir = self._get_run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        pool_file = run_dir / f"{pool.query_id}.jsonl"
        if pool_file.exists() and not overwrite:
            raise FileExistsError(
                f"Candidate pool snapshot already exists at '{pool_file}'. "
                "Set overwrite=True to replace existing snapshots."
            )

        header = {
            "type": "HEADER",
            "pool_id": pool.pool_id,
            "query_id": pool.query_id,
            "query_text": pool.query_text,
            "retriever_name": pool.retriever_name,
            "requested_k": pool.requested_k,
            "achieved_k": pool.achieved_k,
            "pool_origin": pool.pool_origin.value if isinstance(pool.pool_origin, PoolOrigin) else str(pool.pool_origin),
            "dataset_version": pool.dataset_version,
            "seed": pool.seed,
            "content_hash": pool.content_hash,
            "metadata": dict(pool.metadata),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }

        with open(pool_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(header, sort_keys=True) + "\n")
            for cand in pool.candidates:
                f.write(json.dumps(cand.to_dict(), sort_keys=True) + "\n")

        return pool_file

    def has_pool(self, run_id: str, query_id: str) -> bool:
        """Returns True if a pool snapshot exists on disk for the given run and query."""
        pool_file = self._get_run_dir(run_id) / f"{query_id}.jsonl"
        return pool_file.exists() and pool_file.stat().st_size > 0

    def load_pool(self, run_id: str, query_id: str) -> CandidatePool:
        """Loads and verifies a candidate pool from disk.

        Args:
            run_id: Identifier of the experimental run.
            query_id: Unique query identifier.

        Returns:
            Reconstructed immutable CandidatePool.

        Raises:
            PoolNotFoundError: If snapshot does not exist.
            PoolCorruptionError: If file is malformed or SHA-256 fingerprint mismatches.
        """
        pool_file = self._get_run_dir(run_id) / f"{query_id}.jsonl"
        if not pool_file.exists():
            raise PoolNotFoundError(f"Candidate pool not found at: {pool_file}")

        lines: List[str] = []
        with open(pool_file, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)

        if not lines:
            raise PoolCorruptionError(f"Candidate pool file is empty: {pool_file}")

        try:
            header = json.loads(lines[0])
            if header.get("type") != "HEADER":
                raise PoolCorruptionError(f"Malformed pool header in {pool_file}")
        except Exception as e:
            raise PoolCorruptionError(f"Failed to parse pool header: {e}") from e

        candidates: List[Candidate] = []
        for line_idx, line_str in enumerate(lines[1:], start=2):
            try:
                cand_data = json.loads(line_str)
                candidates.append(Candidate.from_dict(cand_data))
            except Exception as e:
                raise PoolCorruptionError(
                    f"Corrupted candidate record at line {line_idx} in {pool_file}: {e}"
                ) from e

        # Reconstruct pool
        expected_hash = header.get("content_hash", "")
        actual_hash = CandidatePool.compute_content_hash(candidates)

        if expected_hash and expected_hash != actual_hash:
            raise PoolCorruptionError(
                f"Cryptographic fingerprint verification failed for pool '{header.get('pool_id')}'. "
                f"Expected SHA-256: '{expected_hash}', Computed: '{actual_hash}'."
            )

        origin_val = header.get("pool_origin", PoolOrigin.OBSERVATIONAL.value)
        pool_origin = PoolOrigin(origin_val) if origin_val in (p.value for p in PoolOrigin) else PoolOrigin.OBSERVATIONAL

        return CandidatePool(
            pool_id=header["pool_id"],
            query_id=header["query_id"],
            query_text=header.get("query_text", ""),
            retriever_name=header.get("retriever_name", "Unknown"),
            candidates=tuple(candidates),
            requested_k=header.get("requested_k", len(candidates)),
            achieved_k=len(candidates),
            pool_origin=pool_origin,
            dataset_version=header.get("dataset_version", ""),
            seed=header.get("seed"),
            metadata=header.get("metadata", {}),
            content_hash=actual_hash,
        )

    def save_manifest(self, manifest: RunManifest, overwrite: bool = False) -> Path:
        """Saves a run manifest to disk."""
        run_dir = self._get_run_dir(manifest.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        manifest_file = run_dir / "manifest.json"
        if manifest_file.exists() and not overwrite:
            raise FileExistsError(f"Run manifest already exists at: {manifest_file}")

        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest.to_dict(), f, indent=2, sort_keys=True)

        return manifest_file

    def load_manifest(self, run_id: str) -> RunManifest:
        """Loads a run manifest from disk."""
        manifest_file = self._get_run_dir(run_id) / "manifest.json"
        if not manifest_file.exists():
            raise FileNotFoundError(f"Manifest not found at: {manifest_file}")

        with open(manifest_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        return RunManifest(**data)
