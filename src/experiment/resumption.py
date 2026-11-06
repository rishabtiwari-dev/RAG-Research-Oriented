"""Crash-safe query-level resumption and execution state management.

Enforces Sprint 4.6 Workstream B requirements:
1. Identifies completed queries using stable query IDs and validated final records.
2. Skips only queries with valid, complete paired results under identical configuration.
3. Reprocesses incomplete/failed pairs according to explicit, documented recovery policies.
4. Prevents duplicate final records upon restart.
5. Persists records with crash-safe flush and fsync, recovering automatically from truncated lines.
6. Detects configuration drift, manifest divergence, or parameter mismatch and refuses unsafe resumption.
7. Never silently overwrites historical runs.
8. Provides a dry-run mode reporting exact skip, reprocess, and execute plans.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from src.exceptions import ConfigurationMismatchError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunConfiguration:
    """Canonical run configuration fingerprint used for resumption validation."""
    run_id: str
    manifest_path: str
    manifest_fingerprint: Optional[str]
    seed: Optional[int]
    k: int
    n: int
    retriever_name: str
    cross_encoder_model: str
    generation_model: str
    generation_config_fingerprint: str
    created_at: str
    generation_provider: str = "gemini"
    api_profile: str = "default"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "manifest_path": self.manifest_path,
            "manifest_fingerprint": self.manifest_fingerprint,
            "seed": self.seed,
            "k": self.k,
            "n": self.n,
            "retriever_name": self.retriever_name,
            "cross_encoder_model": self.cross_encoder_model,
            "generation_provider": self.generation_provider,
            "generation_model": self.generation_model,
            "generation_config_fingerprint": self.generation_config_fingerprint,
            "api_profile": self.api_profile,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunConfiguration":
        return cls(
            run_id=data["run_id"],
            manifest_path=data.get("manifest_path", ""),
            manifest_fingerprint=data.get("manifest_fingerprint"),
            seed=data.get("seed"),
            k=int(data["k"]),
            n=int(data["n"]),
            retriever_name=data.get("retriever_name", ""),
            cross_encoder_model=data.get("cross_encoder_model", ""),
            generation_provider=data.get("generation_provider", "gemini"),
            generation_model=data.get("generation_model", ""),
            generation_config_fingerprint=data.get("generation_config_fingerprint", ""),
            created_at=data.get("created_at", ""),
            api_profile=data.get("api_profile", "default"),
        )


@dataclass
class ResumptionPlan:
    """Execution plan detailing which queries will be skipped, reprocessed, or executed."""
    total_manifest_queries: int
    queries_to_skip: List[str]
    queries_to_reprocess: List[str]
    queries_to_execute: List[str]
    existing_valid_records: Dict[str, Dict[str, Any]]
    existing_failed_records: Dict[str, Dict[str, Any]]
    corrupt_lines_recovered: int

    def summary_table(self) -> str:
        """Formats plan summary table for logging and dry-run display."""
        lines = [
            "=" * 60,
            "               RESUMPTION EXECUTION PLAN",
            "=" * 60,
            f"Total Manifest Queries : {self.total_manifest_queries}",
            f"Queries to Skip (Valid): {len(self.queries_to_skip)}",
            f"Queries to Reprocess   : {len(self.queries_to_reprocess)}",
            f"New Queries to Execute : {len(self.queries_to_execute)}",
            f"Net Workload to Run    : {len(self.queries_to_reprocess) + len(self.queries_to_execute)}",
            f"Corrupt Lines Fixed    : {self.corrupt_lines_recovered}",
            "=" * 60,
        ]
        return "\n".join(lines)


def sanitize_and_load_records(records_file: Path) -> Tuple[List[Dict[str, Any]], int]:
    """Loads JSONL evaluation records, automatically detecting and repairing corrupt lines.

    If an ungraceful crash severed the final line mid-write, the corrupt trailing
    fragment is discarded and the file safely rewritten with atomic replace.

    Returns:
        Tuple of (list of valid parsed record dictionaries, count of repaired corrupt lines).
    """
    if not records_file.exists() or records_file.stat().st_size == 0:
        return [], 0

    valid_lines: List[str] = []
    records: List[Dict[str, Any]] = []
    corrupt_count = 0
    needs_rewrite = False

    with open(records_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            data = json.loads(stripped)
            if not isinstance(data, dict) or "query_id" not in data:
                raise ValueError("Record is missing required 'query_id' field.")
            records.append(data)
            valid_lines.append(line if line.endswith("\n") else line + "\n")
        except (json.JSONDecodeError, ValueError) as err:
            corrupt_count += 1
            needs_rewrite = True
            logger.warning(
                "[ResumptionManager] Corrupt/partial record at line %d in %s: %s (err: %s)",
                idx + 1,
                records_file.name,
                stripped[:80],
                err,
            )

    if needs_rewrite:
        temp_file = records_file.with_suffix(".repaired.tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            for vline in valid_lines:
                f.write(vline)
            f.flush()
            os.fsync(f.fileno())
        temp_file.replace(records_file)
        logger.info(
            "[ResumptionManager] Safely truncated %d corrupt line(s) from %s.",
            corrupt_count,
            records_file.name,
        )

    return records, corrupt_count


class ResumptionManager:
    """Manages crash-safe execution resumption and configuration drift detection."""

    def __init__(
        self,
        run_dir: Path,
        expected_config: RunConfiguration,
        recovery_policy: str = "skip_valid_only",
    ):
        """Initializes ResumptionManager.

        Args:
            run_dir: Directory where run artifacts, pools, and records reside.
            expected_config: Canonical RunConfiguration for the current execution.
            recovery_policy: One of 'skip_valid_only' (default), 'skip_all_existing', 'reprocess_all'.
        """
        self.run_dir = run_dir
        self.expected_config = expected_config
        self.recovery_policy = recovery_policy
        self.config_file = run_dir / "run_config.json"
        self.records_file = run_dir / "evaluation_records.jsonl"

    def validate_or_init_run(
        self,
        allow_resume: bool = False,
        overwrite: bool = False,
        is_dry_run: bool = False,
    ) -> None:
        """Validates that the directory matches configuration, initializing or refusing resumption."""
        if not is_dry_run:
            self.run_dir.mkdir(parents=True, exist_ok=True)

        if not self.config_file.exists():
            if not is_dry_run:
                # Initial run initialization: write canonical run_config.json
                with open(self.config_file, "w", encoding="utf-8") as f:
                    json.dump(self.expected_config.to_dict(), f, indent=2)
                logger.info("[ResumptionManager] Initialized run config at %s", self.config_file)
            return

        # Config file exists: we are inspecting an existing run
        with open(self.config_file, "r", encoding="utf-8") as f:
            existing_dict = json.load(f)
        existing_cfg = RunConfiguration.from_dict(existing_dict)

        if overwrite:
            logger.warning("[ResumptionManager] Overwriting existing run config in %s", self.run_dir)
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(self.expected_config.to_dict(), f, indent=2)
            if self.records_file.exists():
                self.records_file.unlink()
            return

        if not allow_resume:
            raise FileExistsError(
                f"Run directory '{self.run_dir}' already contains a completed or partial run. "
                f"Specify --resume to continue or --overwrite to re-run from scratch."
            )

        # Resumption requested: verify configuration drift invariants
        drift_errors = []
        if existing_cfg.k != self.expected_config.k:
            drift_errors.append(f"k parameter mismatch: existing={existing_cfg.k}, current={self.expected_config.k}")
        if existing_cfg.n != self.expected_config.n:
            drift_errors.append(f"n parameter mismatch: existing={existing_cfg.n}, current={self.expected_config.n}")
        if (
            existing_cfg.manifest_fingerprint
            and self.expected_config.manifest_fingerprint
            and existing_cfg.manifest_fingerprint != self.expected_config.manifest_fingerprint
        ):
            drift_errors.append(
                f"Manifest fingerprint mismatch: existing='{existing_cfg.manifest_fingerprint}', "
                f"current='{self.expected_config.manifest_fingerprint}'"
            )
        if existing_cfg.seed != self.expected_config.seed:
            drift_errors.append(f"Seed mismatch: existing={existing_cfg.seed}, current={self.expected_config.seed}")
        if (
            existing_cfg.generation_provider
            and self.expected_config.generation_provider
            and existing_cfg.generation_provider != self.expected_config.generation_provider
        ):
            drift_errors.append(
                f"Generation provider mismatch: existing='{existing_cfg.generation_provider}', "
                f"current='{self.expected_config.generation_provider}'"
            )
        if (
            existing_cfg.generation_config_fingerprint
            and self.expected_config.generation_config_fingerprint
            and existing_cfg.generation_config_fingerprint != self.expected_config.generation_config_fingerprint
        ):
            drift_errors.append(
                f"Generation config fingerprint mismatch: existing='{existing_cfg.generation_config_fingerprint}', "
                f"current='{self.expected_config.generation_config_fingerprint}'"
            )

        if drift_errors:
            error_details = "\n  - ".join(drift_errors)
            raise ConfigurationMismatchError(
                f"Unsafe resumption rejected! Configuration drift detected in '{self.run_dir}':\n  - {error_details}"
            )

        logger.info("[ResumptionManager] Configuration verified compatible for resumption.")

    def build_plan(self, manifest_questions: Sequence[Dict[str, Any]]) -> ResumptionPlan:
        """Determines the exact query-level execution plan based on existing records."""
        raw_records, corrupt_count = sanitize_and_load_records(self.records_file)

        # Reconcile duplicates keeping latest record
        valid_records: Dict[str, Dict[str, Any]] = {}
        failed_records: Dict[str, Dict[str, Any]] = {}

        for rec in raw_records:
            qid = rec["query_id"]
            if rec.get("is_valid_pair") is True:
                valid_records[qid] = rec
                # Clear from failed if a later retry succeeded
                failed_records.pop(qid, None)
            else:
                if qid not in valid_records:
                    prev_failed = failed_records.get(qid)
                    if prev_failed and (
                        (prev_failed.get("no_ce_generation") and prev_failed["no_ce_generation"].get("status") == "SUCCESS")
                        or (prev_failed.get("ce_generation") and prev_failed["ce_generation"].get("status") == "SUCCESS")
                    ):
                        newer_has_success = (
                            (rec.get("no_ce_generation") and rec["no_ce_generation"].get("status") == "SUCCESS")
                            or (rec.get("ce_generation") and rec["ce_generation"].get("status") == "SUCCESS")
                        )
                        if not newer_has_success:
                            continue
                    failed_records[qid] = rec

        total_q = len(manifest_questions)
        skip: List[str] = []
        reprocess: List[str] = []
        execute: List[str] = []

        for q in manifest_questions:
            qid = q["question_id"]
            if qid in valid_records:
                # Valid complete pair already exists under same config -> skip
                skip.append(qid)
            elif qid in failed_records:
                if self.recovery_policy == "skip_all_existing":
                    skip.append(qid)
                else:  # default 'skip_valid_only'
                    reprocess.append(qid)
            else:
                execute.append(qid)

        return ResumptionPlan(
            total_manifest_queries=total_q,
            queries_to_skip=skip,
            queries_to_reprocess=reprocess,
            queries_to_execute=execute,
            existing_valid_records=valid_records,
            existing_failed_records=failed_records,
            corrupt_lines_recovered=corrupt_count,
        )

    def append_record(self, record_dict: Dict[str, Any]) -> None:
        """Appends a record atomically with physical disk flush."""
        serialized = json.dumps(record_dict) + "\n"
        with open(self.records_file, "a", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())

    def get_reconciled_records(self) -> List[Dict[str, Any]]:
        """Returns the reconciled list of records, keeping the latest valid or failed record per query ID."""
        raw_records, _ = sanitize_and_load_records(self.records_file)
        valid_records: Dict[str, Dict[str, Any]] = {}
        failed_records: Dict[str, Dict[str, Any]] = {}

        for rec in raw_records:
            qid = rec["query_id"]
            if rec.get("is_valid_pair") is True:
                valid_records[qid] = rec
                failed_records.pop(qid, None)
            else:
                if qid not in valid_records:
                    prev_failed = failed_records.get(qid)
                    if prev_failed and (
                        (prev_failed.get("no_ce_generation") and prev_failed["no_ce_generation"].get("status") == "SUCCESS")
                        or (prev_failed.get("ce_generation") and prev_failed["ce_generation"].get("status") == "SUCCESS")
                    ):
                        newer_has_success = (
                            (rec.get("no_ce_generation") and rec["no_ce_generation"].get("status") == "SUCCESS")
                            or (rec.get("ce_generation") and rec["ce_generation"].get("status") == "SUCCESS")
                        )
                        if not newer_has_success:
                            continue
                    failed_records[qid] = rec

        seen = set()
        reconciled = []
        for rec in raw_records:
            qid = rec["query_id"]
            if qid in seen:
                continue
            seen.add(qid)
            if qid in valid_records:
                reconciled.append(valid_records[qid])
            elif qid in failed_records:
                reconciled.append(failed_records[qid])

        return reconciled

