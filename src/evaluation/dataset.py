"""Benchmark dataset loader for the evaluation framework.

Supports three file formats:
- CSV  — columns: question, ground_truth, [reference_context]
- JSON — list of dicts with the same keys
- JSONL — one JSON object per line

Every row is normalised into a ``BenchmarkRow`` TypedDict so the rest of the
evaluation layer never needs to deal with format specifics.

Design note: storing reference_context as an optional field allows both
retrieval-only benchmarks (where you only check if the right chunks were found)
and end-to-end benchmarks (where you also score the generated answer).
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.exceptions import DocumentLoadError
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BenchmarkRow:
    """Single benchmark example.

    Attributes:
        question:           The user question to pose to the pipeline.
        ground_truth:       The ideal answer for faithfulness / relevancy scoring.
        reference_context:  Optional list of text passages that should be retrieved.
        metadata:           Arbitrary extra fields from the source file.
    """
    question: str
    ground_truth: str
    reference_context: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BenchmarkDataset:
    """Loads and validates benchmark data from CSV, JSON, or JSONL files.

    Usage::

        ds = BenchmarkDataset.load("data/benchmarks/qa_pairs.csv")
        for row in ds:
            print(row.question, row.ground_truth)
    """

    def __init__(self, rows: List[BenchmarkRow]) -> None:
        self._rows = rows

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkDataset":
        """Auto-detects format from file extension and loads the dataset.

        Args:
            path: Path to a .csv, .json, or .jsonl file.

        Returns:
            BenchmarkDataset: Loaded and validated dataset.

        Raises:
            DocumentLoadError: If the file is missing or has an unsupported format.
        """
        p = Path(path)
        if not p.exists():
            raise DocumentLoadError(f"Benchmark file not found: {p}")

        suffix = p.suffix.lower()
        if suffix == ".csv":
            rows = cls._load_csv(p)
        elif suffix == ".json":
            rows = cls._load_json(p)
        elif suffix == ".jsonl":
            rows = cls._load_jsonl(p)
        else:
            raise DocumentLoadError(
                f"Unsupported benchmark format '{suffix}'. Supported: .csv, .json, .jsonl"
            )

        logger.info("[BenchmarkDataset] Loaded %d row(s) from %s.", len(rows), p.name)
        return cls(rows)

    @classmethod
    def from_dicts(cls, records: List[Dict[str, Any]]) -> "BenchmarkDataset":
        """Creates a dataset directly from a list of dicts (for testing)."""
        return cls([cls._row_from_dict(r) for r in records])

    @staticmethod
    def _row_from_dict(d: Dict[str, Any]) -> BenchmarkRow:
        question = d.get("question", "").strip()
        ground_truth = d.get("ground_truth", d.get("expected_answer", "")).strip()
        ref_ctx = d.get("reference_context", [])
        if isinstance(ref_ctx, str):
            ref_ctx = [ref_ctx]
        extra = {k: v for k, v in d.items()
                 if k not in {"question", "ground_truth", "expected_answer", "reference_context"}}
        return BenchmarkRow(
            question=question,
            ground_truth=ground_truth,
            reference_context=ref_ctx,
            metadata=extra,
        )

    @classmethod
    def _load_csv(cls, path: Path) -> List[BenchmarkRow]:
        rows: List[BenchmarkRow] = []
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                rows.append(cls._row_from_dict(dict(r)))
        return rows

    @classmethod
    def _load_json(cls, path: Path) -> List[BenchmarkRow]:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise DocumentLoadError(f"JSON benchmark must be a list of objects, got {type(data)}")
        return [cls._row_from_dict(r) for r in data]

    @classmethod
    def _load_jsonl(cls, path: Path) -> List[BenchmarkRow]:
        rows: List[BenchmarkRow] = []
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(cls._row_from_dict(json.loads(line)))
                except json.JSONDecodeError as exc:
                    raise DocumentLoadError(f"Invalid JSON on line {i} of {path}: {exc}") from exc
        return rows

    # ------------------------------------------------------------------
    # Iteration / access
    # ------------------------------------------------------------------

    def __iter__(self):
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx):
        return self._rows[idx]

    def to_dicts(self) -> List[Dict[str, Any]]:
        """Returns all rows as plain dicts for JSON serialisation."""
        return [
            {
                "question": r.question,
                "ground_truth": r.ground_truth,
                "reference_context": r.reference_context,
                **r.metadata,
            }
            for r in self._rows
        ]
