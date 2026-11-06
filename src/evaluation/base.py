"""Abstract base class for RAG pipeline evaluators.

All concrete evaluators (RAGAS-backed, custom metrics, human-eval) inherit
from this class, ensuring the benchmark runner can swap evaluation strategies
without changes to orchestration code.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from src.generation.base import RAGResponse


class BaseEvaluator(ABC):
    """Contract for evaluation backends.

    Implementations receive a list of ``RAGResponse`` objects (one per
    benchmark question) and return a flat metric dictionary.
    """

    @abstractmethod
    def evaluate(self, responses: List[RAGResponse], dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Runs evaluation and returns a metrics dictionary.

        Args:
            responses:  One RAGResponse per question in the dataset.
            dataset:    The original benchmark rows (each has ``question``,
                        ``ground_truth``, and optionally ``reference_context``).

        Returns:
            Dict mapping metric name → value.
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable evaluator identifier used in reports."""
        ...
