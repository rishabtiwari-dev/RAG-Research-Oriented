"""Optional RAGAS integration for the evaluation framework.

RAGAS (Retrieval Augmented Generation Assessment) is a third-party library
that provides LLM-judge–based metrics such as ``faithfulness``,
``answer_relevancy``, and ``context_recall``.

This module wraps RAGAS behind a try/except import so the rest of the
framework degrades gracefully when RAGAS is not installed.  All public
functions check ``RAGAS_AVAILABLE`` before attempting any RAGAS call and
raise a clear ``ImportError`` if the dependency is missing.

Usage
-----
    from src.evaluation.ragas import RAGASEvaluator, RAGAS_AVAILABLE
    if RAGAS_AVAILABLE:
        evaluator = RAGASEvaluator()
        metrics = evaluator.evaluate(responses, dataset)
"""

from typing import Any, Dict, List

from src.evaluation.base import BaseEvaluator
from src.evaluation.dataset import BenchmarkRow
from src.generation.base import RAGResponse
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Soft dependency check
# ---------------------------------------------------------------------------
try:
    from ragas import evaluate as _ragas_evaluate  # type: ignore
    from ragas.metrics import (  # type: ignore
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    )
    from datasets import Dataset as HFDataset  # type: ignore
    RAGAS_AVAILABLE = True
    logger.info("[RAGASEvaluator] RAGAS library detected — LLM-judge metrics enabled.")
except ImportError:
    RAGAS_AVAILABLE = False
    logger.info(
        "[RAGASEvaluator] RAGAS library not installed. "
        "Install with: pip install ragas datasets  "
        "Framework will continue with custom metrics only."
    )


class RAGASEvaluator(BaseEvaluator):
    """Evaluator that delegates to the RAGAS library for LLM-judge metrics.

    Gracefully raises ``ImportError`` when RAGAS is not installed so callers
    can catch and fall back to ``CustomMetricsEvaluator``.

    Metrics computed (requires RAGAS)
    -----------------------------------
    - faithfulness          : Is the answer grounded in the retrieved context?
    - answer_relevancy      : Does the answer address the question?
    - context_recall        : Are all reference facts present in the context?
    - context_precision     : Are retrieved chunks relevant to the question?
    """

    @property
    def name(self) -> str:
        return "RAGASEvaluator"

    def evaluate(
        self,
        responses: List[RAGResponse],
        dataset: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Runs RAGAS evaluation on the provided responses.

        Args:
            responses:  One RAGResponse per benchmark question.
            dataset:    Benchmark rows (dicts with ``question`` and ``ground_truth``).

        Returns:
            Dict of RAGAS metric scores.

        Raises:
            ImportError: If RAGAS is not installed.
        """
        if not RAGAS_AVAILABLE:
            raise ImportError(
                "RAGAS is not installed. Run: pip install ragas datasets\n"
                "Falling back to custom metrics is recommended."
            )

        # Build HuggingFace Dataset expected by RAGAS
        ragas_data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        for resp, row_dict in zip(responses, dataset):
            ground_truth = row_dict.get("ground_truth", "")
            ragas_data["question"].append(resp.query)
            ragas_data["answer"].append(resp.answer)
            ragas_data["contexts"].append([s.page_content for s in resp.sources])
            ragas_data["ground_truth"].append(ground_truth)

        hf_dataset = HFDataset.from_dict(ragas_data)
        metrics = [faithfulness, answer_relevancy, context_recall, context_precision]

        logger.info("[RAGASEvaluator] Running RAGAS evaluation on %d examples.", len(responses))
        result = _ragas_evaluate(hf_dataset, metrics=metrics)

        scores: Dict[str, Any] = {}
        for metric_name in ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]:
            val = result.get(metric_name)
            if val is not None:
                scores[f"ragas_{metric_name}"] = round(float(val), 4)

        logger.info("[RAGASEvaluator] RAGAS scores: %s", scores)
        return scores
