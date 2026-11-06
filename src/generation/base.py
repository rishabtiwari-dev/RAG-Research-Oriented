"""Abstract base class for all LLM generator implementations.

Defines the single method contract that every generator (Gemini, OpenAI,
Anthropic, Ollama, …) must honour. Downstream code (RAGPipeline, tests,
evaluation) depends *only* on this abstraction — never on a concrete SDK.

This satisfies the Dependency Inversion Principle and makes provider swaps
zero-impact on the orchestration layer.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.ingestion.loader import Document


@dataclass
class RAGResponse:
    """Structured response object returned by the RAG pipeline.

    Attributes:
        answer:        The generated answer text.
        sources:       The Document chunks used as context.
        query:         The original user query.
        latency:       Wall-clock seconds from query ingestion to final answer.
        model:         The LLM model identifier that produced the answer.
        metadata:      Arbitrary key-value pairs for experiment tracking.
    """
    answer: str
    sources: List[Document]
    query: str
    latency: float
    model: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseGenerator(ABC):
    """Abstract contract for text-generation backends.

    Implementing classes must be side-effect free at construction time —
    heavy initialisation (e.g. loading model weights or creating an API
    client) should happen lazily inside `generate`.
    """

    @abstractmethod
    def generate(
        self,
        query: str,
        context_documents: List[Document],
        system_prompt: Optional[str] = None,
    ) -> RAGResponse:
        """Generates an answer grounded in the supplied context documents.

        Args:
            query:              The user's question.
            context_documents:  Retrieved chunks to use as context.
            system_prompt:      Optional instruction prepended to the LLM call.

        Returns:
            RAGResponse containing the answer, sources, and telemetry.
        """
        ...

    def generate_text(self, prompt: str) -> str:
        """Generates text completion directly from an assembled prompt string.

        Default implementation wraps `prompt` as a query with empty context.
        Subclasses with native prompt completion endpoints (e.g. Gemini, vLLM, Ollama)
        should override this method with direct provider text generation.

        Args:
            prompt: Fully assembled prompt string.

        Returns:
            str: Generated completion text.
        """
        response = self.generate(query=prompt, context_documents=[])
        return response.answer
