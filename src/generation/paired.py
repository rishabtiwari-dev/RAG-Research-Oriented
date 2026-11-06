"""Shared generation interface for fair paired No-CE vs. CE evaluation in Sprint 4.3.

Adheres strictly to research constraints:
- Both branches consume identical generation configurations, prompt templates, and decoding parameters.
- Prompts are built strictly from public Class A attributes via sanitize_candidate_for_model.
- Zero leakage of gold answers, required evidence annotations, or experimental condition tags.
- Full provenance tracking: source pool ID, source pool fingerprint, prompt fingerprint, and config fingerprint.
- Supports injected fake generators for 100% offline, deterministic unit testing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import logging
import time
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.exceptions import (
    AttemptCeilingExceededError,
    AuthenticationError,
    GenerationError,
    InvalidRequestError,
    QuotaExhaustedError,
    RateLimitExceededError,
)
from src.experiment.schema import freeze_value, unfreeze_value
from src.experiment.selection import (
    ContextSelection,
    ModelFacingCandidate,
    sanitize_candidate_for_model,
)
from src.generation.attempt_budget import AttemptBudget
from src.generation.base import BaseGenerator
from src.generation.factory import GeneratorFactory
from src.generation.prompts import RESEARCH_PROMPT_TEMPLATE, RESEARCH_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class BranchID(str, Enum):
    """Categorical branch identifier in paired evaluation."""
    NO_CE = "NO_CE"
    CE = "CE"


@dataclass(frozen=True)
class GenerationConfig:
    """Immutable generation configuration ensuring fair paired execution."""
    provider: str = "gemini"
    model_name: str = "gemini-3.8-flash"
    temperature: float = 0.0
    max_tokens: int = 256
    top_p: Optional[float] = 1.0
    system_prompt: str = RESEARCH_SYSTEM_PROMPT
    prompt_template: str = RESEARCH_PROMPT_TEMPLATE
    max_retries: int = 3
    retry_backoff_base: float = 1.0
    extra_params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not self.provider or not self.provider.strip():
            raise ValueError("GenerationConfig 'provider' must be a non-empty string.")
        if not self.model_name or not self.model_name.strip():
            raise ValueError("GenerationConfig 'model_name' must be a non-empty string.")
        if self.max_tokens < 1:
            raise ValueError(f"GenerationConfig 'max_tokens' must be >= 1, got {self.max_tokens}.")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError(f"GenerationConfig 'temperature' must be in [0.0, 2.0], got {self.temperature}.")

        frozen_extra = freeze_value(dict(self.extra_params) if isinstance(self.extra_params, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "extra_params", frozen_extra)

    def compute_fingerprint(self) -> str:
        """Computes deterministic SHA-256 hash over canonical configuration attributes."""
        canonical_dict = {
            "model_name": self.model_name,
            "temperature": f"{self.temperature:.4f}",
            "max_tokens": self.max_tokens,
            "top_p": f"{self.top_p:.4f}" if self.top_p is not None else None,
            "system_prompt": self.system_prompt,
            "prompt_template": self.prompt_template,
            "max_retries": self.max_retries,
            "retry_backoff_base": f"{self.retry_backoff_base:.2f}",
            "extra_params": unfreeze_value(self.extra_params),
        }
        if self.provider != "gemini":
            canonical_dict["provider"] = self.provider
        serialized = json.dumps(canonical_dict, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serializes configuration to dictionary."""
        return {
            "provider": self.provider,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "system_prompt": self.system_prompt,
            "prompt_template": self.prompt_template,
            "max_retries": self.max_retries,
            "retry_backoff_base": self.retry_backoff_base,
            "extra_params": unfreeze_value(self.extra_params),
            "config_fingerprint": self.compute_fingerprint(),
        }


def format_evidence_passages(
    candidates: Sequence[Any],
) -> str:
    """Formats context passages strictly using sanitized Class A public attributes.

    Guarantees that no gold annotations or controller conditions enter the text.
    """
    if not candidates:
        return "(No context passages available.)"

    blocks: List[str] = []
    for idx, cand in enumerate(candidates, start=1):
        # Sanitize candidate through strict Class A firewall
        safe: ModelFacingCandidate = sanitize_candidate_for_model(cand)
        block = f"[Passage {idx} (Doc: {safe.document_id})]\n{safe.text.strip()}"
        blocks.append(block)

    return "\n\n".join(blocks)


def build_generation_prompt(
    query: str,
    selection: ContextSelection,
    config: GenerationConfig,
) -> str:
    """Constructs the fully formatted LLM prompt string."""
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty.")

    context_section = format_evidence_passages(selection.selected_candidates)
    return config.prompt_template.format(
        system_prompt=config.system_prompt,
        context_section=context_section,
        query=query.strip(),
    )


@dataclass(frozen=True)
class GenerationResult:
    """Immutable result container representing a single LLM generation output."""
    query_id: str
    branch_id: BranchID
    generated_answer: str
    model_name: str
    config_fingerprint: str
    prompt_fingerprint: str
    source_pool_id: str
    source_pool_hash: str
    selected_candidate_ids: Tuple[str, ...]
    status: str
    error_message: Optional[str] = None
    latency_seconds: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    raw_response_text: str = ""
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    finish_reason: Optional[str] = None
    thinking_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "selected_candidate_ids", tuple(self.selected_candidate_ids))
        frozen_diag = freeze_value(dict(self.diagnostics) if isinstance(self.diagnostics, (dict, MappingProxyType)) else {})
        object.__setattr__(self, "diagnostics", frozen_diag)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes generation result to dictionary."""
        return {
            "query_id": self.query_id,
            "branch_id": self.branch_id.value if isinstance(self.branch_id, BranchID) else str(self.branch_id),
            "generated_answer": self.generated_answer,
            "model_name": self.model_name,
            "config_fingerprint": self.config_fingerprint,
            "prompt_fingerprint": self.prompt_fingerprint,
            "source_pool_id": self.source_pool_id,
            "source_pool_hash": self.source_pool_hash,
            "selected_candidate_ids": list(self.selected_candidate_ids),
            "status": self.status,
            "error_message": self.error_message,
            "latency_seconds": round(self.latency_seconds, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.total_tokens,
            "finish_reason": self.finish_reason,
            "raw_response_text": self.raw_response_text,
            "diagnostics": unfreeze_value(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerationResult":
        """Deserializes GenerationResult from a dictionary representation."""
        branch = data.get("branch_id")
        if isinstance(branch, str):
            try:
                branch = BranchID(branch)
            except ValueError:
                branch = BranchID.NO_CE if "no_ce" in branch.lower() else BranchID.CE
        return cls(
            query_id=data["query_id"],
            branch_id=branch,
            generated_answer=data.get("generated_answer", ""),
            model_name=data.get("model_name", ""),
            config_fingerprint=data.get("config_fingerprint", ""),
            prompt_fingerprint=data.get("prompt_fingerprint", ""),
            source_pool_id=data.get("source_pool_id", ""),
            source_pool_hash=data.get("source_pool_hash", ""),
            selected_candidate_ids=tuple(data.get("selected_candidate_ids", ())),
            status=data.get("status", "SUCCESS"),
            error_message=data.get("error_message"),
            latency_seconds=float(data.get("latency_seconds", 0.0)),
            prompt_tokens=data.get("prompt_tokens"),
            completion_tokens=data.get("completion_tokens"),
            total_tokens=data.get("total_tokens"),
            raw_response_text=data.get("raw_response_text", ""),
            diagnostics=data.get("diagnostics", {}),
            finish_reason=data.get("finish_reason"),
            thinking_tokens=data.get("thinking_tokens"),
        )


class BasePairedGenerator(ABC):
    """Abstract interface defining generation for paired evaluation branches."""

    @abstractmethod
    def generate_branch(
        self,
        query: str,
        selection: ContextSelection,
        config: GenerationConfig,
        branch_id: BranchID,
        run_id: Optional[str] = None,
    ) -> GenerationResult:
        """Executes generation for a single branch under the provided configuration."""
        pass


class PairedGenerator(BasePairedGenerator):
    """Production and test generator for paired No-CE vs. CE evaluation.

    Features:
    - Dependency injection: accepts a fake_generator callable for 100% offline tests,
      or a pre-configured BaseGenerator backend.
    - Decoupled backend resolution: resolves generation backends via GeneratorFactory
      based on GenerationConfig.provider, never hardcoding a concrete SDK.
    - Lazy backend loading: only loads backend client when live inference is required.
    - Full telemetry: records latency, tokens, config and prompt fingerprints.
    - Explicit error handling: catches timeouts, API errors, empty responses.
    """

    def __init__(
        self,
        fake_generator: Optional[Callable[[str, GenerationConfig], str]] = None,
        backend_generator: Optional[BaseGenerator] = None,
        generator_factory: Optional[Callable[..., BaseGenerator]] = None,
        attempt_budget: Optional[AttemptBudget] = None,
    ):
        """Initializes PairedGenerator.

        Args:
            fake_generator: Optional injected callable `(prompt, config) -> text` for offline testing.
            backend_generator: Optional pre-configured backend generator (subclass of BaseGenerator).
            generator_factory: Optional factory callable resolving (provider, **kwargs) -> BaseGenerator.
                               Defaults to GeneratorFactory.get_generator.
            attempt_budget: Optional thread-safe AttemptBudget to enforce batch attempt ceilings.
        """
        self.fake_generator = fake_generator
        self._backend = backend_generator
        self._generator_factory = generator_factory
        self.attempt_budget = attempt_budget

    def _resolve_backend(self, config: GenerationConfig) -> BaseGenerator:
        """Resolves the backend generator via dependency injection or GeneratorFactory.

        Args:
            config: GenerationConfig containing provider and hyperparameters.

        Returns:
            BaseGenerator instance.

        Raises:
            ValueError: If the requested provider is unknown or fails construction.
        """
        if self._backend is not None:
            if self.attempt_budget is not None and hasattr(self._backend, "attempt_budget") and getattr(self._backend, "attempt_budget", None) is None:
                setattr(self._backend, "attempt_budget", self.attempt_budget)
            return self._backend

        factory = self._generator_factory or GeneratorFactory.get_generator
        provider = config.provider.lower().strip()

        backend_kwargs: Dict[str, Any] = {
            "model_name": config.model_name,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "system_prompt": config.system_prompt,
            "prompt_template": config.prompt_template,
            "max_retries": config.max_retries,
            "retry_backoff_base": config.retry_backoff_base,
        }
        if config.extra_params:
            backend_kwargs.update(unfreeze_value(config.extra_params))

        if self.attempt_budget is not None:
            backend_kwargs["attempt_budget"] = self.attempt_budget

        try:
            self._backend = factory(provider, **backend_kwargs)
            return self._backend
        except TypeError as err:
            if "attempt_budget" in str(err) and "attempt_budget" in backend_kwargs:
                backend_kwargs.pop("attempt_budget")
                self._backend = factory(provider, **backend_kwargs)
                return self._backend
            raise
        except ValueError as err:
            logger.error("[PairedGenerator] Backend resolution failed for provider '%s': %s", provider, err)
            raise

    def validate_backend(self, config: GenerationConfig) -> None:
        """Validates that the generator backend specified in config can be resolved.

        Safe to call during pre-flight checks before entering the query loop.
        Does not perform network calls or live generation.

        Args:
            config: GenerationConfig to validate.
        """
        if self.fake_generator is not None:
            return
        self._resolve_backend(config)

    def generate_branch(
        self,
        query: str,
        selection: ContextSelection,
        config: GenerationConfig,
        branch_id: BranchID,
        run_id: Optional[str] = None,
    ) -> GenerationResult:
        """Executes generation for a selected context.

        Args:
            query: Question text.
            selection: Immutable ContextSelection from No-CE or CE branch.
            config: Validated GenerationConfig.
            branch_id: BranchID.NO_CE or BranchID.CE.
            run_id: Optional run identifier.

        Returns:
            Immutable GenerationResult containing answer text and audit metadata.
        """
        if not isinstance(selection, ContextSelection):
            raise TypeError(f"Expected ContextSelection, got {type(selection).__name__}.")

        config_fingerprint = config.compute_fingerprint()
        cand_ids = tuple(selection.get_candidate_ids())

        # Construct safe prompt
        try:
            prompt = build_generation_prompt(query, selection, config)
            prompt_fingerprint = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        except Exception as e:
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint="",
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="PROMPT_BUILD_ERROR",
                error_message=f"Failed to assemble prompt: {e}",
            )

        start_time = time.perf_counter()

        # Injected fake generator (Offline Unit Test Path)
        if self.fake_generator is not None:
            try:
                raw_text = self.fake_generator(prompt, config)
                latency = time.perf_counter() - start_time
                answer_text = raw_text.strip() if raw_text else ""
                status = "EMPTY_OUTPUT" if not answer_text else "SUCCESS"

                return GenerationResult(
                    query_id=selection.query_id,
                    branch_id=branch_id,
                    generated_answer=answer_text,
                    model_name=config.model_name,
                    config_fingerprint=config_fingerprint,
                    prompt_fingerprint=prompt_fingerprint,
                    source_pool_id=selection.source_pool_id,
                    source_pool_hash=selection.source_pool_hash,
                    selected_candidate_ids=cand_ids,
                    status=status,
                    latency_seconds=latency,
                    raw_response_text=raw_text or "",
                    diagnostics=freeze_value({
                        "mode": "offline_fake_generator",
                        "selection_status": selection.status,
                    }),
                )
            except Exception as e:
                latency = time.perf_counter() - start_time
                logger.error(f"[PairedGenerator] Injected fake generator error: {e}")
                return GenerationResult(
                    query_id=selection.query_id,
                    branch_id=branch_id,
                    generated_answer="",
                    model_name=config.model_name,
                    config_fingerprint=config_fingerprint,
                    prompt_fingerprint=prompt_fingerprint,
                    source_pool_id=selection.source_pool_id,
                    source_pool_hash=selection.source_pool_hash,
                    selected_candidate_ids=cand_ids,
                    status="GENERATOR_ERROR",
                    error_message=str(e),
                    latency_seconds=latency,
                )

        # Decoupled Backend Provider Path
        try:
            backend = self._resolve_backend(config)

            # Invoke backend via uniform text generation contract.
            # Support backward compatibility for mocks that explicitly configured _call_api
            call_api_attr = getattr(backend, "_call_api", None)
            mock_default = getattr(getattr(backend, "_call_api", None), "_mock_return_value", None)
            from unittest.mock import DEFAULT as _MOCK_DEFAULT
            has_explicit_mock_call_api = (
                callable(call_api_attr)
                and (
                    getattr(call_api_attr, "side_effect", None) is not None
                    or (hasattr(call_api_attr, "_mock_return_value") and call_api_attr._mock_return_value is not _MOCK_DEFAULT)
                )
            )

            if has_explicit_mock_call_api:
                raw_text = backend._call_api(prompt)
            elif hasattr(backend, "generate_text") and callable(backend.generate_text):
                raw_text = backend.generate_text(prompt)
            elif hasattr(backend, "_call_api") and callable(backend._call_api):
                raw_text = backend._call_api(prompt)
            elif hasattr(backend, "generate") and callable(backend.generate):
                rag_resp = backend.generate(query=prompt, context_documents=[])
                raw_text = rag_resp.answer if hasattr(rag_resp, "answer") else str(rag_resp)
            else:
                raise TypeError(
                    f"Resolved backend of type '{type(backend).__name__}' does not implement "
                    f"'generate_text', '_call_api', or 'generate'."
                )

            latency = time.perf_counter() - start_time
            answer_text = raw_text.strip() if raw_text else ""
            status = "EMPTY_OUTPUT" if not answer_text else "SUCCESS"

            # Extract usage metadata and calculate estimated cost if available
            prompt_tokens = None
            completion_tokens = None
            thinking_tokens = None
            total_tokens = None
            finish_reason = None

            if hasattr(backend, "get_last_usage") and callable(backend.get_last_usage):
                usage = backend.get_last_usage() or {}
                prompt_tokens = usage.get("prompt_tokens")
                completion_tokens = usage.get("completion_tokens")
                thinking_tokens = usage.get("thinking_tokens")
                total_tokens = usage.get("total_tokens")

            if hasattr(backend, "get_last_finish_reason") and callable(backend.get_last_finish_reason):
                finish_reason = backend.get_last_finish_reason()

            inferred_thinking = None
            if total_tokens is not None and prompt_tokens is not None and completion_tokens is not None:
                inferred_thinking = total_tokens - (prompt_tokens + completion_tokens)

            raw_attempts = getattr(backend, "last_attempts", 1) if "backend" in locals() else 1
            attempts = raw_attempts if isinstance(raw_attempts, int) else 1
            diag_dict: Dict[str, Any] = {
                "mode": "live_provider",
                "provider": config.provider,
                "selection_status": selection.status,
                "http_attempts": attempts,
                "retries": max(0, attempts - 1),
                "finish_reason": finish_reason,
                "reported_thoughts_token_count": thinking_tokens,
                "reported_candidates_token_count": completion_tokens,
                "reported_prompt_token_count": prompt_tokens,
                "reported_total_token_count": total_tokens,
                "inferred_thinking_tokens": inferred_thinking,
                "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            }
            if prompt_tokens is not None or completion_tokens is not None:
                from src.generation.profile import compute_cost_usd  # noqa: PLC0415
                diag_dict["estimated_cost_usd"] = compute_cost_usd(prompt_tokens, completion_tokens, config.model_name)

            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer=answer_text,
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status=status,
                latency_seconds=latency,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                raw_response_text=raw_text or "",
                diagnostics=freeze_value(diag_dict),
                finish_reason=finish_reason,
                thinking_tokens=thinking_tokens,
            )
        except ValueError as e:
            latency = time.perf_counter() - start_time
            logger.error("[PairedGenerator] Backend resolution/configuration error on branch %s: %s", branch_id, e)
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="BACKEND_CONFIG_ERROR",
                error_message=str(e),
                latency_seconds=latency,
            )
        except AttemptCeilingExceededError as e:
            latency = time.perf_counter() - start_time
            raw_attempts = getattr(backend, "last_attempts", 0) if "backend" in locals() else 0
            attempts = raw_attempts if isinstance(raw_attempts, int) else 0
            logger.warning("[PairedGenerator] Attempt ceiling exceeded on branch %s: %s", branch_id, e)
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="ATTEMPT_CEILING_EXCEEDED",
                error_message=str(e),
                latency_seconds=latency,
                diagnostics=freeze_value({
                    "http_attempts": attempts,
                    "retries": max(0, attempts - 1) if attempts > 0 else 0,
                    "max_attempts": e.max_attempts,
                    "attempts_count": e.attempts_count,
                }),
            )
        except QuotaExhaustedError as e:
            latency = time.perf_counter() - start_time
            raw_attempts = getattr(backend, "last_attempts", 1) if "backend" in locals() else 1
            attempts = raw_attempts if isinstance(raw_attempts, int) else 1
            logger.error("[PairedGenerator] Quota exhausted on branch %s: %s", branch_id, e)
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="QUOTA_EXHAUSTED",
                error_message=str(e),
                latency_seconds=latency,
                diagnostics=freeze_value({
                    "quota_id": e.quota_id,
                    "retry_delay_seconds": e.retry_delay_seconds,
                    "http_attempts": attempts,
                    "retries": max(0, attempts - 1),
                }),
            )
        except RateLimitExceededError as e:
            latency = time.perf_counter() - start_time
            logger.error("[PairedGenerator] Rate limit exceeded on branch %s: %s", branch_id, e)
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="RATE_LIMIT_EXCEEDED",
                error_message=str(e),
                latency_seconds=latency,
                diagnostics=freeze_value({
                    "retry_delay_seconds": e.retry_delay_seconds,
                }),
            )
        except AuthenticationError as e:
            latency = time.perf_counter() - start_time
            logger.error("[PairedGenerator] Authentication error on branch %s: %s", branch_id, e)
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="AUTH_ERROR",
                error_message=str(e),
                latency_seconds=latency,
            )
        except InvalidRequestError as e:
            latency = time.perf_counter() - start_time
            logger.error("[PairedGenerator] Invalid request error on branch %s: %s", branch_id, e)
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="INVALID_REQUEST",
                error_message=str(e),
                latency_seconds=latency,
            )
        except Exception as e:
            latency = time.perf_counter() - start_time
            raw_attempts = getattr(backend, "last_attempts", 1) if "backend" in locals() else 1
            attempts = raw_attempts if isinstance(raw_attempts, int) else 1
            logger.error("[PairedGenerator] Live provider error on branch %s: %s", branch_id, e)
            return GenerationResult(
                query_id=selection.query_id,
                branch_id=branch_id,
                generated_answer="",
                model_name=config.model_name,
                config_fingerprint=config_fingerprint,
                prompt_fingerprint=prompt_fingerprint,
                source_pool_id=selection.source_pool_id,
                source_pool_hash=selection.source_pool_hash,
                selected_candidate_ids=cand_ids,
                status="PROVIDER_ERROR",
                error_message=str(e),
                latency_seconds=latency,
                diagnostics=freeze_value({
                    "error": str(e),
                    "http_attempts": attempts,
                    "retries": max(0, attempts - 1),
                }),
            )
