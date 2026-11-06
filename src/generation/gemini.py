"""Gemini generator — Sprint 6.5 upgrade.

Adds on top of the original implementation:
- Exponential-backoff retry for transient API errors (rate limits, 5xx).
- Context truncation: if the assembled prompt exceeds ``max_context_chars``,
  chunks are trimmed to fit, preserving the highest-ranked ones.
- Configurable prompt templates via ``prompt_template`` constructor arg.
- Richer error messages that include attempt number and root cause.
"""

import os
import time
from typing import Any, Dict, List, Optional, Union

from src.exceptions import (
    AttemptCeilingExceededError,
    AuthenticationError,
    GenerationError,
    InvalidRequestError,
    QuotaExhaustedError,
    RateLimitExceededError,
    TransientNetworkError,
)
from src.generation.attempt_budget import AttemptBudget
from src.generation.base import BaseGenerator, RAGResponse
from src.generation.error_classifier import (
    ErrorCategory,
    classify_provider_error,
    sanitize_error_message,
)
from src.ingestion.loader import Document
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_SYSTEM_PROMPT = (
    "You are a professional research assistant. "
    "Answer the user question based ONLY on the provided context. "
    "If the context does not contain enough information, say so clearly. "
    "Cite sources by referencing the filename and page number where relevant."
)

# Default prompt template — {system_prompt}, {context_section}, {query} are substituted.
_DEFAULT_PROMPT_TEMPLATE = (
    "{system_prompt}\n\n"
    "Context:\n"
    "---\n"
    "{context_section}\n"
    "---\n\n"
    "Question: {query}"
)


def _build_context_section(
    context_documents: List[Document],
    max_context_chars: Optional[int] = None,
) -> str:
    """Builds the context block, optionally truncating to fit token budgets.

    Highest-ranked chunks (lowest index) are kept when truncation is needed,
    matching the intuition that rank-1 is the most relevant.

    Args:
        context_documents:  Ordered list of retrieved Document objects.
        max_context_chars:  Hard character cap for the entire context section.
                            None means no truncation.

    Returns:
        str: The assembled context section string.
    """
    blocks: List[str] = []
    total_chars = 0

    for i, doc in enumerate(context_documents, start=1):
        filename = doc.metadata.get("filename", "unknown")
        page = doc.metadata.get("page_number", "?")
        score = doc.metadata.get("retrieval_score")
        score_str = f" | score={score:.3f}" if score is not None else ""
        header = f"[Source {i}] {filename} · page {page}{score_str}"
        block = f"{header}\n{doc.page_content.strip()}"

        if max_context_chars is not None:
            candidate_len = total_chars + len(block) + 5  # 5 for "---\n"
            if candidate_len > max_context_chars and blocks:
                logger.warning(
                    "[GeminiGenerator] Context truncated at chunk %d "
                    "(budget=%d chars, used=%d chars).",
                    i - 1, max_context_chars, total_chars,
                )
                break

        blocks.append(block)
        total_chars += len(block) + 5

    return "\n---\n".join(blocks)


def _build_prompt(
    query: str,
    context_documents: List[Document],
    system_prompt: str,
    prompt_template: str = _DEFAULT_PROMPT_TEMPLATE,
    max_context_chars: Optional[int] = None,
) -> str:
    """Assembles the final LLM prompt string.

    Separated from the class to keep it unit-testable and importable by
    tests/test_pipeline.py without instantiating a full generator.

    Args:
        query:              The user's question.
        context_documents:  Retrieved Document chunks.
        system_prompt:      Instruction paragraph prepended to the prompt.
        prompt_template:    Format string with ``{system_prompt}``,
                            ``{context_section}``, and ``{query}`` slots.
        max_context_chars:  Optional character cap for the context block.

    Returns:
        str: The fully assembled prompt.
    """
    context_section = _build_context_section(context_documents, max_context_chars)
    return prompt_template.format(
        system_prompt=system_prompt,
        context_section=context_section,
        query=query,
    )


class GeminiGenerator(BaseGenerator):
    """LLM generator backed by Google Gemini via the google-genai SDK.

    Sprint 6.5 additions
    --------------------
    - ``max_retries`` / ``retry_backoff_base``: exponential-backoff retry loop.
    - ``max_context_chars``: auto-truncate context before sending to API.
    - ``prompt_template``: swappable Jinja-style format string.

    Attributes:
        model_name:         Gemini model identifier (e.g. 'gemini-3.8-flash').
        temperature:        Sampling temperature [0, 1].
        max_tokens:         Maximum output tokens.
        system_prompt:      Default instruction prefix.
        max_retries:        Number of retry attempts on transient API errors.
        retry_backoff_base: Base seconds for exponential backoff (doubles each attempt).
        max_context_chars:  Character budget for context block (None = unlimited).
        prompt_template:    Format string for the assembled prompt.
    """

    def __init__(
        self,
        model_name: str = "gemini-3.8-flash",
        temperature: float = 0.3,
        max_tokens: int = 1024,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        max_retries: int = 3,
        retry_backoff_base: float = 1.0,
        max_context_chars: Optional[int] = None,
        prompt_template: str = _DEFAULT_PROMPT_TEMPLATE,
        profile: Optional[Union[str, Any]] = "default",
        timeout_seconds: Optional[float] = 60.0,
        attempt_budget: Optional[AttemptBudget] = None,
        thinking_budget: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.max_retries = max_retries
        self.retry_backoff_base = retry_backoff_base
        self.max_context_chars = max_context_chars
        self.prompt_template = prompt_template
        self.profile_spec = profile or "default"
        self.attempt_budget = attempt_budget
        self.thinking_budget = thinking_budget

        # Bounded client-side HTTP timeout (default: 60.0s, overridable via GEMINI_HTTP_TIMEOUT_SECONDS)
        resolved_timeout = timeout_seconds
        env_timeout = os.environ.get("GEMINI_HTTP_TIMEOUT_SECONDS")
        if env_timeout:
            try:
                resolved_timeout = float(env_timeout)
            except ValueError:
                pass
        self.timeout_seconds = float(resolved_timeout) if resolved_timeout is not None and resolved_timeout > 0 else 60.0

        self._client = None  # lazy-initialised
        self.last_usage = None
        self.last_finish_reason: Optional[str] = None
        self.last_attempts: int = 1
        self.total_http_attempts: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self):
        """Lazy-initialises the google-genai client.

        Raises:
            GenerationError: If GEMINI_API_KEY is not set or SDK is missing.
        """
        if self._client is not None:
            return self._client

        try:
            from google import genai  # noqa: PLC0415
            from google.genai import types  # noqa: PLC0415
        except ImportError as exc:
            raise GenerationError(
                "google-genai package is not installed. Run: pip install google-genai"
            ) from exc

        from src.generation.profile import ProfileManager  # noqa: PLC0415
        resolved_profile = ProfileManager.resolve_profile(self.profile_spec, expected_model=self.model_name)
        api_key = resolved_profile.get_api_key()

        # Google Gen AI SDK expects timeout in milliseconds (HttpOptions.timeout)
        timeout_ms = int(self.timeout_seconds * 1000) if self.timeout_seconds and self.timeout_seconds > 0 else None
        http_options = types.HttpOptions(timeout=timeout_ms) if timeout_ms is not None else None

        self._client = genai.Client(api_key=api_key, http_options=http_options)
        logger.info(
            "[GeminiGenerator] google-genai client initialised (model=%s, profile=%s, key_fp=%s, timeout=%.1fs).",
            self.model_name,
            resolved_profile.profile_name,
            resolved_profile.get_masked_key(),
            self.timeout_seconds,
        )
        return self._client

    def _call_api(self, prompt: str) -> str:
        """Calls the Gemini API with quota-aware error handling and bounded retry.

        - Rejects non-retryable daily quota exhaustion immediately without futile retries.
        - Honors provider retry-after delays up to a bounded maximum wait.
        - Enforces a bounded cumulative retry duration to prevent hanging.
        - Sanitizes all log messages to prevent secret leakage.

        Args:
            prompt: Fully assembled prompt string.

        Returns:
            str: The model's text response.

        Raises:
            QuotaExhaustedError: On hard or daily quota exhaustion (immediate abort).
            AuthenticationError: On 401/403 or invalid credentials (immediate abort).
            InvalidRequestError: On 400 or malformed request (immediate abort).
            RateLimitExceededError: On transient 429 after retries are exhausted.
            TransientNetworkError: On 5xx server or connection errors after retries.
            GenerationError: On other unclassified provider failures.
        """
        from google.genai import types  # noqa: PLC0415

        client = self._get_client()
        last_exc: Optional[Exception] = None
        total_retry_elapsed = 0.0
        max_total_retry_duration = 60.0
        max_single_wait = 30.0

        for attempt in range(1, self.max_retries + 1):
            if self.attempt_budget is not None and not self.attempt_budget.acquire():
                logger.warning(
                    "[GeminiGenerator] Outbound HTTP attempt blocked: attempt budget exhausted (%d/%s).",
                    self.attempt_budget.attempts_count,
                    self.attempt_budget.max_attempts,
                )
                raise AttemptCeilingExceededError(
                    f"Attempt budget exhausted ({self.attempt_budget.attempts_count}/{self.attempt_budget.max_attempts}). Outbound HTTP request blocked.",
                    max_attempts=self.attempt_budget.max_attempts,
                    attempts_count=self.attempt_budget.attempts_count,
                )

            self.total_http_attempts += 1
            self.last_attempts = attempt
            try:
                config_kwargs: Dict[str, Any] = {
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens,
                }
                if getattr(self, "thinking_budget", None) is not None:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_budget=self.thinking_budget
                    )

                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                self.last_usage = getattr(response, "usage_metadata", None)

                finish_reason = None
                if hasattr(response, "candidates") and response.candidates:
                    raw_fr = getattr(response.candidates[0], "finish_reason", None)
                    if raw_fr is not None:
                        finish_reason = raw_fr.value if hasattr(raw_fr, "value") else str(raw_fr)
                self.last_finish_reason = finish_reason

                return response.text or ""

            except GenerationError:
                raise  # propagate our own exceptions immediately

            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                classification = classify_provider_error(exc)

                # 1. Non-retryable quota or billing exhaustion -> ABORT IMMEDIATELY, DO NOT SLEEP OR RETRY
                if classification.category in (ErrorCategory.QUOTA_EXHAUSTED, ErrorCategory.BILLING_DEPLETED):
                    logger.error(
                        "[GeminiGenerator] Quota/billing exhausted (%s, quota_id=%s, retry_delay=%s): %s. Aborting immediately without retry.",
                        classification.category.value,
                        classification.quota_id,
                        classification.retry_delay_seconds,
                        classification.sanitized_message,
                    )
                    raise QuotaExhaustedError(
                        message=classification.sanitized_message,
                        quota_id=classification.quota_id,
                        retry_delay_seconds=classification.retry_delay_seconds,
                    ) from exc

                # 2. Non-retryable authentication or client request error
                if classification.category == ErrorCategory.AUTH_ERROR:
                    logger.error("[GeminiGenerator] Authentication failure: %s", classification.sanitized_message)
                    raise AuthenticationError(classification.sanitized_message) from exc

                if classification.category == ErrorCategory.INVALID_REQUEST:
                    # Allow 1 transient retry on 400 INVALID_ARGUMENT (e.g. gateway socket glitch)
                    if attempt < 2 and "invalid_argument" in classification.sanitized_message.lower():
                        logger.warning(
                            "[GeminiGenerator] Encountered 400 INVALID_ARGUMENT on attempt %d; retrying after 1.5s backoff.",
                            attempt,
                        )
                        time.sleep(1.5)
                        continue
                    logger.error("[GeminiGenerator] Invalid request: %s", classification.sanitized_message)
                    raise InvalidRequestError(classification.sanitized_message) from exc

                # 3. Retryable transient errors (Rate limit or 5xx server error)
                if classification.is_retryable and attempt < self.max_retries:
                    # Determine wait time honoring provider-supplied retry delay if reasonable
                    if classification.retry_delay_seconds is not None:
                        wait = classification.retry_delay_seconds
                    else:
                        wait = self.retry_backoff_base * (2 ** (attempt - 1))

                    # Bound single sleep
                    wait = min(wait, max_single_wait)

                    # Bound total cumulative retry duration
                    if total_retry_elapsed + wait > max_total_retry_duration:
                        logger.error(
                            "[GeminiGenerator] Total retry budget exceeded (%.1fs > %.1fs). Aborting retries.",
                            total_retry_elapsed + wait,
                            max_total_retry_duration,
                        )
                        break

                    logger.warning(
                        "[GeminiGenerator] Transient %s on attempt %d/%d: %s — retrying in %.1fs.",
                        classification.category.value,
                        attempt,
                        self.max_retries,
                        classification.sanitized_message,
                        wait,
                    )
                    time.sleep(wait)
                    total_retry_elapsed += wait
                else:
                    logger.error(
                        "[GeminiGenerator] Non-retryable or final attempt failed: %s",
                        classification.sanitized_message,
                    )
                    break

        # Final exception raising with classified type
        final_class = classify_provider_error(last_exc) if last_exc else None
        sanitized_err = final_class.sanitized_message if final_class else str(last_exc)

        if final_class and final_class.category == ErrorCategory.RATE_LIMIT:
            raise RateLimitExceededError(
                f"Gemini API rate limit exceeded after {self.max_retries} attempts for model '{self.model_name}': {sanitized_err}",
                retry_delay_seconds=final_class.retry_delay_seconds,
            ) from last_exc
        elif final_class and final_class.category == ErrorCategory.TRANSIENT_SERVER:
            raise TransientNetworkError(
                f"Gemini API transient server error after {self.max_retries} attempts for model '{self.model_name}': {sanitized_err}"
            ) from last_exc
        else:
            raise GenerationError(
                f"Gemini API call failed after {self.max_retries} attempt(s) for model '{self.model_name}': {sanitized_err}"
            ) from last_exc

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate(
        self,
        query: str,
        context_documents: List[Document],
        system_prompt: Optional[str] = None,
    ) -> RAGResponse:
        """Calls the Gemini API and returns a structured RAGResponse.

        Applies context truncation and retry logic before the API call.

        Args:
            query:              User question string.
            context_documents:  Retrieved Document chunks.
            system_prompt:      Override for the default system instruction.

        Returns:
            RAGResponse with the generated answer and full source list.

        Raises:
            GenerationError: On API failure after all retries, or missing key.
        """
        effective_system = system_prompt or self.system_prompt
        prompt = _build_prompt(
            query=query,
            context_documents=context_documents,
            system_prompt=effective_system,
            prompt_template=self.prompt_template,
            max_context_chars=self.max_context_chars,
        )

        logger.info(
            "[GeminiGenerator] Calling '%s' — %d context chunk(s), prompt=%d chars.",
            self.model_name,
            len(context_documents),
            len(prompt),
        )

        start = time.perf_counter()
        answer_text = self._call_api(prompt)
        latency = time.perf_counter() - start

        logger.info("[GeminiGenerator] Response received in %.3fs.", latency)

        return RAGResponse(
            answer=answer_text,
            sources=context_documents,
            query=query,
            latency=latency,
            model=self.model_name,
            metadata={
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "num_sources": len(context_documents),
                "prompt_length": len(prompt),
                "max_context_chars": self.max_context_chars,
            },
        )

    def generate_text(self, prompt: str) -> str:
        """Generates text completion directly from an assembled prompt string.

        Delegates directly to `_call_api` to ensure full quota classification,
        bounded backoff retry, credential sanitization, and immediate aborts.

        Args:
            prompt: Fully assembled prompt string.

        Returns:
            str: Generated completion text.
        """
        return self._call_api(prompt)

    def get_last_usage(self) -> Dict[str, Optional[int]]:
        """Returns token usage metadata from the most recent successful API call."""
        if self.last_usage is None:
            return {
                "prompt_tokens": None,
                "completion_tokens": None,
                "thinking_tokens": None,
                "total_tokens": None,
            }
        return {
            "prompt_tokens": getattr(self.last_usage, "prompt_token_count", None),
            "completion_tokens": getattr(self.last_usage, "candidates_token_count", None),
            "thinking_tokens": getattr(self.last_usage, "thoughts_token_count", None),
            "total_tokens": getattr(self.last_usage, "total_token_count", None),
        }

    def get_last_finish_reason(self) -> Optional[str]:
        """Returns provider finish reason string from the most recent successful API call."""
        return getattr(self, "last_finish_reason", None)

    def get_last_attempts(self) -> int:
        """Returns the number of HTTP attempts (initial + retries) taken by the last call."""
        return getattr(self, "last_attempts", 1)
