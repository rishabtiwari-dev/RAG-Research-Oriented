"""Unit tests for quota-aware provider error handling and classification.

Enforces Sprint 4.6 Workstream A requirements:
- Distinguishes daily quota exhaustion (429 RESOURCE_EXHAUSTED) from transient throttling.
- Classifies authentication, invalid request, and transient server errors.
- Never logs API keys, authorization tokens, or sensitive credentials.
- Aborts immediately on daily quota exhaustion without futile retries.
- Honors provider retry-after delays up to bounded maximums.
- Verifies that failed generation invalidates the paired comparison and short-circuits.
"""

from unittest.mock import MagicMock, patch
import pytest

from src.exceptions import (
    AuthenticationError,
    GenerationError,
    InvalidRequestError,
    QuotaExhaustedError,
    RateLimitExceededError,
    TransientNetworkError,
)
from src.generation.error_classifier import (
    ErrorCategory,
    classify_provider_error,
    parse_retry_delay,
    sanitize_error_message,
)
from src.generation.gemini import GeminiGenerator
from src.generation.paired import (
    BranchID,
    GenerationConfig,
    GenerationResult,
    PairedGenerator,
)
from src.evaluation.paired_evaluator import PairedEvaluator


# ---------------------------------------------------------------------------
# 1. ERROR CLASSIFICATION TESTS
# ---------------------------------------------------------------------------

def test_classify_daily_quota_exhaustion():
    """Verifies that Google FreeTier RESOURCE_EXHAUSTED with 14,172s delay is classified as QUOTA_EXHAUSTED."""
    error_payload = (
        '429 Resource has been exhausted (e.g. check quota). '
        '{"status": "RESOURCE_EXHAUSTED", "details": [{'
        '"@type": "type.googleapis.com/google.rpc.QuotaFailure", '
        '"violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests", '
        '"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"}]}, '
        '{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "14172s"}]}'
    )
    exc = RuntimeError(error_payload)
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.QUOTA_EXHAUSTED
    assert classification.is_retryable is False
    assert classification.retry_delay_seconds == 14172.0
    assert classification.quota_id == "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    assert classification.status_code == 429


def test_classify_transient_rate_limit():
    """Verifies that transient rate limit with short retry delay is classified as RATE_LIMIT."""
    error_msg = '429 Rate limit exceeded. Please retryDelay: 2.5s'
    exc = RuntimeError(error_msg)
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.RATE_LIMIT
    assert classification.is_retryable is True
    assert classification.retry_delay_seconds == 2.5
    assert classification.status_code == 429


def test_classify_authentication_error():
    """Verifies that 401 or UNAUTHENTICATED error is classified as AUTH_ERROR (non-retryable)."""
    exc = RuntimeError("401 API_KEY_INVALID: API key not valid. Please pass a valid API key.")
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.AUTH_ERROR
    assert classification.is_retryable is False
    assert classification.status_code == 401


def test_classify_invalid_argument():
    """Verifies that 400 or INVALID_ARGUMENT error is classified as INVALID_REQUEST (non-retryable)."""
    exc = RuntimeError("400 INVALID_ARGUMENT: contents field must not be empty.")
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.INVALID_REQUEST
    assert classification.is_retryable is False
    assert classification.status_code == 400


def test_classify_transient_server_error():
    """Verifies that 503 or UNAVAILABLE error is classified as TRANSIENT_SERVER (retryable)."""
    exc = RuntimeError("503 Service Unavailable: The model is overloaded. Please try again later.")
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.TRANSIENT_SERVER
    assert classification.is_retryable is True
    assert classification.status_code == 503


def test_sanitization_masks_api_keys_and_tokens():
    """Verifies that raw API keys and Bearer tokens are redacted from error messages."""
    raw_msg = (
        "Failed request to https://generativelanguage.googleapis.com/v1beta/models?key=AIzaSyA1234567890abcdef1234567890abcdef "
        "Authorization: Bearer ya29.a0AfH6SMC_secret_token_value_here"
    )
    sanitized = sanitize_error_message(raw_msg)

    assert "AIzaSy" not in sanitized
    assert "ya29.a0AfH" not in sanitized
    assert "[REDACTED_API_KEY]" in sanitized or "REDACTED" in sanitized


def test_parse_retry_delay_formats():
    """Verifies that parse_retry_delay extracts delays across various formatting styles."""
    assert parse_retry_delay('retryDelay: "14172s"') == 14172.0
    assert parse_retry_delay('retryDelay: 30') == 30.0
    assert parse_retry_delay('retry-after: 5.5s') == 5.5
    assert parse_retry_delay('wait 10 seconds') == 10.0
    assert parse_retry_delay('no delay specified') is None


# ---------------------------------------------------------------------------
# 2. GENERATOR RETRY & ABORT BEHAVIOR TESTS
# ---------------------------------------------------------------------------

def test_call_api_aborts_immediately_on_quota_exhaustion():
    """Verifies that GeminiGenerator._call_api does NOT retry on daily quota exhaustion."""
    generator = GeminiGenerator(model_name="gemini-3.8-flash", max_retries=3)

    mock_client = MagicMock()
    # Mock generate_content raising FreeTier 429 quota exhaustion
    mock_client.models.generate_content.side_effect = RuntimeError(
        '429 Resource has been exhausted. quotaId: "GenerateRequestsPerDayPerProjectPerModel-FreeTier", retryDelay: "14172s"'
    )
    generator._client = mock_client

    with patch("time.sleep") as mock_sleep:
        with pytest.raises(QuotaExhaustedError) as exc_info:
            generator._call_api("Test prompt")

        # Must fail on attempt 1 without any sleep or retry
        assert mock_client.models.generate_content.call_count == 1
        assert mock_sleep.call_count == 0
        assert "GenerateRequestsPerDayPerProjectPerModel-FreeTier" in (exc_info.value.quota_id or "")


def test_call_api_retries_transient_error_and_succeeds():
    """Verifies that GeminiGenerator._call_api retries transient errors with bounded backoff."""
    generator = GeminiGenerator(model_name="gemini-3.8-flash", max_retries=3, retry_backoff_base=0.1)

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = "Paris"

    # Attempt 1: 503 unavailable, Attempt 2: success
    mock_client.models.generate_content.side_effect = [
        RuntimeError("503 Service Unavailable: overloaded"),
        mock_resp,
    ]
    generator._client = mock_client

    with patch("time.sleep") as mock_sleep:
        res = generator._call_api("Test prompt")
        assert res == "Paris"
        assert mock_client.models.generate_content.call_count == 2
        assert mock_sleep.call_count == 1


def test_call_api_aborts_immediately_on_auth_failure():
    """Verifies that GeminiGenerator._call_api aborts immediately on 401 auth error."""
    generator = GeminiGenerator(model_name="gemini-3.8-flash", max_retries=3)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("401 UNAUTHENTICATED: API key invalid")
    generator._client = mock_client

    with patch("time.sleep") as mock_sleep:
        with pytest.raises(AuthenticationError):
            generator._call_api("Test prompt")

        assert mock_client.models.generate_content.call_count == 1
        assert mock_sleep.call_count == 0


# ---------------------------------------------------------------------------
# 3. PAIRED EVALUATOR SHORT-CIRCUIT & QUOTA STATUS TESTS
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_paired_selection():
    """Builds a deterministic PairedSelectionResult fixture for evaluator tests."""
    from src.experiment.schema import Candidate, CandidatePool
    from src.experiment.evidence_matcher import EvidenceMatcher
    from src.experiment.selection import run_paired_selection
    from src.retrieval.reranker import CrossEncoderReranker

    cands = [
        Candidate(
            candidate_id="cand_01",
            document_id="doc_paris",
            chunk_id="chunk_01",
            chunk_index=0,
            text="The Eiffel Tower is in Paris.",
            retrieval_rank=1,
            retrieval_score=0.9,
            retriever_name="BM25",
        ),
        Candidate(
            candidate_id="cand_02",
            document_id="doc_rome",
            chunk_id="chunk_02",
            chunk_index=0,
            text="The Colosseum is in Rome.",
            retrieval_rank=2,
            retrieval_score=0.8,
            retriever_name="BM25",
        ),
    ]
    pool = CandidatePool(
        pool_id="pool_test_01",
        query_id="q_test_01",
        query_text="Where is Eiffel Tower?",
        retriever_name="BM25",
        requested_k=2,
        achieved_k=2,
        pool_origin="observational",
        candidates=cands,
    )
    matcher = EvidenceMatcher()
    reranker = CrossEncoderReranker(scorer=lambda pairs: [0.85, 0.20])
    return run_paired_selection(pool, reranker=reranker, n_budget=2, evidence_matcher=matcher)


def test_evaluator_short_circuits_ce_when_no_ce_fails_quota(sample_paired_selection):
    """Verifies that if No-CE branch exhausts quota, CE branch is short-circuited to save calls."""
    mock_backend = MagicMock()
    # Mock backend raising QuotaExhaustedError
    mock_backend._call_api.side_effect = QuotaExhaustedError(
        "Free tier daily quota exceeded",
        quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        retry_delay_seconds=14172.0,
    )

    generator = PairedGenerator(backend_generator=mock_backend)
    evaluator = PairedEvaluator(generator=generator, generation_config=GenerationConfig())

    record = evaluator.evaluate_paired_query(
        paired_selection=sample_paired_selection,
        query_text="Where is the Eiffel Tower?",
        gold_answers="Paris",
    )

    assert record.is_valid_pair is False
    assert record.status == "QUOTA_EXHAUSTED"
    assert record.no_ce_generation.status == "QUOTA_EXHAUSTED"
    assert record.ce_generation.status == "SKIPPED_DUE_TO_NO_CE_FAILURE"
    # Ensure backend was only called ONCE (for No-CE), not twice!
    assert mock_backend._call_api.call_count == 1
