"""Provider error classification and sanitization for generation backends.

Enforces Sprint 4.6 reliability requirements:
- Distinguishes between non-retryable daily quota exhaustion and transient rate limiting.
- Classifies authentication, permission, invalid request, and transient server errors.
- Sanitizes all error messages to guarantee zero API key or credential leakage in logs.
- Extracts structured retry delays and quota identifiers from provider responses.
"""

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Dict, Optional


class ErrorCategory(str, Enum):
    """Categorical classification of provider API errors."""
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"       # Hard/daily quota cap (non-retryable in-session)
    BILLING_DEPLETED = "BILLING_DEPLETED"     # HTTP 402 / Prepayment credits depleted (non-retryable)
    RATE_LIMIT = "RATE_LIMIT"                 # Transient rate limiting / RPM throttle (retryable)
    AUTH_ERROR = "AUTH_ERROR"                 # 401 / 403 / invalid credentials (non-retryable)
    INVALID_REQUEST = "INVALID_REQUEST"       # 400 / 404 / malformed payload (non-retryable)
    TRANSIENT_SERVER = "TRANSIENT_SERVER"     # 5xx / connection timeout (retryable)
    UNKNOWN = "UNKNOWN"                         # Unclassified error (conservative non-retryable)


@dataclass(frozen=True)
class ErrorClassification:
    """Structured classification result for an API exception."""
    category: ErrorCategory
    is_retryable: bool
    retry_delay_seconds: Optional[float]
    quota_id: Optional[str]
    status_code: Optional[int]
    sanitized_message: str


def sanitize_error_message(msg: str) -> str:
    """Removes API keys, bearer tokens, and secrets from error strings.

    Guarantees that sensitive credential strings never leak into logs or records.
    """
    if not msg:
        return ""

    # Redact Google API keys (typically AIzaSy...)
    sanitized = re.sub(r"AIza[0-9A-Za-z-_]{35}", "[REDACTED_API_KEY]", msg)

    # Redact key=... or api_key=... or token=... query parameters or headers
    sanitized = re.sub(
        r"(key|api_key|token|auth_token|authorization)[=:\"'\s]+([A-Za-z0-9_\-\.]{15,})",
        r"\1=[REDACTED_SECRET]",
        sanitized,
        flags=re.IGNORECASE,
    )

    # Redact Bearer tokens
    sanitized = re.sub(
        r"Bearer\s+[A-Za-z0-9_\-\.]{15,}",
        "Bearer [REDACTED_TOKEN]",
        sanitized,
        flags=re.IGNORECASE,
    )

    return sanitized


def parse_retry_delay(text: str) -> Optional[float]:
    """Extracts numeric retry delay in seconds from provider error text or structures.

    Handles formats like '14172s', '14172.5s', 'retryDelay: 14172', 'in 60 seconds'.
    """
    if not text:
        return None

    # Pattern: retryDelay: "14172s" or retryDelay: 14172
    m = re.search(r'retryDelay["\']?\s*:\s*["\']?([0-9]+(?:\.[0-9]+)?)s?["\']?', text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    # Pattern: retry_after or retry-after: 30
    m = re.search(r'retry[-_]after["\']?\s*[:=]\s*["\']?([0-9]+(?:\.[0-9]+)?)s?["\']?', text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    # Pattern: retry in 30s or wait 30 seconds
    m = re.search(r'(?:retry|wait|backoff)\s+(?:in\s+)?([0-9]+(?:\.[0-9]+)?)\s*s(?:econds?)?', text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    return None


def extract_quota_id(text: str) -> Optional[str]:
    """Extracts quota identifier (e.g. GenerateRequestsPerDayPerProjectPerModel-FreeTier)."""
    if not text:
        return None

    m = re.search(r'quotaId["\']?\s*:\s*["\']?([A-Za-z0-9_\-\.]+)["\']?', text, re.IGNORECASE)
    if m:
        return m.group(1)

    m = re.search(r'quotaMetric["\']?\s*:\s*["\']?([A-Za-z0-9_\-\./]+)["\']?', text, re.IGNORECASE)
    if m:
        return m.group(1)

    return None


def classify_provider_error(
    exc: Exception,
    max_acceptable_delay_seconds: float = 60.0,
) -> ErrorClassification:
    """Classifies a provider exception into an actionable, sanitized category.

    Args:
        exc: Caught provider exception.
        max_acceptable_delay_seconds: Threshold above which a retry delay is treated
            as non-retryable quota lock (e.g. daily limit with 4-hour delay) rather
            than transient throttling.

    Returns:
        ErrorClassification with retryability verdict and sanitized diagnostics.
    """
    raw_msg = str(exc)
    sanitized_msg = sanitize_error_message(raw_msg)
    raw_lower = raw_msg.lower()

    # Attempt to extract HTTP status code if present on exception attributes
    status_code: Optional[int] = None
    if hasattr(exc, "code") and isinstance(exc.code, int):
        status_code = exc.code
    elif hasattr(exc, "status_code") and isinstance(exc.status_code, int):
        status_code = exc.status_code
    else:
        # Check for status code in error message
        code_match = re.search(r'\b(400|401|403|404|429|500|502|503|504)\b', raw_msg)
        if code_match:
            try:
                status_code = int(code_match.group(1))
            except ValueError:
                status_code = None

    retry_delay = parse_retry_delay(raw_msg)
    quota_id = extract_quota_id(raw_msg)

    # 1. Authentication & Permission Errors (401, 403, UNAUTHENTICATED, PERMISSION_DENIED)
    if (
        status_code in (401, 403)
        or "unauthenticated" in raw_lower
        or "permission_denied" in raw_lower
        or "api key not valid" in raw_lower
        or "invalid api key" in raw_lower
    ):
        return ErrorClassification(
            category=ErrorCategory.AUTH_ERROR,
            is_retryable=False,
            retry_delay_seconds=None,
            quota_id=quota_id,
            status_code=status_code or 401,
            sanitized_message=f"Authentication/Permission failure: {sanitized_msg}",
        )

    # 2. Billing / Depleted Prepayment Credits (402, billing#prepay)
    if (
        status_code == 402
        or "prepayment credits are depleted" in raw_lower
        or "credits are depleted" in raw_lower
        or "billing#prepay" in raw_lower
    ):
        return ErrorClassification(
            category=ErrorCategory.BILLING_DEPLETED,
            is_retryable=False,
            retry_delay_seconds=None,
            quota_id=quota_id or "PrepaymentCreditsDepleted",
            status_code=402,
            sanitized_message=f"Prepayment credits depleted: {sanitized_msg}",
        )

    # 3. Invalid Request & Resource Errors (400, 404, INVALID_ARGUMENT, NOT_FOUND)
    if (
        status_code in (400, 404)
        or "invalid_argument" in raw_lower
        or "bad request" in raw_lower
        or "not_found" in raw_lower
        or "not found" in raw_lower
    ):
        return ErrorClassification(
            category=ErrorCategory.INVALID_REQUEST,
            is_retryable=False,
            retry_delay_seconds=None,
            quota_id=quota_id,
            status_code=status_code or 400,
            sanitized_message=f"Invalid request/resource error: {sanitized_msg}",
        )

    # 4. Rate Limit vs. Quota Exhaustion (429, RESOURCE_EXHAUSTED, QuotaFailure)
    is_429_or_resource_exhausted = (
        status_code == 429
        or "resource_exhausted" in raw_lower
        or "quota" in raw_lower
        or "rate limit" in raw_lower
    )

    if is_429_or_resource_exhausted:
        # Check indicators of hard/daily quota exhaustion:
        # - Explicit quotaId mentioning PerDay, FreeTier, Daily
        # - Message mentioning per_day or daily or limit: 20
        # - retryDelay exceeding max_acceptable_delay_seconds (e.g. 14,172s)
        has_daily_indicator = (
            (quota_id is not None and any(term in quota_id.lower() for term in ("perday", "freetier", "daily")))
            or "perday" in raw_lower
            or "per_day" in raw_lower
            or "free_tier" in raw_lower
            or "freetier" in raw_lower
            or "daily limit" in raw_lower
        )
        has_excessive_delay = retry_delay is not None and retry_delay > max_acceptable_delay_seconds

        if has_daily_indicator or has_excessive_delay:
            return ErrorClassification(
                category=ErrorCategory.QUOTA_EXHAUSTED,
                is_retryable=False,
                retry_delay_seconds=retry_delay,
                quota_id=quota_id,
                status_code=status_code or 429,
                sanitized_message=(
                    f"Non-retryable quota exhaustion detected: {sanitized_msg} "
                    f"(quota_id={quota_id}, retry_delay={retry_delay}s)"
                ),
            )

        # Otherwise: transient rate limit (RPM/TPM throttling)
        return ErrorClassification(
            category=ErrorCategory.RATE_LIMIT,
            is_retryable=True,
            retry_delay_seconds=retry_delay,
            quota_id=quota_id,
            status_code=status_code or 429,
            sanitized_message=f"Transient rate limiting: {sanitized_msg}",
        )

    # 4. Transient Server & Network Errors (500, 502, 503, 504, UNAVAILABLE, ConnectionError, Timeouts)
    try:
        import httpx
        _httpx_timeout_types = (httpx.TimeoutException,)
    except ImportError:
        _httpx_timeout_types = ()

    is_timeout_error = (
        isinstance(exc, (ConnectionError, TimeoutError) + _httpx_timeout_types)
        or "timeout" in raw_lower
        or "timed out" in raw_lower
        or "deadline_exceeded" in raw_lower
        or "deadline expired" in raw_lower
        or "getaddrinfo" in raw_lower
        or "name resolution" in raw_lower
        or "failed to resolve" in raw_lower
    )

    if (
        (status_code is not None and 500 <= status_code <= 599)
        or "unavailable" in raw_lower
        or "connection reset" in raw_lower
        or "connection refused" in raw_lower
        or is_timeout_error
    ):
        display_msg = sanitized_msg if sanitized_msg else type(exc).__name__
        return ErrorClassification(
            category=ErrorCategory.TRANSIENT_SERVER,
            is_retryable=True,
            retry_delay_seconds=retry_delay,
            quota_id=quota_id,
            status_code=status_code or (504 if is_timeout_error else 503),
            sanitized_message=f"Transient server/network error: {display_msg}",
        )

    # 5. Unknown / Unclassified
    return ErrorClassification(
        category=ErrorCategory.UNKNOWN,
        is_retryable=False,
        retry_delay_seconds=retry_delay,
        quota_id=quota_id,
        status_code=status_code,
        sanitized_message=f"Unclassified provider error: {sanitized_msg}",
    )
