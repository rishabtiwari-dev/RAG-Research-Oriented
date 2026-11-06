"""Unit tests for Gemini HTTP timeout hardening, classification, and crash-safe resumption.

Enforces Sprint 5.8 Workstream:
- Supported SDK HTTP timeout configuration in milliseconds via types.HttpOptions.
- Error classification of httpx.TimeoutException (ReadTimeout, ConnectTimeout, etc.) as TRANSIENT_SERVER.
- Safe retry bounds and maximum HTTP attempt ceilings on timeouts.
- Short-circuiting CE branch when No-CE times out to prevent unpaired comparisons.
- Zero answer / invalid pair guarantees on timeout failures (no partial response leakage).
- Durable branch cache reuse when CE times out after successful No-CE.
- Scientific configuration fingerprint preservation (cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680).
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import httpx
import pytest

from src.exceptions import TransientNetworkError
from src.generation.error_classifier import (
    ErrorCategory,
    classify_provider_error,
)
from src.generation.gemini import GeminiGenerator
from src.generation.paired import (
    BranchID,
    GenerationConfig,
    PairedGenerator,
)
from src.evaluation.paired_evaluator import PairedEvaluator


# ---------------------------------------------------------------------------
# FIXTURES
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


# ---------------------------------------------------------------------------
# 1. TIMEOUT ERROR CLASSIFICATION TESTS
# ---------------------------------------------------------------------------

def test_classify_httpx_read_timeout_as_transient_server():
    """Verifies that httpx.ReadTimeout is classified as TRANSIENT_SERVER and retryable."""
    exc = httpx.ReadTimeout("The read operation timed out")
    classification = classify_provider_error(exc)
    assert classification.category == ErrorCategory.TRANSIENT_SERVER
    assert classification.is_retryable is True
    assert classification.status_code == 504
    assert "timed out" in classification.sanitized_message.lower()


def test_classify_httpx_connect_timeout_as_transient_server():
    """Verifies that httpx.ConnectTimeout is classified as TRANSIENT_SERVER and retryable."""
    exc = httpx.ConnectTimeout("Connection timed out")
    classification = classify_provider_error(exc)
    assert classification.category == ErrorCategory.TRANSIENT_SERVER
    assert classification.is_retryable is True
    assert classification.status_code == 504


def test_classify_empty_message_timeout_as_transient_server():
    """Verifies that timeout exceptions with empty str(exc) are properly labeled and retryable."""
    exc = httpx.ReadTimeout("")
    classification = classify_provider_error(exc)
    assert classification.category == ErrorCategory.TRANSIENT_SERVER
    assert classification.is_retryable is True
    assert "ReadTimeout" in classification.sanitized_message


def test_classify_deadline_expired_server_message_as_transient_server():
    """Verifies Google 503 'Deadline expired before operation could complete' is classified as TRANSIENT_SERVER."""
    exc = Exception("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'Deadline expired before operation could complete.'}}")
    classification = classify_provider_error(exc)
    assert classification.category == ErrorCategory.TRANSIENT_SERVER
    assert classification.is_retryable is True
    assert classification.status_code == 503


# ---------------------------------------------------------------------------
# 2. SDK CLIENT TIMEOUT CONFIGURATION TESTS
# ---------------------------------------------------------------------------

def test_gemini_generator_configures_sdk_timeout_in_milliseconds():
    """Verifies that timeout_seconds is converted to milliseconds for types.HttpOptions."""
    gen = GeminiGenerator(timeout_seconds=45.0, profile="free_tier")
    assert gen.timeout_seconds == 45.0

    with patch("src.generation.profile.ProfileManager.resolve_profile") as mock_profile:
        prof = MagicMock()
        prof.profile_name = "free_tier"
        prof.get_api_key.return_value = "fake_test_key"
        prof.get_masked_key.return_value = "[KEY:sha256:fake]"
        mock_profile.return_value = prof

        with patch("google.genai.Client") as mock_client_cls:
            gen._get_client()
            mock_client_cls.assert_called_once()
            call_kwargs = mock_client_cls.call_args.kwargs
            assert "http_options" in call_kwargs
            http_opts = call_kwargs["http_options"]
            assert http_opts.timeout == 45000  # 45 seconds * 1000 ms


def test_gemini_generator_defaults_to_60s_timeout():
    """Verifies default timeout is 60.0s (60,000ms)."""
    old_env = os.environ.pop("GEMINI_HTTP_TIMEOUT_SECONDS", None)
    try:
        gen = GeminiGenerator(profile="free_tier")
        assert gen.timeout_seconds == 60.0
    finally:
        if old_env is not None:
            os.environ["GEMINI_HTTP_TIMEOUT_SECONDS"] = old_env


def test_gemini_generator_respects_env_var_override():
    """Verifies GEMINI_HTTP_TIMEOUT_SECONDS overrides default timeout."""
    with patch.dict(os.environ, {"GEMINI_HTTP_TIMEOUT_SECONDS": "90.0"}):
        gen = GeminiGenerator(profile="free_tier")
        assert gen.timeout_seconds == 90.0


# ---------------------------------------------------------------------------
# 3. TIMEOUT RETRY CEILING & ERROR PROPAGATION TESTS
# ---------------------------------------------------------------------------

def test_gemini_generator_retries_on_timeout_and_raises_transient_network_error():
    """Verifies that repeated timeouts retry up to max_retries and raise TransientNetworkError."""
    gen = GeminiGenerator(max_retries=3, retry_backoff_base=0.01, timeout_seconds=1.0)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = httpx.ReadTimeout("The read operation timed out")
    gen._client = mock_client

    with pytest.raises(TransientNetworkError) as exc_info:
        gen._call_api("Test prompt")

    assert "transient server error after 3 attempts" in str(exc_info.value).lower()
    assert gen.total_http_attempts == 3
    assert gen.last_attempts == 3


def test_paired_generator_captures_timeout_as_provider_error_with_zero_answer(sample_paired_selection):
    """Verifies that PairedGenerator safely records a timeout with empty answer and full attempt diagnostics."""
    mock_backend = MagicMock()
    mock_backend._call_api.side_effect = TransientNetworkError("Gemini API transient server error after 3 attempts: ReadTimeout")
    mock_backend.last_attempts = 3

    pgen = PairedGenerator(backend_generator=mock_backend)
    cfg = GenerationConfig(provider="gemini", model_name="gemini-3.8-flash")

    res = pgen.generate_branch(
        query="Where is Eiffel Tower?",
        selection=sample_paired_selection.no_ce_selection,
        config=cfg,
        branch_id=BranchID.NO_CE,
    )
    assert res.status == "PROVIDER_ERROR"
    assert res.generated_answer == ""
    assert res.prompt_tokens is None
    assert res.completion_tokens is None
    assert res.diagnostics["http_attempts"] == 3
    assert res.diagnostics["retries"] == 2


def test_evaluator_skips_ce_branch_when_no_ce_times_out(sample_paired_selection):
    """Verifies paired evaluator short-circuits CE when No-CE fails with timeout."""
    mock_backend = MagicMock()
    mock_backend._call_api.side_effect = TransientNetworkError("ReadTimeout")
    mock_backend.last_attempts = 3

    pgen = PairedGenerator(backend_generator=mock_backend)
    cfg = GenerationConfig(provider="gemini", model_name="gemini-3.8-flash")
    evaluator = PairedEvaluator(generator=pgen, generation_config=cfg)

    record = evaluator.evaluate_paired_query(
        paired_selection=sample_paired_selection,
        query_text="Where is Eiffel Tower?",
        gold_answers=["Paris"],
    )

    assert record.is_valid_pair is False
    assert record.status == "GENERATION_ERROR"
    assert record.no_ce_generation.status == "PROVIDER_ERROR"
    assert record.ce_generation.status == "SKIPPED_DUE_TO_NO_CE_FAILURE"
    assert "PROVIDER_ERROR" in record.failure_reason
    # Only No-CE was dispatched; CE was skipped
    assert mock_backend._call_api.call_count == 1


# ---------------------------------------------------------------------------
# 4. EXPERIMENT FINGERPRINT & DEDUPLICATION INVARIANTS
# ---------------------------------------------------------------------------

def test_generation_config_fingerprint_preservation():
    """Verifies that the scientific experiment fingerprint is unaffected by timeout hardening."""
    cfg = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    expected_fingerprint = "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680"
    assert cfg.compute_fingerprint() == expected_fingerprint


def test_no_duplicate_records_on_reconciliation(tmp_path: Path):
    """Verifies ResumptionManager enforces deduplication by query_id keeping the latest valid record."""
    from src.experiment.resumption import ResumptionManager, RunConfiguration
    base_cfg = RunConfiguration(
        run_id="test_run",
        manifest_path="data/pilot/pilot_manifest.json",
        manifest_fingerprint="abc_manifest_hash_123",
        seed=42,
        created_at="2026-10-29T00:00:00Z",
        k=20,
        n=5,
        retriever_name="BM25",
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_provider="gemini",
        generation_model="gemini-3.8-flash",
        generation_config_fingerprint="cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680",
    )
    mgr = ResumptionManager(run_dir=tmp_path, expected_config=base_cfg)
    mgr.validate_or_init_run(allow_resume=False)

    # First attempt timed out (failed)
    mgr.append_record({"query_id": "q_timeout_dup", "is_valid_pair": False, "status": "GENERATION_ERROR"})
    # Second attempt succeeded
    mgr.append_record({"query_id": "q_timeout_dup", "is_valid_pair": True, "status": "SUCCESS"})

    manifest = [{"question_id": "q_timeout_dup", "question": "Test?"}]
    plan = mgr.build_plan(manifest)
    assert "q_timeout_dup" in plan.queries_to_skip
    assert "q_timeout_dup" not in plan.queries_to_reprocess

    reconciled = mgr.get_reconciled_records()
    assert len(reconciled) == 1
    assert reconciled[0]["query_id"] == "q_timeout_dup"
    assert reconciled[0]["is_valid_pair"] is True
    assert reconciled[0]["status"] == "SUCCESS"
