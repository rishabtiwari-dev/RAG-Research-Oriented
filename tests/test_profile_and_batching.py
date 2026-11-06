"""Tests for Sprint 5.5: Project-aware API configuration, credential masking, batching, and error handling."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from src.exceptions import AuthenticationError, ConfigurationMismatchError, QuotaExhaustedError
from src.experiment.resumption import ResumptionManager, RunConfiguration
from src.generation.error_classifier import (
    ErrorCategory,
    classify_provider_error,
    sanitize_error_message,
)
from src.generation.gemini import GeminiGenerator
from src.generation.profile import (
    DEFAULT_PROFILES,
    ProfileManager,
    ProjectProfile,
    compute_cost_usd,
    mask_credential,
)
from scripts.run_paired_pilot import run_pipeline


# ---------------------------------------------------------------------------
# 1. CREDENTIAL MASKING & REDACTION GUARANTEES
# ---------------------------------------------------------------------------

def test_mask_credential_redacts_keys_safely():
    """Verifies that mask_credential never reveals raw secret material."""
    raw_key = "AIzaSyFakeSecretKeyThatMustNeverBeExposed12345"
    masked = mask_credential(raw_key)

    assert "AIzaSy" not in masked
    assert "FakeSecret" not in masked
    assert "12345" not in masked
    assert masked.startswith("[KEY:sha256:")
    assert len(masked) == len("[KEY:sha256:") + 8 + 1  # prefix + 8 hex chars + ']'

    # Unset/empty checks
    assert mask_credential(None) == "[UNSET]"
    assert mask_credential("") == "[UNSET]"
    assert mask_credential("   ") == "[UNSET]"


def test_sanitize_error_message_masks_keys_and_tokens():
    """Verifies that sanitize_error_message scrubs API keys and Bearer tokens."""
    err = "Error 400 for key AIzaSyABC12345678901234567890123456789: Invalid"
    sanitized = sanitize_error_message(err)
    assert "AIzaSy" not in sanitized
    assert "[REDACTED_SECRET]" in sanitized or "[REDACTED_API_KEY]" in sanitized


# ---------------------------------------------------------------------------
# 2. PROFILE CONFIGURATION & MODEL DRIFT PREVENTION
# ---------------------------------------------------------------------------

def test_profile_resolution_default_and_named(monkeypatch):
    """Verifies resolving default and named profiles."""
    monkeypatch.setenv("GEMINI_API_KEY", "test_default_key_1234567890")
    monkeypatch.setenv("GEMINI_API_KEY_RAG_RESEARCH", "test_rag_key_1234567890")

    # Default profile
    p_default = ProfileManager.resolve_profile("default", expected_model="gemini-3.8-flash")
    assert p_default.profile_name == "default"
    assert p_default.api_key_env_var == "GEMINI_API_KEY"
    assert p_default.get_api_key() == "test_default_key_1234567890"

    # Named profile
    p_rag = ProfileManager.resolve_profile("rag_research", expected_model="gemini-3.8-flash")
    assert p_rag.profile_name == "rag_research"
    assert p_rag.get_api_key() == "test_rag_key_1234567890"


def test_profile_model_mismatch_raises_configuration_error():
    """Enforces Invariant C.6: switching to a profile with a mismatched model raises ConfigurationMismatchError."""
    custom_profile = ProjectProfile(
        profile_name="rogue_profile",
        model_name="gemini-1.5-pro",  # Different from expected gemini-3.8-flash
    )
    ProfileManager.register_profile(custom_profile)

    with pytest.raises(ConfigurationMismatchError) as exc_info:
        ProfileManager.resolve_profile("rogue_profile", expected_model="gemini-3.8-flash")

    assert "Profile model mismatch" in str(exc_info.value)
    assert "gemini-1.5-pro" in str(exc_info.value)


def test_profile_readiness_verification(monkeypatch):
    """Verifies profile readiness diagnostic check."""
    monkeypatch.setenv("GEMINI_API_KEY", "valid_long_enough_key_12345")
    profile = ProfileManager.resolve_profile("default", expected_model="gemini-3.8-flash")
    status = ProfileManager.verify_profile_readiness(profile, expected_model="gemini-3.8-flash")

    assert status["status"] == "READY"
    assert status["has_credential"] is True
    assert status["model_name"] == "gemini-3.8-flash"
    assert "valid_long_enough" not in status["masked_key"]
    assert status["masked_key"].startswith("[KEY:sha256:")


# ---------------------------------------------------------------------------
# 3. ERROR CLASSIFICATION FOR SPRINT 5.5 STOPPING RULES
# ---------------------------------------------------------------------------

def test_classify_http_402_billing_depleted():
    """Verifies that HTTP 402 prepayment credit depletion is classified as BILLING_DEPLETED and non-retryable."""
    raw_error = (
        "402 RESOURCE_EXHAUSTED. {'error': {'code': 402, "
        "'message': 'Your prepayment credits are depleted. Please go to AI Studio at https://ai.studio/projects...', "
        "'status': 'RESOURCE_EXHAUSTED'}}"
    )
    exc = RuntimeError(raw_error)
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.BILLING_DEPLETED
    assert classification.is_retryable is False
    assert classification.status_code == 402
    assert "Prepayment credits depleted" in classification.sanitized_message


def test_classify_http_403_permission_denied():
    """Verifies HTTP 403 permission error is classified as AUTH_ERROR and non-retryable."""
    raw_error = "403 PERMISSION_DENIED: The caller does not have permission"
    exc = RuntimeError(raw_error)
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.AUTH_ERROR
    assert classification.is_retryable is False
    assert classification.status_code == 403


def test_classify_http_404_not_found():
    """Verifies HTTP 404 model not found is classified as INVALID_REQUEST and non-retryable."""
    raw_error = "404 NOT_FOUND: models/gemini-old is not found"
    exc = RuntimeError(raw_error)
    classification = classify_provider_error(exc)

    assert classification.category == ErrorCategory.INVALID_REQUEST
    assert classification.is_retryable is False
    assert classification.status_code == 404


def test_gemini_generator_aborts_immediately_on_billing_depleted():
    """Verifies that GeminiGenerator._call_api does NOT retry on HTTP 402 depleted balance."""
    gen = GeminiGenerator(model_name="gemini-3.8-flash", max_retries=3)
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError(
        "402 RESOURCE_EXHAUSTED: Your prepayment credits are depleted."
    )
    gen._client = mock_client

    with patch("time.sleep") as mock_sleep:
        with pytest.raises(QuotaExhaustedError) as exc_info:
            gen._call_api("Test prompt")

        # Must abort on attempt 1 without sleeping or retrying
        assert mock_client.models.generate_content.call_count == 1
        assert mock_sleep.call_count == 0
        assert "Prepayment credits depleted" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 4. SMALL BATCH EXECUTION & MANIFEST VERIFICATION
# ---------------------------------------------------------------------------

def test_batch_size_limiting_and_manifests(tmp_path):
    """Verifies that batch execution respects batch_size=3 on a 5-query manifest."""
    # Create test manifest with 5 questions
    manifest_data = {
        "manifest_fingerprint": "test_batch_manifest_fp",
        "seed": 42,
        "questions": [
            {"question_id": f"q_test_{i}", "question": f"Question {i}?", "gold_answer": f"Answer {i}"}
            for i in range(1, 6)
        ],
    }
    manifest_file = tmp_path / "pilot_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f)

    run_dir = tmp_path / "runs"
    run_id = "test_batch_run_001"

    # Execute Batch 1 with batch_size=3
    res_b1 = run_pipeline(
        manifest_path=manifest_file,
        limit=5,
        k=2,
        n=1,
        output_dir=run_dir,
        run_id=run_id,
        use_fake_generator=True,
        batch_size=3,
        batch_number=1,
        profile_name="default",
    )

    batch_m_file = run_dir / run_id / "batch_manifest_b1.json"
    run_m_file = run_dir / run_id / "run_manifest.json"

    assert batch_m_file.exists()
    assert run_m_file.exists()

    with open(batch_m_file, "r", encoding="utf-8") as f:
        b_data = json.load(f)

    assert b_data["batch_number"] == 1
    assert b_data["batch_size"] == 3
    assert b_data["batch_metrics"]["queries_attempted"] == 3
    assert b_data["batch_metrics"]["successful_pairs"] == 3
    assert b_data["batch_metrics"]["stop_reason"] == "BATCH_COMPLETED"
    assert b_data["workload_breakdown"]["unattempted_queries_remaining"] == 2
    assert "masked_key" in b_data["project_profile"]

    # Execute Batch 2 with batch_size=3 (resuming)
    res_b2 = run_pipeline(
        manifest_path=manifest_file,
        limit=5,
        k=2,
        n=1,
        output_dir=run_dir,
        run_id=run_id,
        use_fake_generator=True,
        resume=True,
        batch_size=3,
        batch_number=2,
        profile_name="default",
    )

    batch_m_file_2 = run_dir / run_id / "batch_manifest_b2.json"
    assert batch_m_file_2.exists()

    with open(batch_m_file_2, "r", encoding="utf-8") as f:
        b2_data = json.load(f)

    # In Batch 2, only 2 remaining queries needed execution
    assert b2_data["batch_number"] == 2
    assert b2_data["batch_metrics"]["queries_attempted"] == 2
    assert b2_data["workload_breakdown"]["cumulative_valid_pairs"] == 5
    assert b2_data["workload_breakdown"]["unattempted_queries_remaining"] == 0


def test_cost_calculation():
    """Verifies that compute_cost_usd calculates Gemini 3.8 Flash pricing accurately."""
    # 1M prompt tokens = $0.075; 1M completion tokens = $0.30
    cost = compute_cost_usd(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert cost == 0.375


def test_batch_resumption_reprocess_plus_fresh_slicing(tmp_path: Path):
    """Verifies that batch resumption correctly allocates N reprocessed + M fresh queries up to batch_size."""
    run_dir = tmp_path / "pilot_runs"
    run_id = "test_reprocess_and_fresh_run"

    # Create manifest with 10 queries
    manifest_data = {
        "manifest_version": "1.0",
        "created_at": "2026-10-27T00:00:00Z",
        "seed": 42,
        "sample_size": 10,
        "questions": [
            {"question_id": f"q_{i}", "question": f"Question {i} text?", "gold_answer": f"Answer {i}"}
            for i in range(1, 11)
        ],
    }
    manifest_file = tmp_path / "pilot_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f)

    from src.generation.paired import GenerationConfig
    gen_fp = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "default"},
    ).compute_fingerprint()

    # Simulate Batch 1 where q_1, q_3, q_4 failed, and q_2, q_5 succeeded
    mgr_dir = run_dir / run_id
    mgr_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfiguration(
        run_id=run_id,
        manifest_path=str(manifest_file),
        manifest_fingerprint=None,
        seed=42,
        k=2,
        n=1,
        retriever_name="BM25Retriever",
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_provider="gemini",
        generation_model="gemini-3.8-flash",
        generation_config_fingerprint=gen_fp,
        api_profile="default",
        created_at="2026-10-27T00:00:00Z",
    )
    res_mgr = ResumptionManager(run_dir=mgr_dir, expected_config=cfg)
    res_mgr.validate_or_init_run(allow_resume=False)

    res_mgr.append_record({"query_id": "q_1", "is_valid_pair": False, "status": "GENERATION_ERROR"})
    res_mgr.append_record({"query_id": "q_2", "is_valid_pair": True, "status": "SUCCESS"})
    res_mgr.append_record({"query_id": "q_3", "is_valid_pair": False, "status": "GENERATION_ERROR"})
    res_mgr.append_record({"query_id": "q_4", "is_valid_pair": False, "status": "GENERATION_ERROR"})
    res_mgr.append_record({"query_id": "q_5", "is_valid_pair": True, "status": "SUCCESS"})

    # Dry-run Batch 2 with batch_size=6
    res_dry = run_pipeline(
        manifest_path=manifest_file,
        limit=10,
        k=2,
        n=1,
        output_dir=run_dir,
        run_id=run_id,
        use_fake_generator=True,
        resume=True,
        batch_size=6,
        batch_number=2,
        profile_name="default",
        dry_run=True,
    )

    assert res_dry["status"] == "DRY_RUN"
    assert res_dry["queries_to_skip_count"] == 2
    assert res_dry["queries_to_reprocess_count"] == 3
    assert res_dry["queries_in_batch_count"] == 6

    # Verify exact allocated queries: 3 reprocessed (q_1, q_3, q_4) + 3 fresh (q_6, q_7, q_8)
    expected_qids = ["q_1", "q_3", "q_4", "q_6", "q_7", "q_8"]
    assert res_dry["active_batch_qids"] == expected_qids
    assert len(set(res_dry["active_batch_qids"])) == 6
    assert "q_2" not in res_dry["active_batch_qids"]
    assert "q_5" not in res_dry["active_batch_qids"]


    # Small batch: 2,000 prompt tokens, 500 completion tokens
    # (2000 * 0.075 / 1e6) + (500 * 0.30 / 1e6) = 0.00015 + 0.00015 = 0.0003
    small_cost = compute_cost_usd(prompt_tokens=2000, completion_tokens=500)
    assert small_cost == 0.0003
