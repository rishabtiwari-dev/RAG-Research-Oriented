"""Unit and contract tests for Sprint 5.1 generation backend decoupling.

Enforces Task D requirements:
1. Gemini backend compatibility through the revised abstraction.
2. Explicit backend selection and invalid configuration rejection.
3. Correct dependency injection or factory resolution.
4. No accidental Gemini client initialization for a different selected backend.
5. Identical generation configuration across paired branches.
6. Existing error classification and quota short-circuiting.
7. Checkpoint/resumption configuration compatibility and provider drift detection.
8. Model-input anti-leakage guarantees.
9. Failed generation still invalidates the pair.
10. Backward compatibility with existing interfaces.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from src.exceptions import (
    ConfigurationMismatchError,
    PairedSelectionError,
    QuotaExhaustedError,
)
from src.experiment.resumption import ResumptionManager, RunConfiguration
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.experiment.selection import (
    ContextSelection,
    PairedSelectionResult,
    run_paired_selection,
)
from src.generation.base import BaseGenerator, RAGResponse
from src.generation.factory import GeneratorFactory
from src.generation.gemini import GeminiGenerator
from src.generation.paired import (
    BranchID,
    GenerationConfig,
    GenerationResult,
    PairedGenerator,
    build_generation_prompt,
)
from src.evaluation.paired_evaluator import PairedEvaluator
from src.retrieval.reranker import CrossEncoderReranker


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

class MockLocalBackend(BaseGenerator):
    """Custom mock generator implementing BaseGenerator contract for offline testing."""

    def __init__(self, model_name: str = "mock-local-model", **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs
        self.generate_text_call_count = 0
        self.last_prompt = None

    def generate(self, query: str, context_documents, system_prompt=None) -> RAGResponse:
        return RAGResponse(
            answer="Answer from mock generate",
            sources=context_documents,
            query=query,
            latency=0.01,
            model=self.model_name,
        )

    def generate_text(self, prompt: str) -> str:
        self.generate_text_call_count += 1
        self.last_prompt = prompt
        return f"Mock answer for prompt of length {len(prompt)}"


@pytest.fixture
def sample_pool() -> CandidatePool:
    """Fixture producing a standard 5-candidate pool."""
    cands = [
        Candidate(
            candidate_id=f"c_{i}",
            document_id=f"doc_{i}",
            chunk_id=f"ch_{i}",
            chunk_index=0,
            text=f"Passage text {i} about multi-hop reasoning.",
            retrieval_rank=i + 1,
            retrieval_score=1.0 - (i * 0.1),
            retriever_name="bm25",
        )
        for i in range(5)
    ]
    return CandidatePool(
        pool_id="pool_test_decouple",
        query_id="q_test_decouple",
        query_text="Where is the Eiffel Tower located and who designed it?",
        retriever_name="bm25",
        candidates=tuple(cands),
        requested_k=5,
        achieved_k=5,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )


@pytest.fixture
def sample_paired_selection(sample_pool) -> PairedSelectionResult:
    """Fixture producing verified PairedSelectionResult."""
    reranker = CrossEncoderReranker(scorer=lambda pairs: [0.9, 0.8, 0.7, 0.6, 0.5])
    return run_paired_selection(pool=sample_pool, n_budget=2, reranker=reranker)


# ---------------------------------------------------------------------------
# 1. GEMINI BACKEND COMPATIBILITY THROUGH REVISED ABSTRACTION
# ---------------------------------------------------------------------------

def test_gemini_backend_compatibility_via_factory():
    """Verifies GeneratorFactory resolves GeminiGenerator and exposes generate_text."""
    gen = GeneratorFactory.get_generator("gemini", model_name="gemini-3.8-flash", temperature=0.0)
    assert isinstance(gen, GeminiGenerator)
    assert isinstance(gen, BaseGenerator)
    assert gen.model_name == "gemini-3.8-flash"
    assert hasattr(gen, "generate_text")
    assert callable(gen.generate_text)


def test_gemini_generate_text_delegates_to_call_api():
    """Verifies that GeminiGenerator.generate_text calls _call_api."""
    gen = GeminiGenerator(model_name="gemini-3.8-flash")
    with patch.object(gen, "_call_api", return_value="Test answer") as mock_api:
        ans = gen.generate_text("Prompt content")
        assert ans == "Test answer"
        mock_api.assert_called_once_with("Prompt content")


# ---------------------------------------------------------------------------
# 2. EXPLICIT BACKEND SELECTION AND INVALID CONFIGURATION REJECTION
# ---------------------------------------------------------------------------

def test_explicit_backend_selection_and_unknown_provider_rejection(sample_paired_selection):
    """Verifies unknown provider is clearly rejected without initializing clients."""
    bad_config = GenerationConfig(
        provider="nonexistent_provider_xyz",
        model_name="test-model",
    )
    generator = PairedGenerator()

    # validate_backend must raise ValueError with clear message
    with pytest.raises(ValueError) as exc_info:
        generator.validate_backend(bad_config)
    assert "Unknown generation provider 'nonexistent_provider_xyz'" in str(exc_info.value)
    assert "gemini" in str(exc_info.value)

    # In execution, branch records BACKEND_CONFIG_ERROR cleanly
    res = generator.generate_branch(
        query="Test query?",
        selection=sample_paired_selection.no_ce_selection,
        config=bad_config,
        branch_id=BranchID.NO_CE,
    )
    assert res.status == "BACKEND_CONFIG_ERROR"
    assert "Unknown generation provider" in (res.error_message or "")


def test_empty_or_whitespace_provider_rejected_at_config_init():
    """Verifies GenerationConfig rejects empty or whitespace provider strings."""
    with pytest.raises(ValueError) as exc_info:
        GenerationConfig(provider="")
    assert "GenerationConfig 'provider' must be a non-empty string." in str(exc_info.value)

    with pytest.raises(ValueError) as exc_info:
        GenerationConfig(provider="   ")
    assert "GenerationConfig 'provider' must be a non-empty string." in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. CORRECT DEPENDENCY INJECTION AND FACTORY RESOLUTION
# ---------------------------------------------------------------------------

def test_dependency_injection_uses_injected_backend(sample_paired_selection):
    """Verifies PairedGenerator uses injected backend_generator without touching factory."""
    injected_backend = MockLocalBackend(model_name="injected-local-v1")
    generator = PairedGenerator(backend_generator=injected_backend)
    config = GenerationConfig(provider="custom_unused", model_name="injected-local-v1")

    res = generator.generate_branch(
        query="Test question?",
        selection=sample_paired_selection.no_ce_selection,
        config=config,
        branch_id=BranchID.NO_CE,
    )

    assert res.status == "SUCCESS"
    assert "Mock answer" in res.generated_answer
    assert injected_backend.generate_text_call_count == 1
    assert res.model_name == "injected-local-v1"


def test_factory_registration_and_resolution(sample_paired_selection):
    """Verifies registering a custom generator in GeneratorFactory works seamlessly."""
    GeneratorFactory.register_generator("mock_local", MockLocalBackend)
    assert GeneratorFactory.is_registered("mock_local")
    assert "mock_local" in GeneratorFactory.get_supported_providers()

    config = GenerationConfig(provider="mock_local", model_name="mock-llama-3")
    generator = PairedGenerator()

    res = generator.generate_branch(
        query="What is multi-hop reasoning?",
        selection=sample_paired_selection.no_ce_selection,
        config=config,
        branch_id=BranchID.NO_CE,
    )

    assert res.status == "SUCCESS"
    assert res.model_name == "mock-llama-3"
    assert "Mock answer" in res.generated_answer
    assert res.diagnostics.get("provider") == "mock_local"


# ---------------------------------------------------------------------------
# 4. NO ACCIDENTAL GEMINI CLIENT INITIALIZATION FOR OTHER BACKENDS
# ---------------------------------------------------------------------------

def test_no_gemini_client_created_when_other_backend_selected(sample_paired_selection):
    """Guarantees that selecting a custom provider never instantiates or imports Gemini client."""
    GeneratorFactory.register_generator("mock_isolated", MockLocalBackend)
    config = GenerationConfig(provider="mock_isolated", model_name="isolated-model")

    generator = PairedGenerator()

    with patch("src.generation.gemini.GeminiGenerator._get_client") as mock_gemini_client:
        res = generator.generate_branch(
            query="Where is Eiffel tower?",
            selection=sample_paired_selection.no_ce_selection,
            config=config,
            branch_id=BranchID.NO_CE,
        )

        assert res.status == "SUCCESS"
        # Gemini client MUST NOT be called or initialized
        mock_gemini_client.assert_not_called()


def test_no_gemini_client_created_when_fake_generator_is_provided(sample_paired_selection):
    """Guarantees offline fake generator never initializes Gemini or any factory backend."""
    generator = PairedGenerator(fake_generator=lambda prompt, cfg: "Fake answer")
    config = GenerationConfig(provider="gemini", model_name="gemini-3.8-flash")

    with patch("src.generation.gemini.GeminiGenerator._get_client") as mock_gemini_client:
        res = generator.generate_branch(
            query="Test query?",
            selection=sample_paired_selection.no_ce_selection,
            config=config,
            branch_id=BranchID.NO_CE,
        )

        assert res.status == "SUCCESS"
        assert res.generated_answer == "Fake answer"
        mock_gemini_client.assert_not_called()


# ---------------------------------------------------------------------------
# 5. IDENTICAL GENERATION CONFIGURATION ACROSS PAIRED BRANCHES
# ---------------------------------------------------------------------------

def test_identical_generation_config_across_branches_with_decoupled_backend(sample_paired_selection):
    """Verifies that both branches inherit identical config fingerprint and provider identity."""
    injected_backend = MockLocalBackend(model_name="fair-model-8b")
    generator = PairedGenerator(backend_generator=injected_backend)
    config = GenerationConfig(provider="gemini", model_name="fair-model-8b", temperature=0.0)
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=sample_paired_selection,
        query_text="Multi-hop query text",
        gold_answers="Expected gold answer",
    )

    assert record.is_valid_pair is True
    assert record.generation_config_fingerprint_no_ce == config.compute_fingerprint()
    assert record.generation_config_fingerprint_ce == config.compute_fingerprint()
    assert record.no_ce_generation.config_fingerprint == record.ce_generation.config_fingerprint


# ---------------------------------------------------------------------------
# 6. ERROR CLASSIFICATION AND QUOTA SHORT-CIRCUITING
# ---------------------------------------------------------------------------

def test_quota_exhaustion_short_circuits_ce_branch(sample_paired_selection):
    """Verifies that when a backend raises QuotaExhaustedError, CE branch is short-circuited."""
    mock_backend = MagicMock(spec=BaseGenerator)
    mock_backend.generate_text.side_effect = QuotaExhaustedError(
        message="Daily limit reached",
        quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        retry_delay_seconds=14170.0,
    )
    generator = PairedGenerator(backend_generator=mock_backend)
    config = GenerationConfig(model_name="gemini-3.8-flash")
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=sample_paired_selection,
        query_text="Quota test query?",
        gold_answers="Gold answer",
    )

    assert record.is_valid_pair is False
    assert record.status == "QUOTA_EXHAUSTED"
    assert record.no_ce_generation.status == "QUOTA_EXHAUSTED"
    assert record.ce_generation.status == "SKIPPED_DUE_TO_NO_CE_FAILURE"
    # Backend generate_text should only have been called ONCE (No-CE branch), CE was short-circuited
    assert mock_backend.generate_text.call_count == 1


# ---------------------------------------------------------------------------
# 7. CHECKPOINT / RESUMPTION CONFIGURATION & DRIFT DETECTION
# ---------------------------------------------------------------------------

def test_run_configuration_provider_drift_detection(tmp_path: Path):
    """Verifies ResumptionManager rejects configuration drift when provider changes."""
    cfg1 = RunConfiguration(
        run_id="test_run",
        manifest_path="data/pilot/pilot_manifest.json",
        manifest_fingerprint="abc",
        seed=42,
        k=20,
        n=5,
        retriever_name="BM25Retriever",
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_provider="gemini",
        generation_model="gemini-3.8-flash",
        generation_config_fingerprint="fp1",
        created_at="2026-10-14T00:00:00Z",
    )
    mgr1 = ResumptionManager(run_dir=tmp_path, expected_config=cfg1)
    mgr1.validate_or_init_run(allow_resume=False, overwrite=False)

    # Attempt to resume with different provider
    cfg2 = RunConfiguration(
        run_id="test_run",
        manifest_path="data/pilot/pilot_manifest.json",
        manifest_fingerprint="abc",
        seed=42,
        k=20,
        n=5,
        retriever_name="BM25Retriever",
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_provider="ollama",  # Provider changed
        generation_model="gemini-3.8-flash",
        generation_config_fingerprint="fp1",
        created_at="2026-10-14T00:00:00Z",
    )
    mgr2 = ResumptionManager(run_dir=tmp_path, expected_config=cfg2)

    with pytest.raises(ConfigurationMismatchError) as exc_info:
        mgr2.validate_or_init_run(allow_resume=True, overwrite=False)
    assert "Generation provider mismatch" in str(exc_info.value)
    assert "existing='gemini'" in str(exc_info.value)
    assert "current='ollama'" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 8. MODEL-INPUT ANTI-LEAKAGE GUARANTEES
# ---------------------------------------------------------------------------

def test_model_input_anti_leakage_with_decoupled_backend():
    """Verifies prompts generated for decoupled backends contain zero Class B/C sensitive data."""
    cands = [
        Candidate(
            candidate_id="c_0",
            document_id="doc_0",
            chunk_id="ch_0",
            chunk_index=0,
            text="Passage text 0 about multi-hop reasoning.",
            retrieval_rank=1,
            retrieval_score=0.9,
            retriever_name="bm25",
            metadata={"gold_answer": "LEAKED_ANSWER", "is_gold": True, "supporting_fact": True},
        ),
        Candidate(
            candidate_id="c_1",
            document_id="doc_1",
            chunk_id="ch_1",
            chunk_index=0,
            text="Passage text 1 about multi-hop reasoning.",
            retrieval_rank=2,
            retrieval_score=0.8,
            retriever_name="bm25",
        ),
    ]
    pool = CandidatePool(
        pool_id="pool_leakage_test",
        query_id="q_leakage_test",
        query_text="Clean user question?",
        retriever_name="bm25",
        candidates=tuple(cands),
        requested_k=2,
        achieved_k=2,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )
    reranker = CrossEncoderReranker(scorer=lambda pairs: [0.9, 0.8])
    selection = run_paired_selection(pool=pool, n_budget=1, reranker=reranker).no_ce_selection
    config = GenerationConfig(provider="mock_local", model_name="mock-model")

    prompt = build_generation_prompt(query="Clean user question?", selection=selection, config=config)

    assert "LEAKED_ANSWER" not in prompt
    assert "is_gold" not in prompt
    assert "supporting_fact" not in prompt
    assert "Passage text 0" in prompt


# ---------------------------------------------------------------------------
# 9. FAILED GENERATION INVALIDATES PAIRED RESULT
# ---------------------------------------------------------------------------

def test_backend_failure_invalidates_paired_result(sample_paired_selection):
    """Verifies that an error in backend generation marks is_valid_pair=False."""
    mock_backend = MagicMock(spec=BaseGenerator)
    mock_backend.generate_text.side_effect = RuntimeError("GPU Out of Memory")
    generator = PairedGenerator(backend_generator=mock_backend)
    config = GenerationConfig(model_name="mock-model")
    evaluator = PairedEvaluator(generator=generator, generation_config=config)

    record = evaluator.evaluate_paired_query(
        paired_selection=sample_paired_selection,
        query_text="Memory test query?",
        gold_answers="Gold answer",
    )

    assert record.is_valid_pair is False
    assert record.status == "GENERATION_ERROR"
    assert "GPU Out of Memory" in (record.failure_reason or "")
    assert record.no_ce_em is None
    assert record.ce_em is None
    assert record.delta_em is None
    assert record.delta_f1 is None


# ---------------------------------------------------------------------------
# 10. BACKWARD COMPATIBILITY
# ---------------------------------------------------------------------------

def test_backward_compatibility_with_default_gemini():
    """Verifies default GenerationConfig keeps provider='gemini' and expected model."""
    cfg = GenerationConfig()
    assert cfg.provider == "gemini"
    assert cfg.model_name == "gemini-3.8-flash"
    assert cfg.temperature == 0.0
    assert cfg.max_tokens == 256
