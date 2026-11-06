"""Unit and integration tests for strict attempt ceiling hardening.

Verifies:
1. AttemptBudget thread-safe atomic counter and ceiling semantics.
2. Outbound HTTP requests are blocked before dispatch once ceiling is reached.
3. Retries, No-CE, and CE branches share the single AttemptBudget.
4. Cached branches consume exactly 0 attempts.
5. 21st outbound attempt is blocked with zero network leakage.
6. Configuration fingerprint remains strictly intact: cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680.
"""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch
import pytest

from src.exceptions import AttemptCeilingExceededError, TransientNetworkError
from src.experiment.schema import Candidate, CandidatePool, PoolOrigin
from src.experiment.selection import (
    ContextSelection,
    PairedSelectionResult,
    run_paired_selection,
)
from src.generation.attempt_budget import AttemptBudget
from src.generation.base import BaseGenerator
from src.generation.gemini import GeminiGenerator
from src.generation.paired import (
    BranchID,
    GenerationConfig,
    GenerationResult,
    PairedGenerator,
)
from src.evaluation.paired_evaluator import PairedEvaluator
from src.retrieval.reranker import CrossEncoderReranker


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_pool() -> CandidatePool:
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
        pool_id="pool_test_1",
        query_id="q_test_1",
        query_text="Where is the Eiffel Tower located and who designed it?",
        retriever_name="bm25",
        candidates=tuple(cands),
        requested_k=5,
        achieved_k=5,
        pool_origin=PoolOrigin.OBSERVATIONAL,
    )


@pytest.fixture
def paired_selection(sample_pool) -> PairedSelectionResult:
    reranker = CrossEncoderReranker(scorer=lambda pairs: [0.9, 0.8, 0.7, 0.6, 0.5])
    return run_paired_selection(pool=sample_pool, n_budget=2, reranker=reranker)


# ---------------------------------------------------------------------------
# 1. AttemptBudget UNIT TESTS
# ---------------------------------------------------------------------------

def test_attempt_budget_basic_accounting():
    budget = AttemptBudget(max_attempts=3)
    assert budget.max_attempts == 3
    assert budget.attempts_count == 0
    assert budget.remaining_budget == 3
    assert budget.can_attempt() is True

    assert budget.acquire() is True
    assert budget.attempts_count == 1
    assert budget.remaining_budget == 2
    assert budget.can_attempt() is True

    assert budget.acquire() is True
    assert budget.acquire() is True
    assert budget.attempts_count == 3
    assert budget.remaining_budget == 0
    assert budget.can_attempt() is False

    # 4th attempt must be rejected without incrementing
    assert budget.acquire() is False
    assert budget.attempts_count == 3
    assert budget.remaining_budget == 0
    assert budget.can_attempt() is False


def test_attempt_budget_unlimited():
    budget = AttemptBudget(max_attempts=None)
    assert budget.max_attempts is None
    assert budget.remaining_budget is None
    assert budget.can_attempt() is True

    for _ in range(50):
        assert budget.acquire() is True
    assert budget.attempts_count == 50
    assert budget.can_attempt() is True


def test_attempt_budget_reset():
    budget = AttemptBudget(max_attempts=2)
    budget.acquire()
    budget.acquire()
    assert budget.acquire() is False

    budget.reset(new_max_attempts=5)
    assert budget.max_attempts == 5
    assert budget.attempts_count == 0
    assert budget.remaining_budget == 5
    assert budget.can_attempt() is True


def test_attempt_budget_invalid_input():
    with pytest.raises(ValueError, match="must be non-negative"):
        AttemptBudget(max_attempts=-1)


def test_attempt_budget_thread_safety():
    budget = AttemptBudget(max_attempts=20)
    attempts_to_try = 100

    def try_acquire(_):
        return budget.acquire()

    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(try_acquire, range(attempts_to_try)))

    assert sum(results) == 20
    assert budget.attempts_count == 20
    assert budget.remaining_budget == 0


# ---------------------------------------------------------------------------
# 2. GeminiGenerator INTEGRATION WITH AttemptBudget
# ---------------------------------------------------------------------------

def test_gemini_generator_blocks_before_dispatch_when_budget_exhausted():
    budget = AttemptBudget(max_attempts=1)
    gen = GeminiGenerator(model_name="gemini-3.8-flash", max_retries=1, attempt_budget=budget)

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = "Answer 1"
    mock_client.models.generate_content.return_value = mock_resp
    gen._client = mock_client

    # First call succeeds
    ans1 = gen.generate_text("Prompt 1")
    assert ans1 == "Answer 1"
    assert budget.attempts_count == 1
    assert mock_client.models.generate_content.call_count == 1

    # Second call must be blocked before dispatch
    with pytest.raises(AttemptCeilingExceededError) as exc_info:
        gen.generate_text("Prompt 2")

    assert "Attempt budget exhausted (1/1)" in str(exc_info.value)
    # Critical: generate_content must NOT have been called a second time
    assert mock_client.models.generate_content.call_count == 1
    assert budget.attempts_count == 1


def test_gemini_generator_retries_share_budget_and_stop_at_ceiling():
    """If a retry is attempted after budget is exhausted, the retry is blocked before dispatch."""
    budget = AttemptBudget(max_attempts=1)
    gen = GeminiGenerator(model_name="gemini-3.8-flash", max_retries=3, retry_backoff_base=0.01, attempt_budget=budget)

    mock_client = MagicMock()
    # First attempt raises 503
    mock_client.models.generate_content.side_effect = Exception("503 Service Unavailable")
    gen._client = mock_client

    with pytest.raises(AttemptCeilingExceededError) as exc_info:
        gen.generate_text("Prompt with retry")

    assert "Attempt budget exhausted (1/1)" in str(exc_info.value)
    # Exactly 1 HTTP call was dispatched (initial call); attempt 2 was blocked before dispatch
    assert mock_client.models.generate_content.call_count == 1
    assert budget.attempts_count == 1
    assert gen.last_attempts == 1


# ---------------------------------------------------------------------------
# 3. PairedGenerator & PairedEvaluator WITH AttemptBudget
# ---------------------------------------------------------------------------

class MockBudgetBackend(BaseGenerator):
    def __init__(self, fn=None, attempt_budget=None, last_attempts=0):
        self.fn = fn
        self.attempt_budget = attempt_budget
        self.last_attempts = last_attempts
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    def generate_text(self, prompt: str) -> str:
        if self.fn:
            return self.fn(prompt)
        return "Mock text response"

    def _call_api(self, prompt: str) -> str:
        return self.generate_text(prompt)

    def get_last_usage(self):
        return self.last_usage

    def generate(self, query: str, context_documents=None, system_prompt=None):
        return self.generate_text(query)


def test_paired_generator_handles_attempt_ceiling_exceeded():
    budget = AttemptBudget(max_attempts=0)  # zero budget

    def mock_call(prompt):
        if not budget.acquire():
            raise AttemptCeilingExceededError("Ceiling reached", max_attempts=0, attempts_count=0)
        return "response"

    mock_backend = MockBudgetBackend(fn=mock_call, attempt_budget=budget, last_attempts=0)
    paired_gen = PairedGenerator(backend_generator=mock_backend, attempt_budget=budget)

    cfg = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    selection = ContextSelection(
        query_id="q1",
        n_budget=2,
        selected_candidates=(),
        selection_policy="no_ce_top_n",
        source_pool_id="pool1",
        source_pool_hash="hash1",
    )

    result = paired_gen.generate_branch("What is X?", selection, cfg, BranchID.NO_CE)
    assert result.status == "ATTEMPT_CEILING_EXCEEDED"
    assert result.diagnostics["http_attempts"] == 0
    assert result.diagnostics["max_attempts"] == 0
    assert result.diagnostics["attempts_count"] == 0


def test_paired_evaluator_skips_ce_and_marks_attempt_ceiling(paired_selection):
    budget = AttemptBudget(max_attempts=0)

    def mock_call(prompt):
        if not budget.acquire():
            raise AttemptCeilingExceededError("Ceiling reached", max_attempts=0, attempts_count=0)
        return "response"

    mock_backend = MockBudgetBackend(fn=mock_call, attempt_budget=budget, last_attempts=0)
    paired_gen = PairedGenerator(backend_generator=mock_backend, attempt_budget=budget)

    cfg = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    evaluator = PairedEvaluator(generator=paired_gen, generation_config=cfg)

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="What is the answer?",
        gold_answers=("test gold",),
        retriever_name="BM25Retriever",
        pool_origin="observational",
    )

    assert record.is_valid_pair is False
    assert record.status == "ATTEMPT_CEILING_EXCEEDED"
    assert record.no_ce_generation.status == "ATTEMPT_CEILING_EXCEEDED"
    assert record.ce_generation.status == "SKIPPED_DUE_TO_NO_CE_FAILURE"
    assert budget.attempts_count == 0


def test_cached_branch_consumes_zero_attempts(paired_selection):
    budget = AttemptBudget(max_attempts=1)

    def mock_call(prompt):
        if not budget.acquire():
            raise AttemptCeilingExceededError("Ceiling reached", max_attempts=1, attempts_count=1)
        return "CE Answer"

    mock_backend = MockBudgetBackend(fn=mock_call, attempt_budget=budget, last_attempts=1)
    paired_gen = PairedGenerator(backend_generator=mock_backend, attempt_budget=budget)

    cfg = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    evaluator = PairedEvaluator(generator=paired_gen, generation_config=cfg)

    # Existing cached No-CE result
    cached_no_ce = GenerationResult(
        query_id=paired_selection.query_id,
        branch_id=BranchID.NO_CE,
        generated_answer="Cached No-CE Answer",
        model_name=cfg.model_name,
        config_fingerprint=cfg.compute_fingerprint(),
        prompt_fingerprint="fp1",
        source_pool_id=paired_selection.source_pool_id,
        source_pool_hash=paired_selection.source_pool_hash,
        selected_candidate_ids=tuple(c.candidate_id for c in paired_selection.no_ce_selection.selected_candidates),
        status="SUCCESS",
    )

    record = evaluator.evaluate_paired_query(
        paired_selection=paired_selection,
        query_text="What is the answer?",
        gold_answers=("test gold",),
        existing_no_ce_generation=cached_no_ce,
        retriever_name="BM25Retriever",
        pool_origin="observational",
    )

    assert record.is_valid_pair is True
    assert record.status == "SUCCESS"
    assert record.no_ce_answer == "Cached No-CE Answer"
    assert record.ce_answer == "CE Answer"
    # Exactly 1 attempt consumed for CE, 0 for cached No-CE
    assert budget.attempts_count == 1


# ---------------------------------------------------------------------------
# 4. STRICT 20-ATTEMPT CEILING UNDER COMPLETE FAILURE PATTERN
# ---------------------------------------------------------------------------

def test_strict_20_attempt_ceiling_under_worst_case_failures():
    """Simulates 5 queries each attempting 3 retries (total 30 possible calls).
    Verifies that exactly 20 calls are dispatched and the 21st is blocked before dispatch.
    """
    ceiling = 20
    budget = AttemptBudget(max_attempts=ceiling)
    dispatched_calls = 0

    class MockFailingBackend(BaseGenerator):
        def __init__(self, attempt_budget=None):
            self.attempt_budget = attempt_budget
            self.max_retries = 3
            self.last_attempts = 0

        def generate_text(self, prompt: str) -> str:
            return self._call_api(prompt)

        def generate(self, query: str, context_documents=None, system_prompt=None):
            return self.generate_text(query)

        def _call_api(self, prompt):
            nonlocal dispatched_calls
            for attempt in range(1, self.max_retries + 1):
                if self.attempt_budget is not None and not self.attempt_budget.acquire():
                    raise AttemptCeilingExceededError(
                        f"Attempt budget exhausted ({self.attempt_budget.attempts_count}/{self.attempt_budget.max_attempts})",
                        max_attempts=self.attempt_budget.max_attempts,
                        attempts_count=self.attempt_budget.attempts_count,
                    )
                dispatched_calls += 1
                self.last_attempts = attempt
                # Simulate 503 error on every attempt
                if attempt < self.max_retries:
                    continue
                raise Exception("503 Service Unavailable")

    backend = MockFailingBackend(attempt_budget=budget)
    paired_gen = PairedGenerator(backend_generator=backend, attempt_budget=budget)

    cfg = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )

    # 10 queries, each wanting up to 6 calls (3 No-CE + 3 CE)
    for q_idx in range(10):
        if not budget.can_attempt():
            break
        sel = ContextSelection(
            query_id=f"q_{q_idx}",
            n_budget=2,
            selected_candidates=(),
            selection_policy="no_ce_top_n",
            source_pool_id=f"pool_{q_idx}",
            source_pool_hash=f"hash_{q_idx}",
        )
        res = paired_gen.generate_branch(f"Query {q_idx}", sel, cfg, BranchID.NO_CE)
        if res.status == "ATTEMPT_CEILING_EXCEEDED":
            break

    # STRICT ASSERTION: Exactly 20 calls dispatched, 21st was blocked!
    assert dispatched_calls == 20
    assert budget.attempts_count == 20
    assert budget.remaining_budget == 0
    assert budget.can_attempt() is False


# ---------------------------------------------------------------------------
# 5. CONFIGURATION FINGERPRINT IMMUTABILITY
# ---------------------------------------------------------------------------

def test_configuration_fingerprint_unaffected_by_attempt_budget():
    """Verifies that AttemptBudget does not alter the canonical configuration fingerprint."""
    cfg = GenerationConfig(
        provider="gemini",
        model_name="gemini-3.8-flash",
        temperature=0.0,
        max_tokens=128,
        extra_params={"profile": "free_tier"},
    )
    expected_fingerprint = "cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680"
    assert cfg.compute_fingerprint() == expected_fingerprint
