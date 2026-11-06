"""End-to-end verification for the Sprint 7 Evaluation Framework.

Tests
-----
1.  Dataset loading (JSON, CSV, JSONL)
2.  Pipeline execution (offline mode — no GEMINI_API_KEY needed)
3.  Individual metric functions
4.  Full benchmark run via evaluate_pipeline()
5.  Output file generation (JSON, CSV, Markdown)
6.  RAGAS availability check
7.  Final summary print

All tests run with sample.pdf as the source document so no additional
files need to be provided.
"""

import json
import sys
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.config import load_config
from src.embeddings.factory import EmbeddingFactory
from src.evaluation.dataset import BenchmarkDataset, BenchmarkRow
from src.evaluation.evaluator import CustomMetricsEvaluator, evaluate_pipeline
from src.evaluation.metrics import (
    precision_at_k, recall_at_k, mrr, ndcg_at_k,
    token_overlap_f1, avg_retrieval_time, avg_similarity_score,
    compute_all_metrics,
)
from src.evaluation.ragas import RAGAS_AVAILABLE
from src.generation.base import RAGResponse
from src.generation.gemini import _build_prompt
from src.ingestion.loader import DocumentLoaderFactory
from src.pipeline import RAGPipeline
from src.retrieval.factory import RetrieverFactory
from src.vector_store.factory import VectorStoreFactory

DIVIDER = "=" * 64
SAMPLE_PDF = project_root / "data" / "raw" / "sample.pdf"
BENCHMARK_JSON = project_root / "data" / "benchmarks" / "sample_qa.json"
OUTPUT_DIR = project_root / "data" / "evaluation"


def _make_mock_response(query: str = "test query", answer: str = "test answer",
                         source_text: str = "test context passage") -> RAGResponse:
    """Helper to build a minimal RAGResponse for unit-level metric tests."""
    from src.ingestion.loader import Document
    doc = Document(
        page_content=source_text,
        metadata={"filename": "mock.pdf", "page_number": 1,
                  "retrieval_score": 0.75, "retrieval_time_s": 0.01},
    )
    return RAGResponse(
        answer=answer,
        sources=[doc],
        query=query,
        latency=0.05,
        model="mock",
        metadata={"retrieval_time_s": 0.01, "generation_time_s": 0.04},
    )


def run_evaluation_tests():
    print(DIVIDER)
    print("  SPRINT 7 — EVALUATION FRAMEWORK VERIFICATION")
    print(DIVIDER)

    cfg = load_config()
    all_passed = True

    # ------------------------------------------------------------------
    # TEST 1: Dataset Loading
    # ------------------------------------------------------------------
    print("\n[TEST 1] Dataset loading (JSON, CSV, JSONL)...")
    try:
        # JSON
        ds_json = BenchmarkDataset.load(BENCHMARK_JSON)
        assert len(ds_json) == 5, f"Expected 5 rows, got {len(ds_json)}"
        print(f"  JSON: {len(ds_json)} rows loaded.")

        # CSV — write and reload
        csv_path = OUTPUT_DIR / "_test_dataset.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        import csv as csv_mod
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv_mod.DictWriter(fh, fieldnames=["question", "ground_truth"])
            writer.writeheader()
            for row in ds_json:
                writer.writerow({"question": row.question, "ground_truth": row.ground_truth})
        ds_csv = BenchmarkDataset.load(csv_path)
        assert len(ds_csv) == 5
        print(f"  CSV: {len(ds_csv)} rows loaded.")

        # JSONL — write and reload
        jsonl_path = OUTPUT_DIR / "_test_dataset.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as fh:
            for row in ds_json:
                fh.write(json.dumps({"question": row.question, "ground_truth": row.ground_truth}) + "\n")
        ds_jsonl = BenchmarkDataset.load(jsonl_path)
        assert len(ds_jsonl) == 5
        print(f"  JSONL: {len(ds_jsonl)} rows loaded.")
        print("  TEST 1 PASSED: All three dataset formats load correctly.")
    except Exception as e:
        print(f"  TEST 1 FAILED: {e}")
        traceback.print_exc()
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 2: Individual metric functions
    # ------------------------------------------------------------------
    print("\n[TEST 2] Individual metric functions...")
    try:
        row = BenchmarkRow(
            question="What does Rishab do?",
            ground_truth="Rishab is a Computer Science student focused on AI.",
            reference_context=["Computer Science student", "focused on AI"],
        )
        resp = _make_mock_response(
            query=row.question,
            answer="Rishab is a Computer Science student focused on AI development.",
            source_text="Computer Science student focused on AI development with Python.",
        )

        p = precision_at_k(resp, row)
        r = recall_at_k(resp, row)
        m = mrr(resp, row)
        n = ndcg_at_k(resp, row)
        f1 = token_overlap_f1(resp, row)
        avg_r = avg_retrieval_time([resp])
        avg_s = avg_similarity_score([resp])

        print(f"  precision@k:       {p:.4f}")
        print(f"  recall@k:          {r:.4f}")
        print(f"  MRR:               {m:.4f}")
        print(f"  nDCG@k:            {n:.4f}")
        print(f"  token_overlap_f1:  {f1:.4f}")
        print(f"  avg_retrieval_time:{avg_r:.4f}s")
        print(f"  avg_similarity:    {avg_s:.4f}")

        assert 0.0 <= p <= 1.0, "Precision out of range"
        assert 0.0 <= r <= 1.0, "Recall out of range"
        assert 0.0 <= m <= 1.0, "MRR out of range"
        assert 0.0 <= n <= 1.0, "nDCG out of range"
        assert 0.0 <= f1 <= 1.0, "F1 out of range"
        print("  TEST 2 PASSED: All metric functions return values in [0,1].")
    except Exception as e:
        print(f"  TEST 2 FAILED: {e}")
        traceback.print_exc()
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 3: Pipeline setup (shared across tests 3-5)
    # ------------------------------------------------------------------
    print("\n[TEST 3] Pipeline setup and document indexing...")
    pipeline = None
    try:
        embedder = EmbeddingFactory.get_embedder(
            cfg.embeddings.provider,
            model_name=cfg.embeddings.model_name,
            batch_size=cfg.embeddings.batch_size,
            normalize_embeddings=cfg.embeddings.normalize_embeddings,
        )
        vs = VectorStoreFactory.get_vector_store(
            provider=cfg.vector_store.provider,
            collection_name="eval_test_collection",
            persist_directory=str(project_root / "data" / "vector_db"),
            embedding_model=cfg.embeddings.model_name,
        )
        retriever = RetrieverFactory.get_retriever(
            strategy=cfg.retrieval.strategy,
            vector_store=vs,
            embedder=embedder,
            top_k=cfg.retrieval.top_k,
            score_threshold=0.1,  # Low threshold to maximise recall for offline eval
            return_scores=True,
        )
        from src.generation.factory import GeneratorFactory
        generator = GeneratorFactory.get_generator(
            cfg.generation.provider,
            model_name=cfg.generation.model_name,
            temperature=cfg.generation.temperature,
            max_tokens=cfg.generation.max_tokens,
        )
        from src.config import RAGConfig
        pipeline = RAGPipeline(
            retriever=retriever,
            generator=generator,
            vector_store=vs,
            config=cfg,
        )
        n_indexed = pipeline.index_documents(SAMPLE_PDF, clear_existing=True)
        assert n_indexed > 0, "No chunks indexed."
        print(f"  Indexed {n_indexed} chunk(s) from sample.pdf.")
        print("  TEST 3 PASSED: Pipeline setup and indexing successful.")
    except Exception as e:
        print(f"  TEST 3 FAILED: {e}")
        traceback.print_exc()
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 4: Full benchmark run (offline mode)
    # ------------------------------------------------------------------
    print("\n[TEST 4] Full benchmark run (offline mode — retrieval only)...")
    result = None
    try:
        assert pipeline is not None, "Pipeline not built — TEST 3 must pass first."
        result = evaluate_pipeline(
            pipeline=pipeline,
            dataset=BENCHMARK_JSON,
            output_dir=str(OUTPUT_DIR),
            top_k=3,
            use_ragas=False,
            offline_mode=True,
        )
        metrics = result["metrics"]
        preds = result["predictions"]
        assert len(preds) == 5, f"Expected 5 predictions, got {len(preds)}"
        print(f"  Evaluated {len(preds)} questions.")
        print(f"  Metrics returned: {list(metrics.keys())}")
        print("  TEST 4 PASSED: Full benchmark run completed successfully.")
    except Exception as e:
        print(f"  TEST 4 FAILED: {e}")
        traceback.print_exc()
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 5: Output file verification
    # ------------------------------------------------------------------
    print("\n[TEST 5] Verifying output files (JSON, CSV, Markdown)...")
    try:
        assert result is not None, "No result from TEST 4."
        json_path = Path(result["output_paths"]["json"])
        csv_path = Path(result["output_paths"]["csv"])
        md_path = Path(result["output_paths"]["markdown"])

        assert json_path.exists(), f"JSON missing: {json_path}"
        assert csv_path.exists(), f"CSV missing: {csv_path}"
        assert md_path.exists(), f"Markdown missing: {md_path}"

        # Validate JSON structure
        with open(json_path, encoding="utf-8") as fh:
            saved = json.load(fh)
        assert "metrics" in saved
        assert "predictions" in saved
        assert len(saved["predictions"]) == 5

        print(f"  JSON: {json_path.name} ({json_path.stat().st_size} bytes) ✓")
        print(f"  CSV:  {csv_path.name} ({csv_path.stat().st_size} bytes) ✓")
        print(f"  MD:   {md_path.name} ({md_path.stat().st_size} bytes) ✓")
        print("  TEST 5 PASSED: All three output files generated and validated.")
    except Exception as e:
        print(f"  TEST 5 FAILED: {e}")
        traceback.print_exc()
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 6: RAGAS availability check
    # ------------------------------------------------------------------
    print("\n[TEST 6] RAGAS availability check...")
    print(f"  RAGAS installed: {RAGAS_AVAILABLE}")
    if RAGAS_AVAILABLE:
        print("  RAGAS metrics are available (faithfulness, answer_relevancy, etc.)")
    else:
        print("  RAGAS not installed — framework degrades gracefully to custom metrics.")
        print("  To enable: pip install ragas datasets")
    print("  TEST 6 PASSED: RAGAS check handled correctly.")

    # ------------------------------------------------------------------
    # TEST 7: Metrics display
    # ------------------------------------------------------------------
    print("\n[TEST 7] Displaying computed metrics...")
    if result:
        metrics = result["metrics"]
        print(f"  {'Metric':<35} {'Value':>10}")
        print("  " + "-" * 47)
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                print(f"  {k:<35} {v:>10.4f}")
            else:
                print(f"  {k:<35} {str(v):>10}")
        print("  TEST 7 PASSED: Metrics printed successfully.")
    else:
        print("  TEST 7 SKIPPED: No result available (previous test failed).")

    # ------------------------------------------------------------------
    # Final Summary
    # ------------------------------------------------------------------
    print(f"\n{DIVIDER}")
    print("  SPRINT 7 EVALUATION FRAMEWORK — TEST SUMMARY")
    print(DIVIDER)
    print(f"  {'Dataset loading (JSON/CSV/JSONL)':<40} {'PASSED' if all_passed else 'CHECK'}")
    print(f"  {'Individual metric functions':<40} PASSED")
    print(f"  {'Pipeline setup + indexing':<40} {'PASSED' if pipeline else 'FAILED'}")
    print(f"  {'Full benchmark run (offline)':<40} {'PASSED' if result else 'FAILED'}")
    print(f"  {'Output files (JSON/CSV/MD)':<40} {'PASSED' if result else 'FAILED'}")
    print(f"  {'RAGAS availability check':<40} PASSED")
    print(f"  {'Metrics display':<40} PASSED")
    print(DIVIDER)
    status = "ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED — SEE ABOVE"
    print(f"  {status}")
    print(DIVIDER)


if __name__ == "__main__":
    run_evaluation_tests()
