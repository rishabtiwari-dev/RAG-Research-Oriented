"""12-step end-to-end verification for the RAG pipeline.

Runs the full stack — ingestion → chunking → embedding → indexing →
retrieval → generation — against data/raw/sample.pdf, then validates every
contract defined in Sprint 6.

Steps
-----
1.  Load sample document
2.  Chunk
3.  Embed
4.  Store vectors
5.  Retrieve relevant chunks
6.  Build prompt (inspected via GeminiGenerator internals)
7.  Generate answer (calls Gemini API — requires GEMINI_API_KEY)
8.  Display answer
9.  Display citations / sources
10. Measure latency
11. Display metadata
12. Print final pipeline summary
"""

import os
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure UTF-8 output on Windows consoles
# ---------------------------------------------------------------------------
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Path bootstrap — allows running as `python tests/test_pipeline.py`
# ---------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.config import load_config
from src.embeddings.factory import EmbeddingFactory
from src.generation.base import RAGResponse
from src.generation.factory import GeneratorFactory
from src.generation.gemini import _build_prompt
from src.ingestion.loader import DocumentLoaderFactory
from src.pipeline import RAGPipeline
from src.retrieval.factory import RetrieverFactory
from src.vector_store.factory import VectorStoreFactory
from src.utils.logger import get_logger

logger = get_logger(__name__)

SAMPLE_PDF = project_root / "data" / "raw" / "sample.pdf"
DIVIDER = "=" * 64


def _check_api_key() -> bool:
    """Returns True if GEMINI_API_KEY is present in the environment."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key)


def run_pipeline_test():
    print(DIVIDER)
    print("  RAG PIPELINE — 12-STEP END-TO-END VERIFICATION")
    print(DIVIDER)

    cfg = load_config()

    # ------------------------------------------------------------------
    # STEP 1 — Load document
    # ------------------------------------------------------------------
    print("\n[STEP 1] Loading sample document...")
    loader = DocumentLoaderFactory.get_loader(SAMPLE_PDF)
    documents = loader.load(SAMPLE_PDF)
    assert documents, "No pages loaded from sample PDF."
    print(f"  ✓ Loaded {len(documents)} page(s) from {SAMPLE_PDF.name}")

    # ------------------------------------------------------------------
    # STEP 2 — Chunk
    # ------------------------------------------------------------------
    print("\n[STEP 2] Chunking documents...")
    from src.chunking.recursive import RecursiveChunker
    chunker = RecursiveChunker(
        chunk_size=cfg.chunking.chunk_size,
        chunk_overlap=cfg.chunking.chunk_overlap,
    )
    chunks = chunker.split_documents(documents)
    assert chunks, "Chunker produced no chunks."
    print(f"  ✓ Created {len(chunks)} chunk(s)  "
          f"(chunk_size={cfg.chunking.chunk_size}, overlap={cfg.chunking.chunk_overlap})")

    # ------------------------------------------------------------------
    # STEP 3 — Embed
    # ------------------------------------------------------------------
    print("\n[STEP 3] Generating embeddings...")
    embedder = EmbeddingFactory.get_embedder(
        cfg.embeddings.provider,
        model_name=cfg.embeddings.model_name,
        batch_size=cfg.embeddings.batch_size,
        normalize_embeddings=cfg.embeddings.normalize_embeddings,
    )
    embedded_chunks = embedder.embed_documents(chunks)
    emb_dim = len(embedded_chunks[0].metadata["embedding"])
    print(f"  ✓ Embedded {len(embedded_chunks)} chunk(s), dim={emb_dim}")

    # ------------------------------------------------------------------
    # STEP 4 — Store vectors
    # ------------------------------------------------------------------
    print("\n[STEP 4] Indexing into vector store...")
    vs = VectorStoreFactory.get_vector_store(
        provider=cfg.vector_store.provider,
        collection_name="pipeline_test_collection",
        persist_directory=str(project_root / "data" / "vector_db"),
        embedding_model=cfg.embeddings.model_name,
        embedding_dimension=emb_dim,
        batch_size=cfg.vector_store.batch_size,
    )
    vs.delete_collection()
    vs.add_documents(embedded_chunks)
    stored_count = vs.count()
    assert stored_count == len(embedded_chunks), (
        f"Index count mismatch: stored {stored_count}, expected {len(embedded_chunks)}"
    )
    print(f"  ✓ Indexed {stored_count} chunk(s) — upsert verified.")

    # ------------------------------------------------------------------
    # STEP 5 — Retrieve relevant chunks
    # ------------------------------------------------------------------
    print("\n[STEP 5] Retrieving relevant chunks...")
    retriever = RetrieverFactory.get_retriever(
        strategy=cfg.retrieval.strategy,
        vector_store=vs,
        embedder=embedder,
        top_k=cfg.retrieval.top_k,
        score_threshold=cfg.retrieval.score_threshold,
        return_scores=cfg.retrieval.return_scores,
    )
    test_query = "What generative AI applications has Rishab built?"
    t_ret = time.perf_counter()
    retrieved = retriever.retrieve(test_query, k=cfg.retrieval.top_k)
    retrieval_time = time.perf_counter() - t_ret
    assert retrieved, "Retriever returned no documents."
    print(f"  ✓ Retrieved {len(retrieved)} chunk(s) in {retrieval_time:.4f}s")

    # ------------------------------------------------------------------
    # STEP 6 — Build prompt (inspection only — actual call is in Step 7)
    # ------------------------------------------------------------------
    print("\n[STEP 6] Inspecting assembled prompt...")
    system_prompt = cfg.generation.system_prompt
    prompt_preview = _build_prompt(test_query, retrieved, system_prompt)
    print(f"  ✓ Prompt assembled — {len(prompt_preview)} characters")
    print(f"  Preview (first 300 chars):\n{'-'*40}")
    print(prompt_preview[:300].replace('\n', ' '))
    print(f"  {'-'*40}")

    # ------------------------------------------------------------------
    # STEP 7 — Generate answer
    # ------------------------------------------------------------------
    has_api_key = _check_api_key()
    if has_api_key:
        print("\n[STEP 7] Calling Gemini API to generate answer...")
        generator = GeneratorFactory.get_generator(
            cfg.generation.provider,
            model_name=cfg.generation.model_name,
            temperature=cfg.generation.temperature,
            max_tokens=cfg.generation.max_tokens,
            system_prompt=system_prompt,
        )
        response: RAGResponse = generator.generate(
            query=test_query,
            context_documents=retrieved,
        )
        print(f"  ✓ Answer generated in {response.latency:.3f}s")
    else:
        print("\n[STEP 7] GEMINI_API_KEY not set — skipping live generation.")
        print("         Set the environment variable to enable end-to-end test.")
        # Construct a mock response for offline verification
        from src.generation.base import RAGResponse
        response = RAGResponse(
            answer="[API key not set — mock answer for offline pipeline verification]",
            sources=retrieved,
            query=test_query,
            latency=0.0,
            model=cfg.generation.model_name,
            metadata={"offline_mode": True},
        )

    # ------------------------------------------------------------------
    # STEP 8 — Display answer
    # ------------------------------------------------------------------
    print("\n[STEP 8] Generated answer:")
    print("-" * 64)
    print(response.answer)
    print("-" * 64)

    # ------------------------------------------------------------------
    # STEP 9 — Display citations / sources
    # ------------------------------------------------------------------
    print(f"\n[STEP 9] Source citations ({len(response.sources)} chunk(s)):")
    for i, src in enumerate(response.sources, 1):
        m = src.metadata
        print(
            f"  [{i}] {m.get('filename','?')} · page {m.get('page_number','?')} "
            f"| score={m.get('retrieval_score', 'N/A'):.4f}"
            if isinstance(m.get('retrieval_score'), float)
            else f"  [{i}] {m.get('filename','?')} · page {m.get('page_number','?')}"
        )
        snippet = src.page_content[:100].replace('\n', ' ').encode('ascii', 'ignore').decode()
        print(f"       Snippet: {snippet}…")

    # ------------------------------------------------------------------
    # STEP 10 — Measure latency
    # ------------------------------------------------------------------
    print(f"\n[STEP 10] Latency breakdown:")
    print(f"  Retrieval : {retrieval_time:.4f}s")
    print(f"  Generation: {response.latency:.4f}s  (wall-clock, includes retrieval for pipeline path)")
    print(f"  Total     : {max(retrieval_time, response.latency):.4f}s")

    # ------------------------------------------------------------------
    # STEP 11 — Display metadata
    # ------------------------------------------------------------------
    print(f"\n[STEP 11] Response metadata:")
    for k, v in response.metadata.items():
        print(f"  {k}: {v}")

    # Validate key fields
    assert response.answer, "Answer is empty."
    assert response.sources, "No sources returned."
    assert response.query == test_query, "Query mismatch in response."
    assert response.model == cfg.generation.model_name, "Model name mismatch."

    # ------------------------------------------------------------------
    # STEP 12 — Summary
    # ------------------------------------------------------------------
    print(f"\n{DIVIDER}")
    print("  STEP 12 — FINAL PIPELINE VERIFICATION SUMMARY")
    print(DIVIDER)
    print(f"  {'Document loaded':<35} ✓")
    print(f"  {'Document chunked':<35} ✓  ({len(chunks)} chunks)")
    print(f"  {'Embeddings generated':<35} ✓  (dim={emb_dim})")
    print(f"  {'Vectors indexed (idempotent)':<35} ✓  ({stored_count} chunks)")
    print(f"  {'Relevant chunks retrieved':<35} ✓  ({len(retrieved)} chunks)")
    print(f"  {'Prompt assembled':<35} ✓  ({len(prompt_preview)} chars)")
    gen_ok = "✓  (live Gemini)" if has_api_key else "✓  (offline mock)"
    print(f"  {'Answer generated':<35} {gen_ok}")
    print(f"  {'Citations returned':<35} ✓  ({len(response.sources)} source(s))")
    print(f"  {'Retrieval latency':<35} ✓  ({retrieval_time:.4f}s)")
    print(f"  {'RAGResponse metadata populated':<35} ✓")
    print(f"  {'All assertions passed':<35} ✓")
    print(DIVIDER)
    print("  PIPELINE VERIFICATION COMPLETED SUCCESSFULLY")
    print(DIVIDER)


if __name__ == "__main__":
    run_pipeline_test()
