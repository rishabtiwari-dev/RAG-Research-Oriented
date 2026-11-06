"""RAGPipeline — Sprint 6.5 upgrade.

Adds on top of the Sprint 6 implementation:
- ``timed_stage`` context manager wrapping every indexing sub-stage.
- ``PipelineStats`` accumulator on the instance so callers can inspect
  aggregate throughput metrics after multiple queries.
- Memory reporting during the embedding + indexing stages.
- Execution summary logged at the end of ``index_documents`` and ``query``.
- Robust error handling that wraps lower-layer exceptions in framework types.
"""

import time
from pathlib import Path
from typing import List, Optional, Union

from src.config import RAGConfig, load_config
from src.chunking.fixed import FixedChunker
from src.chunking.recursive import RecursiveChunker
from src.embeddings.factory import EmbeddingFactory
from src.exceptions import RetrievalError
from src.generation.base import BaseGenerator, RAGResponse
from src.generation.factory import GeneratorFactory
from src.ingestion.loader import Document, DocumentLoaderFactory
from src.retrieval.base import BaseRetriever
from src.retrieval.factory import RetrieverFactory
from src.utils.logger import get_logger
from src.utils.timing import PipelineStats, timed_stage
from src.vector_store.base import BaseVectorStore
from src.vector_store.factory import VectorStoreFactory

logger = get_logger(__name__)


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline.

    Sprint 6.5 additions
    --------------------
    * ``stats``: a ``PipelineStats`` instance accumulating per-query telemetry.
    * ``index_documents`` now reports memory usage for the embedding stage.
    * ``query`` records retrieval + generation latencies into ``self.stats``.
    * Execution summaries are logged at the end of every major method.

    Architectural principles
    ------------------------
    * **Dependency Injection** — every component is passed in at construction.
      The pipeline never imports concrete implementations directly.
    * **Config-driven defaults** — ``RAGConfig`` (from config.yaml) provides
      all defaults; constructor / method parameters allow per-call overrides.
    * **Observability** — every stage is timed and logged; timings accumulate
      in ``RAGResponse.metadata`` and in ``self.stats`` for experiment tracking.
    * **Separation of concerns** — indexing and querying are separate methods
      so an index can be built once and queried many times.
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        generator: BaseGenerator,
        vector_store: BaseVectorStore,
        config: RAGConfig,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.vector_store = vector_store
        self.config = config
        self.stats = PipelineStats()

    # ------------------------------------------------------------------
    # Factory constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config_path: Optional[str] = None) -> "RAGPipeline":
        """Constructs a fully wired RAGPipeline from config/config.yaml.

        This is the recommended entry point for scripts and notebooks.

        Args:
            config_path: Optional override path to a YAML config file.

        Returns:
            RAGPipeline: Initialised and ready to use.
        """
        cfg = load_config(config_path)

        with timed_stage("build_embedder"):
            embedder = EmbeddingFactory.get_embedder(
                cfg.embeddings.provider,
                model_name=cfg.embeddings.model_name,
                batch_size=cfg.embeddings.batch_size,
                normalize_embeddings=cfg.embeddings.normalize_embeddings,
            )

        vs = VectorStoreFactory.get_vector_store(
            provider=cfg.vector_store.provider,
            collection_name=cfg.vector_store.collection_name,
            persist_directory=cfg.vector_store.persist_directory,
            embedding_model=cfg.embeddings.model_name,
            batch_size=cfg.vector_store.batch_size,
        )

        retriever = RetrieverFactory.get_retriever(
            strategy=cfg.retrieval.strategy,
            vector_store=vs,
            embedder=embedder,
            top_k=cfg.retrieval.top_k,
            score_threshold=cfg.retrieval.score_threshold,
            return_scores=cfg.retrieval.return_scores,
            rrf_k=cfg.retrieval.rrf_k,
            bm25_k1=cfg.retrieval.bm25_k1,
            bm25_b=cfg.retrieval.bm25_b,
        )


        generator = GeneratorFactory.get_generator(
            cfg.generation.provider,
            model_name=cfg.generation.model_name,
            temperature=cfg.generation.temperature,
            max_tokens=cfg.generation.max_tokens,
            system_prompt=cfg.generation.system_prompt,
        )

        logger.info("[RAGPipeline] Pipeline assembled from config.")
        return cls(
            retriever=retriever,
            generator=generator,
            vector_store=vs,
            config=cfg,
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_documents(
        self,
        source: Union[Path, List[Document]],
        clear_existing: bool = False,
    ) -> int:
        """Loads, chunks, embeds, and indexes documents into the vector store.

        Each sub-stage is individually timed and logged.  The embedding stage
        additionally tracks peak memory consumption.

        Args:
            source:         File/directory Path or a pre-loaded Document list.
            clear_existing: If True, wipes the collection before indexing.

        Returns:
            int: Number of chunks indexed.
        """
        t_total = time.perf_counter()

        # 1. Ingestion
        with timed_stage("ingestion") as t_ing:
            documents: List[Document] = []
            if isinstance(source, (str, Path)):
                source = Path(source)
                if source.is_dir():
                    for f in source.iterdir():
                        try:
                            ldr = DocumentLoaderFactory.get_loader(f)
                            documents.extend(ldr.load(f))
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("[RAGPipeline] Skipping %s: %s", f.name, exc)
                else:
                    ldr = DocumentLoaderFactory.get_loader(source)
                    documents = ldr.load(source)
            else:
                documents = list(source)
        logger.info("[RAGPipeline] Ingested %d page(s) in %.4fs.", len(documents), t_ing["elapsed_s"])

        # 2. Chunking
        with timed_stage("chunking") as t_chk:
            cfg_chunk = self.config.chunking
            chunker = (
                FixedChunker(chunk_size=cfg_chunk.chunk_size, chunk_overlap=cfg_chunk.chunk_overlap)
                if cfg_chunk.strategy == "FixedChunker"
                else RecursiveChunker(chunk_size=cfg_chunk.chunk_size, chunk_overlap=cfg_chunk.chunk_overlap)
            )
            chunks = chunker.split_documents(documents)
        logger.info("[RAGPipeline] Created %d chunk(s) in %.4fs.", len(chunks), t_chk["elapsed_s"])

        # 3. Embedding (with memory tracking)
        if hasattr(self.retriever, "embedder"):
            embedder = self.retriever.embedder
        elif hasattr(self.retriever, "dense_retriever") and hasattr(self.retriever.dense_retriever, "embedder"):
            embedder = self.retriever.dense_retriever.embedder
        else:
            embedder = EmbeddingFactory.get_embedder(
                self.config.embeddings.provider,
                model_name=self.config.embeddings.model_name,
                batch_size=self.config.embeddings.batch_size,
                normalize_embeddings=self.config.embeddings.normalize_embeddings,
            )

        with timed_stage("embedding", track_memory=True) as t_emb:
            embedded = embedder.embed_documents(chunks)
        self.stats.record_embedding(t_emb["elapsed_s"], len(embedded))
        logger.info(
            "[RAGPipeline] Embedded %d chunk(s) in %.4fs (peak mem: %s MB).",
            len(embedded), t_emb["elapsed_s"], t_emb.get("peak_memory_mb", "N/A"),
        )

        # 4. Indexing
        with timed_stage("indexing") as t_idx:
            if clear_existing:
                self.vector_store.delete_collection()
            self.vector_store.add_documents(embedded)
        n = len(embedded)
        self.stats.total_chunks_indexed += n

        total_elapsed = time.perf_counter() - t_total
        logger.info(
            "[RAGPipeline] Indexing complete: %d chunks in %.4fs total "
            "(ing=%.3fs chk=%.3fs emb=%.3fs idx=%.3fs).",
            n, total_elapsed,
            t_ing["elapsed_s"], t_chk["elapsed_s"],
            t_emb["elapsed_s"], t_idx["elapsed_s"],
        )
        return n

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> RAGResponse:
        """Runs a full RAG query: retrieve → generate.

        Records retrieval and generation latencies into ``self.stats``.

        Args:
            question:      The user's natural-language question.
            top_k:         Override number of retrieved chunks.
            system_prompt: Override system instruction for the LLM.

        Returns:
            RAGResponse with answer, sources, latency, and metadata.

        Raises:
            RetrievalError: If retrieval returns no results.
        """
        t0 = time.perf_counter()
        logger.info("[RAGPipeline] Query: '%s'", question)

        # 1. Retrieve
        with timed_stage("retrieval") as t_ret:
            docs = self.retriever.retrieve(question, k=top_k)
        self.stats.record_retrieval(t_ret["elapsed_s"])

        if not docs:
            raise RetrievalError(
                f"[RAGPipeline] No relevant chunks retrieved for query: '{question}'. "
                "Consider lowering score_threshold or indexing more documents."
            )
        logger.info("[RAGPipeline] Retrieved %d chunk(s) in %.4fs.", len(docs), t_ret["elapsed_s"])

        # 2. Generate
        with timed_stage("generation") as t_gen:
            response = self.generator.generate(
                query=question,
                context_documents=docs,
                system_prompt=system_prompt,
            )
        self.stats.record_generation(t_gen["elapsed_s"])

        total_elapsed = time.perf_counter() - t0

        # 3. Enrich metadata with pipeline-level telemetry
        response.metadata.update(
            {
                "retrieval_time_s": t_ret["elapsed_s"],
                "generation_time_s": t_gen["elapsed_s"],
                "total_time_s": round(total_elapsed, 4),
                "retrieved_chunks": len(docs),
                "pipeline": type(self).__name__,
            }
        )
        if hasattr(self.retriever, "last_metrics") and self.retriever.last_metrics:
            response.metadata.update({
                "dense_latency_s": self.retriever.last_metrics.get("dense_latency_s"),
                "bm25_latency_s": self.retriever.last_metrics.get("bm25_latency_s"),
                "fusion_latency_s": self.retriever.last_metrics.get("fusion_latency_s"),
                "dense_hit_count": self.retriever.last_metrics.get("dense_hit_count"),
                "bm25_hit_count": self.retriever.last_metrics.get("bm25_hit_count"),
            })
        response.latency = total_elapsed


        logger.info(
            "[RAGPipeline] Query complete in %.4fs "
            "(ret=%.3fs gen=%.3fs).",
            total_elapsed, t_ret["elapsed_s"], t_gen["elapsed_s"],
        )
        return response

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Returns accumulated pipeline statistics as a plain dict."""
        return self.stats.summary()

    def log_stats(self) -> None:
        """Logs the accumulated pipeline statistics at INFO level."""
        self.stats.log_summary()
