"""Research-Oriented RAG Framework — Streamlit Dashboard.

Sprint 8.1: Usability and documentation polish.

Architecture
------------
This file is the *only* UI code. All heavy lifting is delegated to the
existing backend modules:

  Upload → src.ingestion.loader (DocumentLoaderFactory)
        → src.pipeline.RAGPipeline.index_documents()

  Query  → src.pipeline.RAGPipeline.query()
        → src.generation.base.RAGResponse   (answer + sources + metadata)

The dashboard never re-implements ingestion, chunking, embedding, retrieval,
or generation logic. It only wires UI widgets to the backend and formats the
results for display.

Session state keys
------------------
  pipeline          : RAGPipeline | None   — shared across reruns
  indexed_file      : str | None           — name of the currently-indexed file
  history           : list[dict]           — Q&A history for the session
  query_metrics     : list[dict]           — individual query telemetry records
  total_chunks      : int                  — chunks in the current index
  pipeline_config   : dict                 — sidebar selections at index time
"""

import csv
import io
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Path bootstrap — makes `src` importable when launched from the project root
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Backend imports (all existing modules — nothing re-implemented here)
# ---------------------------------------------------------------------------
from src.config import (
    ChunkingConfig,
    EmbeddingsConfig,
    GenerationConfig,
    RAGConfig,
    RetrievalConfig,
    VectorStoreConfig,
    IngestionConfig,
    load_config,
)
from src.embeddings.factory import EmbeddingFactory
from src.exceptions import (
    DocumentLoadError,
    EmbeddingError,
    GenerationError,
    RAGBaseException,
    RetrievalError,
    VectorStoreError,
)
from src.generation.base import RAGResponse
from src.generation.factory import GeneratorFactory
from src.ingestion.loader import DocumentLoaderFactory
from src.pipeline import RAGPipeline
from src.retrieval.factory import RetrieverFactory
from src.utils.logger import get_logger
from src.vector_store.factory import VectorStoreFactory

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page configuration — must be the very first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Research Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling (Slate Dark Theme / Premium Scientific Presentation Style)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ── Global Typography & Layout ── */
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    code, pre, .source-snippet, .monospace {
        font-family: 'Fira Code', monospace !important;
    }

    /* ── Header styling ── */
    .rag-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 2.2rem 2.8rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid #334155;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .rag-header h1 {
        color: #f8fafc;
        font-size: 2.25rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.02em;
    }
    .rag-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin: 0;
        font-weight: 400;
        line-height: 1.6;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: #1e293b;
        border: 1px solid #475569;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        transition: transform 0.2s, border-color 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #38bdf8;
    }
    .metric-card .label {
        color: #94a3b8;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.4rem;
    }
    .metric-card .value {
        color: #38bdf8;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .metric-card .unit {
        color: #64748b;
        font-size: 0.85rem;
        margin-left: 0.1rem;
    }

    /* ── Answer box ── */
    .answer-box {
        background: #0f172a;
        border: 1px solid #3b82f6;
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 1.6rem;
        color: #f1f5f9;
        line-height: 1.75;
        font-size: 1rem;
        margin-top: 0.5rem;
        margin-bottom: 1.5rem;
    }

    /* ── Polished Source Card ── */
    .source-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.4rem;
        margin-bottom: 1rem;
        transition: border-color 0.25s, box-shadow 0.25s;
    }
    .source-card:hover {
        border-color: #3b82f6;
        box-shadow: 0 4px 20px rgba(59, 130, 246, 0.15);
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #334155;
    }
    .source-title-group {
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .source-rank {
        background: #3b82f6;
        color: #ffffff;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        text-transform: uppercase;
    }
    .source-filename {
        color: #f1f5f9;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .source-score {
        background: #064e3b;
        color: #34d399;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
    }
    .source-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1.2rem;
        color: #94a3b8;
        font-size: 0.8rem;
        margin-bottom: 0.8rem;
    }
    .source-meta-item {
        display: flex;
        align-items: center;
        gap: 0.3rem;
    }
    .source-snippet {
        background: #0f172a;
        color: #cbd5e1;
        font-size: 0.85rem;
        line-height: 1.6;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #334155;
        white-space: pre-wrap;
    }

    /* ── History item ── */
    .history-item {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 0.8rem;
    }
    .history-q {
        color: #38bdf8;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 0.4rem;
    }
    .history-a {
        color: #e2e8f0;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    /* ── Badges ── */
    .badge-status {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 30px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .badge-status.success {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-status.warning {
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }

    /* ── Buttons ── */
    div.stButton > button {
        background: #3b82f6;
        color: white;
        border: 1px solid #2563eb;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem 1.6rem;
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:hover {
        background: #2563eb;
        border-color: #1d4ed8;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
def _init_session() -> None:
    defaults: Dict[str, Any] = {
        "pipeline": None,
        "indexed_file": None,
        "history": [],
        "query_metrics": [],
        "total_chunks": 0,
        "pipeline_config": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session()

# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------

def _build_rag_config(
    chunk_size: int,
    chunk_overlap: int,
    chunking_strategy: str,
    embedding_model: str,
    retrieval_strategy: str,
    top_k: int,
    score_threshold: float,
    llm_model: str,
    temperature: float,
    rrf_k: int = 60,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> RAGConfig:
    """Assembles a RAGConfig from sidebar widget values."""
    base = load_config()  # load YAML defaults
    return RAGConfig(
        ingestion=base.ingestion,
        chunking=ChunkingConfig(
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ),
        embeddings=EmbeddingsConfig(
            provider=base.embeddings.provider,
            model_name=embedding_model,
            batch_size=base.embeddings.batch_size,
            normalize_embeddings=base.embeddings.normalize_embeddings,
        ),
        vector_store=VectorStoreConfig(
            provider=base.vector_store.provider,
            collection_name="dashboard_collection",
            persist_directory=base.vector_store.persist_directory,
            batch_size=base.vector_store.batch_size,
        ),
        retrieval=RetrievalConfig(
            strategy=retrieval_strategy,
            top_k=top_k,
            score_threshold=score_threshold,
            return_scores=True,
            rrf_k=rrf_k,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        ),
        generation=GenerationConfig(
            provider=base.generation.provider,
            model_name=llm_model,
            temperature=temperature,
            max_tokens=base.generation.max_tokens,
            system_prompt=base.generation.system_prompt,
        ),
    )



@st.cache_resource(show_spinner=False)
def _load_embedder(model_name: str, batch_size: int, normalize: bool):
    """Cache the embedder so the model isn't reloaded on every rerun."""
    return EmbeddingFactory.get_embedder(
        "sentence-transformers",
        model_name=model_name,
        batch_size=batch_size,
        normalize_embeddings=normalize,
    )


def _build_pipeline(cfg: RAGConfig) -> RAGPipeline:
    """Wires all existing backend components into a RAGPipeline instance."""
    embedder = _load_embedder(
        cfg.embeddings.model_name,
        cfg.embeddings.batch_size,
        cfg.embeddings.normalize_embeddings,
    )
    vs = VectorStoreFactory.get_vector_store(
        provider=cfg.vector_store.provider,
        collection_name=cfg.vector_store.collection_name,
        persist_directory=str(_PROJECT_ROOT / cfg.vector_store.persist_directory),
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
    return RAGPipeline(
        retriever=retriever,
        generator=generator,
        vector_store=vs,
        config=cfg,
    )


def _index_uploaded_file(
    uploaded_bytes: bytes,
    filename: str,
    cfg: RAGConfig,
) -> int:
    """Saves upload to a temp file, indexes via the existing pipeline, returns chunk count."""
    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_bytes)
        tmp_path = Path(tmp.name)

    try:
        pipeline = _build_pipeline(cfg)
        pipeline.vector_store.delete_collection()
        n_chunks = pipeline.index_documents(tmp_path, clear_existing=False)
        st.session_state.pipeline = pipeline
        return n_chunks
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# UI Helpers & Renderers
# ---------------------------------------------------------------------------

def _metric_card(label: str, value: str, unit: str = "") -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}<span class="unit">{unit}</span></div>'
        f'</div>'
    )


def _render_source_card(i: int, doc) -> None:
    """Renders a polished retrieved source card according to Part 2."""
    meta = doc.metadata
    score = meta.get("retrieval_score") or meta.get("similarity_score")
    score_str = f"{score:.4f}" if isinstance(score, float) else "N/A"
    filename = meta.get("filename", "unknown")
    page = meta.get("page_number", "?")
    chunk_id = str(meta.get("chunk_id", "N/A"))
    chunk_idx = meta.get("chunk_index", "N/A")
    total_chunks = meta.get("total_chunks", "N/A")
    
    char_len = len(doc.page_content)
    word_count = len(doc.page_content.split())
    
    # Render layout
    st.markdown(
        f"""
        <div class="source-card">
          <div class="source-header">
            <div class="source-title-group">
              <span class="source-rank">Source #{i}</span>
              <span class="source-filename">📄 {filename}</span>
            </div>
            <span class="source-score">Similarity: {score_str}</span>
          </div>
          <div class="source-meta-row">
            <div class="source-meta-item">🔖 <b>Page:</b> {page}</div>
            <div class="source-meta-item">🆔 <b>Chunk ID:</b> <code>{chunk_id[:12]}...</code></div>
            <div class="source-meta-item">📊 <b>Chunk Index:</b> {chunk_idx}/{total_chunks}</div>
            <div class="source-meta-item">📏 <b>Length:</b> {char_len} chars (~{word_count} words)</div>
          </div>
          <div class="source-snippet">{doc.page_content.strip()}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Metadata sub-expander for research debugging
    with st.expander(f"🔍 View Full Metadata for Source #{i}", expanded=False):
        st.json(meta)


def _render_history() -> None:
    if not st.session_state.history:
        st.info("No queries yet this session.")
        return
    for item in reversed(st.session_state.history[-10:]):
        st.markdown(
            f"""
            <div class="history-item">
              <div class="history-q">❓ Query: {item['question']}</div>
              <div class="history-a">💬 Answer: {item['answer']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Sidebar Panel
# ---------------------------------------------------------------------------

def _render_sidebar() -> Dict[str, Any]:
    with st.sidebar:
        st.markdown("## 🔬 RAG Research Framework")
        st.markdown("---")

        # ── Document Upload ──────────────────────────────────────────────
        st.markdown("### 📂 Document Upload")
        uploaded = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            help="Only PDF files are supported in this release.",
            label_visibility="collapsed",
        )

        # ── Configuration ────────────────────────────────────────────────
        st.markdown("### ⚙️ Configuration")

        with st.expander("🛠️ Chunking Settings", expanded=False):
            chunk_size = st.slider("Chunk size (chars)", 200, 1500, 500, 50)
            chunk_overlap = st.slider("Chunk overlap (chars)", 0, 300, 50, 10)
            chunking_strategy = st.selectbox(
                "Strategy", ["RecursiveChunker", "FixedChunker"]
            )

        with st.expander("🧠 Embedding Settings", expanded=False):
            embedding_model = st.selectbox(
                "Model name",
                [
                    "all-MiniLM-L6-v2",
                    "all-mpnet-base-v2",
                    "multi-qa-MiniLM-L6-cos-v1",
                ],
            )

        with st.expander("🔍 Retrieval Settings", expanded=False):
            retrieval_strategy = st.selectbox(
                "Retrieval Strategy",
                ["dense", "bm25", "hybrid"],
                index=0
            )
            top_k = st.slider("Top-K chunks", 1, 10, 3)
            score_threshold = st.slider("Score threshold", 0.0, 1.0, 0.15, 0.05)
            
            # Show advanced parameters based on selection
            if retrieval_strategy == "hybrid":
                rrf_k = st.slider("RRF k constant", 10, 100, 60, 5)
            else:
                rrf_k = 60
                
            if retrieval_strategy in ["bm25", "hybrid"]:
                bm25_k1 = st.slider("BM25 k1", 0.5, 3.0, 1.5, 0.1)
                bm25_b = st.slider("BM25 b", 0.0, 1.0, 0.75, 0.05)
            else:
                bm25_k1 = 1.5
                bm25_b = 0.75


        with st.expander("💬 Generation Settings", expanded=False):
            llm_model = st.selectbox(
                "LLM model",
                ["gemini-3.8-flash", "gemini-2.0-flash", "gemini-1.5-pro"],
            )
            temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05)

        # ── Index button ─────────────────────────────────────────────────
        st.markdown("---")
        index_clicked = st.button("🚀 Index Document", use_container_width=True)

        # ── Session stats ────────────────────────────────────────────────
        st.markdown("### 📊 Status & Telemetry")
        if st.session_state.indexed_file:
            st.markdown(
                f'<div class="badge-status success">✓ Active: {st.session_state.indexed_file}</div>',
                unsafe_allow_html=True,
            )
            st.metric("Total Chunks Indexed", st.session_state.total_chunks)
        else:
            st.markdown(
                '<div class="badge-status warning">⚠ No document indexed</div>',
                unsafe_allow_html=True,
            )

        n_queries = len(st.session_state.history)
        st.metric("Queries Processed", n_queries)

        if st.session_state.pipeline:
            stats = st.session_state.pipeline.get_stats()
            if stats.get("avg_retrieval_latency_s"):
                st.metric(
                    "Avg Retrieval Latency",
                    f"{stats['avg_retrieval_latency_s']:.4f}s",
                )

    return {
        "uploaded": uploaded,
        "index_clicked": index_clicked,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunking_strategy": chunking_strategy,
        "embedding_model": embedding_model,
        "retrieval_strategy": retrieval_strategy,
        "top_k": top_k,
        "score_threshold": score_threshold,
        "rrf_k": rrf_k,
        "bm25_k1": bm25_k1,
        "bm25_b": bm25_b,
        "llm_model": llm_model,
        "temperature": temperature,

    }


# ---------------------------------------------------------------------------
# Pipeline Information Panel (Part 3)
# ---------------------------------------------------------------------------

def _render_pipeline_info_panel() -> None:
    """Renders the detailed Pipeline Information panel (Part 3)."""
    with st.expander("📊 Pipeline Information & Configuration", expanded=False):
        cfg_snapshot = st.session_state.pipeline_config
        pipeline = st.session_state.pipeline
        
        # Read from configuration snapshot or backend defaults
        is_active = len(cfg_snapshot) > 0
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("##### 🧠 Embeddings & Vector Store")
            st.markdown(f"**Embedding Model:** `{cfg_snapshot.get('embedding_model', 'all-MiniLM-L6-v2')}`")
            st.markdown(f"**Vector Database:** `ChromaDB` (In-process, Persistent)")
            st.markdown(f"**Collection Name:** `dashboard_collection`")
            st.markdown(f"**Normalization:** `True`")
            
        with col2:
            st.markdown("##### ✂️ Segmentation & Retrieval")
            st.markdown(f"**Chunk Size:** `{cfg_snapshot.get('chunk_size', '500')} chars`")
            st.markdown(f"**Chunk Overlap:** `{cfg_snapshot.get('chunk_overlap', '50')} chars`")
            st.markdown(f"**Chunking Strategy:** `{cfg_snapshot.get('strategy', 'RecursiveChunker')}`")
            
            strat = cfg_snapshot.get('retrieval_strategy', 'dense')
            st.markdown(f"**Retriever Strategy:** `{strat}`")
            st.markdown(f"**Top-K Chunks:** `{cfg_snapshot.get('top_k', 3)}`")
            st.markdown(f"**Score Threshold:** `{cfg_snapshot.get('score_threshold', 'N/A')}`")
            if strat == "hybrid":
                st.markdown(f"**RRF constant (k):** `{cfg_snapshot.get('rrf_k', 60)}`")
            if strat in ["bm25", "hybrid"]:
                st.markdown(f"**BM25 parameters:** `k1={cfg_snapshot.get('bm25_k1', 1.5)}, b={cfg_snapshot.get('bm25_b', 0.75)}`")

            
        with col3:
            st.markdown("##### 💬 Generation & Metadata")
            st.markdown(f"**LLM Backend:** `{cfg_snapshot.get('llm_model', 'gemini-3.8-flash')}`")
            st.markdown(f"**Temperature:** `{cfg_snapshot.get('temperature', '0.3')}`")
            st.markdown(f"**Pipeline Version:** `v1.0.0`")
            st.markdown(f"**Pipeline State:** `{'ACTIVE' if is_active else 'UNINITIALIZED'}`")
            
        st.markdown("---")
        col_stats1, col_stats2, col_stats3, col_stats4 = st.columns(4)
        
        # Stats info
        avg_ret_time = "N/A"
        avg_gen_time = "N/A"
        total_chunks = st.session_state.total_chunks
        
        if pipeline:
            stats = pipeline.get_stats()
            if stats.get("avg_retrieval_latency_s") is not None:
                avg_ret_time = f"{stats['avg_retrieval_latency_s']:.4f}s"
            if stats.get("avg_generation_latency_s") is not None:
                avg_gen_time = f"{stats['avg_generation_latency_s']:.4f}s"

        col_stats1.metric("Indexed File", st.session_state.indexed_file or "None")
        col_stats2.metric("Total Index Chunks", total_chunks)
        col_stats3.metric("Avg Retrieval Latency", avg_ret_time)
        col_stats4.metric("Avg Generation Latency", avg_gen_time)


# ---------------------------------------------------------------------------
# Export Panel (Part 4)
# ---------------------------------------------------------------------------

def _render_export_panel() -> None:
    """Renders the Export Panel with buttons to download history and metrics (Part 4)."""
    with st.expander("📥 Export Research & Telemetry Data", expanded=False):
        st.markdown(
            "Export session conversation history and pipeline telemetry metrics "
            "directly for publications, logs, or experiment records."
        )
        
        col1, col2 = st.columns(2)
        
        # 1. Export Conversation History
        with col1:
            st.markdown("##### 💬 Export Conversation History")
            history = st.session_state.history
            if not history:
                st.info("No queries to export yet.")
            else:
                # Markdown export
                md_lines = ["# RAG Research Conversation Export", f"- **Exported at (UTC):** {datetime.now(timezone.utc).isoformat()}", ""]
                for idx, turn in enumerate(history, 1):
                    md_lines.append(f"### Turn {idx}")
                    md_lines.append(f"**Query:** {turn['question']}")
                    md_lines.append(f"**Answer:**\n{turn['answer']}")
                    md_lines.append("")
                md_string = "\n".join(md_lines)
                
                # JSON export
                json_string = json.dumps(history, indent=2)
                
                col_btn1, col_btn2 = st.columns(2)
                col_btn1.download_button(
                    label="⬇️ Download Markdown (.md)",
                    data=md_string,
                    file_name="rag_conversation_history.md",
                    mime="text/markdown",
                    use_container_width=True
                )
                col_btn2.download_button(
                    label="⬇️ Download JSON (.json)",
                    data=json_string,
                    file_name="rag_conversation_history.json",
                    mime="application/json",
                    use_container_width=True
                )
                
        # 2. Export Pipeline Metrics
        with col2:
            st.markdown("##### ⚡ Export Pipeline Metrics")
            metrics = st.session_state.query_metrics
            if not metrics:
                st.info("No query metrics recorded yet.")
            else:
                # JSON export
                metrics_json = json.dumps(metrics, indent=2)
                
                # CSV export
                csv_buffer = io.StringIO()
                csv_writer = csv.DictWriter(csv_buffer, fieldnames=["query", "model", "latency_s", "retrieval_time_s", "generation_time_s", "retrieved_chunks"])
                csv_writer.writeheader()
                csv_writer.writerows(metrics)
                csv_string = csv_buffer.getvalue()
                
                col_btn3, col_btn4 = st.columns(2)
                col_btn3.download_button(
                    label="⬇️ Download JSON (.json)",
                    data=metrics_json,
                    file_name="rag_pipeline_metrics.json",
                    mime="application/json",
                    use_container_width=True
                )
                col_btn4.download_button(
                    label="⬇️ Download CSV (.csv)",
                    data=csv_string,
                    file_name="rag_pipeline_metrics.csv",
                    mime="text/csv",
                    use_container_width=True
                )


# ---------------------------------------------------------------------------
# Ingestion handling
# ---------------------------------------------------------------------------

def _handle_indexing(sidebar: Dict[str, Any]) -> None:
    """Handles the Upload + Index flow."""
    uploaded = sidebar["uploaded"]
    index_clicked = sidebar["index_clicked"]

    if not index_clicked:
        return

    if uploaded is None:
        st.error("⚠️ Please upload a PDF document before indexing.")
        return

    if uploaded.name == st.session_state.indexed_file:
        st.info(f"ℹ️ **{uploaded.name}** is already indexed. Ask a question below.")
        return

    cfg = _build_rag_config(
        chunk_size=sidebar["chunk_size"],
        chunk_overlap=sidebar["chunk_overlap"],
        chunking_strategy=sidebar["chunking_strategy"],
        embedding_model=sidebar["embedding_model"],
        retrieval_strategy=sidebar["retrieval_strategy"],
        top_k=sidebar["top_k"],
        score_threshold=sidebar["score_threshold"],
        llm_model=sidebar["llm_model"],
        temperature=sidebar["temperature"],
        rrf_k=sidebar["rrf_k"],
        bm25_k1=sidebar["bm25_k1"],
        bm25_b=sidebar["bm25_b"],
    )


    with st.status(f"Indexing **{uploaded.name}** …", expanded=True) as status:
        st.write("📥 Reading uploaded file…")
        file_bytes = uploaded.read()

        st.write("⚙️ Chunking document…")
        st.write("🧠 Generating embeddings…")
        st.write("🗄️ Storing in vector database…")

        try:
            t0 = time.perf_counter()
            n_chunks = _index_uploaded_file(file_bytes, uploaded.name, cfg)
            elapsed = time.perf_counter() - t0

            st.session_state.indexed_file = uploaded.name
            st.session_state.total_chunks = n_chunks
            st.session_state.pipeline_config = {
                "chunk_size": sidebar["chunk_size"],
                "chunk_overlap": sidebar["chunk_overlap"],
                "strategy": sidebar["chunking_strategy"],
                "embedding_model": sidebar["embedding_model"],
                "retrieval_strategy": sidebar["retrieval_strategy"],
                "top_k": sidebar["top_k"],
                "score_threshold": sidebar["score_threshold"],
                "rrf_k": sidebar["rrf_k"],
                "bm25_k1": sidebar["bm25_k1"],
                "bm25_b": sidebar["bm25_b"],
                "llm_model": sidebar["llm_model"],
                "temperature": sidebar["temperature"],
            }


            status.update(
                label=f"✅ Indexed {n_chunks} chunks from **{uploaded.name}** in {elapsed:.2f}s",
                state="complete",
            )
        except DocumentLoadError as exc:
            status.update(label="❌ Document load failed", state="error")
            st.error(f"**Document Load Error:** {exc}")
        except (EmbeddingError, VectorStoreError, RAGBaseException) as exc:
            status.update(label="❌ Indexing failed", state="error")
            st.error(f"**Indexing Error:** {exc}")
        except Exception as exc:
            status.update(label="❌ Unexpected error", state="error")
            st.error(f"**Unexpected error during indexing:** {exc}")
            logger.exception("Dashboard indexing error")


# ---------------------------------------------------------------------------
# Main query & display section
# ---------------------------------------------------------------------------

def _render_query_section(sidebar: Dict[str, Any]) -> None:
    """Renders the question input, handles submission, and displays results."""
    st.markdown("### 💬 Ask a Question")

    col_input, col_btn = st.columns([5, 1])
    with col_input:
        question = st.text_area(
            "Your question",
            placeholder="e.g. What are the key findings of this paper?",
            height=80,
            label_visibility="collapsed",
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        ask_clicked = st.button("Ask", use_container_width=True)

    if not ask_clicked and not (question and st.session_state.get("_enter_pressed")):
        return

    # Validate
    if not question or not question.strip():
        st.warning("⚠️ Please enter a question.")
        return

    pipeline: Optional[RAGPipeline] = st.session_state.pipeline
    if pipeline is None:
        st.error("⚠️ No document indexed yet. Upload and index a PDF document first.")
        return

    # Rebuild retriever if configuration changed in the sidebar
    cfg_ret = pipeline.config.retrieval
    if (
        cfg_ret.strategy != sidebar["retrieval_strategy"]
        or cfg_ret.top_k != sidebar["top_k"]
        or cfg_ret.score_threshold != sidebar["score_threshold"]
        or cfg_ret.rrf_k != sidebar["rrf_k"]
        or cfg_ret.bm25_k1 != sidebar["bm25_k1"]
        or cfg_ret.bm25_b != sidebar["bm25_b"]
    ):
        logger.info("[Dashboard] Rebuilding retriever with new sidebar configurations...")
        pipeline.config.retrieval.strategy = sidebar["retrieval_strategy"]
        pipeline.config.retrieval.top_k = sidebar["top_k"]
        pipeline.config.retrieval.score_threshold = sidebar["score_threshold"]
        pipeline.config.retrieval.rrf_k = sidebar["rrf_k"]
        pipeline.config.retrieval.bm25_k1 = sidebar["bm25_k1"]
        pipeline.config.retrieval.bm25_b = sidebar["bm25_b"]
        
        # Re-build retriever from factory
        # We can extract vector_store and embedder from current retriever
        if hasattr(pipeline.retriever, "vector_store"):
            vs = pipeline.retriever.vector_store
        elif hasattr(pipeline.retriever, "dense_retriever"):
            vs = pipeline.retriever.dense_retriever.vector_store
        else:
            vs = pipeline.vector_store

        if hasattr(pipeline.retriever, "embedder"):
            embedder = pipeline.retriever.embedder
        elif hasattr(pipeline.retriever, "dense_retriever"):
            embedder = pipeline.retriever.dense_retriever.embedder
        else:
            # Recreate embedder
            embedder = _load_embedder(
                pipeline.config.embeddings.model_name,
                pipeline.config.embeddings.batch_size,
                pipeline.config.embeddings.normalize_embeddings
            )

        pipeline.retriever = RetrieverFactory.get_retriever(
            strategy=sidebar["retrieval_strategy"],
            vector_store=vs,
            embedder=embedder,
            top_k=sidebar["top_k"],
            score_threshold=sidebar["score_threshold"],
            return_scores=True,
            rrf_k=sidebar["rrf_k"],
            bm25_k1=sidebar["bm25_k1"],
            bm25_b=sidebar["bm25_b"]
        )
        
        # Update session state config snapshot
        st.session_state.pipeline_config.update({
            "retrieval_strategy": sidebar["retrieval_strategy"],
            "top_k": sidebar["top_k"],
            "score_threshold": sidebar["score_threshold"],
            "rrf_k": sidebar["rrf_k"],
            "bm25_k1": sidebar["bm25_k1"],
            "bm25_b": sidebar["bm25_b"],
        })

    # Apply current sidebar top_k / score_threshold overrides to retriever
    try:
        pipeline.retriever.top_k = sidebar["top_k"]  # type: ignore[attr-defined]
        pipeline.retriever.score_threshold = sidebar["score_threshold"]  # type: ignore[attr-defined]
    except AttributeError:
        pass


    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        st.warning(
            "⚠️ **GEMINI_API_KEY is not set.**  "
            "Set the environment variable and restart the app to enable answer generation."
        )
        return

    with st.spinner("🔍 Retrieving relevant chunks and generating answer…"):
        try:
            response: RAGResponse = pipeline.query(
                question=question.strip(),
                top_k=sidebar["top_k"],
            )
        except RetrievalError as exc:
            st.error(
                f"**Retrieval Error:** No relevant chunks found. "
                f"Try lowering the score threshold or ask a different question.\n\n_{exc}_"
            )
            return
        except GenerationError as exc:
            st.error(f"**Generation Error:** {exc}")
            return
        except RAGBaseException as exc:
            st.error(f"**Pipeline Error:** {exc}")
            return
        except Exception as exc:
            st.error(f"**Unexpected error:** {exc}")
            logger.exception("Dashboard query error")
            return

    # Persist history
    st.session_state.history.append(
        {"question": question.strip(), "answer": response.answer}
    )
    
    # Persist query metrics
    meta = response.metadata
    n_chunks = meta.get("retrieved_chunks", len(response.sources))
    st.session_state.query_metrics.append({
        "query": response.query,
        "model": response.model,
        "latency_s": round(response.latency, 4),
        "retrieval_time_s": round(meta.get("retrieval_time_s", 0.0), 4),
        "generation_time_s": round(meta.get("generation_time_s", 0.0), 4),
        "retrieved_chunks": n_chunks,
    })

    # ── Answer ───────────────────────────────────────────────────────────
    st.markdown("### 🎯 Generated Answer")
    st.markdown(
        f'<div class="answer-box">{response.answer}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Pipeline metrics ─────────────────────────────────────────────────
    st.markdown("### ⚡ Pipeline Metrics")
    ret_t = meta.get("retrieval_time_s", 0.0)
    gen_t = meta.get("generation_time_s", 0.0)
    total_t = meta.get("total_time_s", response.latency)

    cols = st.columns(5)
    metrics = [
        ("Retrieval", f"{ret_t:.3f}", "s"),
        ("Generation", f"{gen_t:.3f}", "s"),
        ("Total", f"{total_t:.3f}", "s"),
        ("Chunks retrieved", str(n_chunks), ""),
        ("LLM model", response.model.replace("gemini-", ""), ""),
    ]
    for col, (label, val, unit) in zip(cols, metrics):
        col.markdown(_metric_card(label, val, unit), unsafe_allow_html=True)

    # ── Hybrid Retrieval Details ─────────────────────────────────────────
    if meta.get("dense_hit_count") is not None:
        st.markdown("##### 🔀 Hybrid Fusion Sub-Metrics")
        dense_hits = meta.get("dense_hit_count", 0)
        bm25_hits = meta.get("bm25_hit_count", 0)
        dense_t = meta.get("dense_latency_s", 0.0)
        bm25_t = meta.get("bm25_latency_s", 0.0)
        fusion_t = meta.get("fusion_latency_s", 0.0)

        cols_fusion = st.columns(5)
        fusion_metrics = [
            ("Dense Hits", str(dense_hits), ""),
            ("BM25 Hits", str(bm25_hits), ""),
            ("Dense Latency", f"{dense_t:.4f}", "s"),
            ("BM25 Latency", f"{bm25_t:.4f}", "s"),
            ("Fusion Latency", f"{fusion_t:.4f}", "s"),
        ]
        for col, (label, val, unit) in zip(cols_fusion, fusion_metrics):
            col.markdown(_metric_card(label, val, unit), unsafe_allow_html=True)

    st.markdown("---")


    # ── Retrieved sources ────────────────────────────────────────────────
    st.markdown(f"### 📚 Retrieved Sources ({len(response.sources)} chunks)")
    for i, doc in enumerate(response.sources, 1):
        _render_source_card(i, doc)

    st.markdown("---")


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------

def _render_header() -> None:
    st.markdown(
        """
        <div class="rag-header">
          <h1>🔬 Research-Oriented RAG Framework</h1>
          <p>
            An interactive scientific presentation dashboard demonstrating the end-to-end modular RAG pipeline:
            <b>Ingestion</b> ➜ <b>Chunking</b> ➜ <b>Embedding</b> ➜ <b>ChromaDB</b> ➜ <b>Retrieval</b> ➜ <b>Generation</b>.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    sidebar = _render_sidebar()
    _render_header()
    _handle_indexing(sidebar)

    # Show upload prompt if nothing is indexed yet
    if not st.session_state.indexed_file:
        st.info(
            "👈 **Upload a PDF** in the sidebar and click **Index Document** to begin the interactive demonstration."
        )
        st.markdown("---")

    _render_query_section(sidebar)
    _render_pipeline_info_panel()
    _render_export_panel()
    _render_history()

    # Footer
    st.markdown(
        """
        <hr style="border-color:#334155; margin-top:2.5rem;">
        <p style="color:#64748b; font-size:0.8rem; text-align:center;">
          Modular RAG Framework · Sprint 8.1 Polish ·
          Ingestion ➜ Chunking ➜ Embedding ➜ ChromaDB ➜ Dense Retrieval ➜ Gemini Generation
        </p>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
