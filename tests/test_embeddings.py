import sys
import time
import logging
from pathlib import Path

# Add project root directory to path to resolve imports correctly
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.ingestion.loader import DocumentLoaderFactory, Document
from src.chunking.recursive import RecursiveChunker
from src.embeddings.factory import EmbeddingFactory

# Configure basic logging to see warnings in stdout
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def test_embeddings_framework():
    """Verification test to verify document and query embedding generation along with edge cases and timings."""
    sample_pdf_path = project_root / "data" / "raw" / "sample.pdf"
    
    print("=" * 60)
    print("RAG FOUNDATION UPGRADE VERIFICATION")
    print("=" * 60)
    
    # ----------------------------------------------------
    # Test 1: Normal PDF Loading, Chunking, and Embedding
    # ----------------------------------------------------
    print("\n--- TEST 1: Standard End-to-End Run ---")
    try:
        # Ingestion timing
        start_load = time.perf_counter()
        loader = DocumentLoaderFactory.get_loader(sample_pdf_path)
        documents = loader.load(sample_pdf_path)
        load_time = time.perf_counter() - start_load
        print(f"[TIMING] Loaded {len(documents)} page(s) in {load_time:.4f} seconds.")

        # Chunking timing
        start_chunk = time.perf_counter()
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.split_documents(documents)
        chunk_time = time.perf_counter() - start_chunk
        print(f"[TIMING] Split into {len(chunks)} chunks in {chunk_time:.4f} seconds.")

        # Resolve Embedder and generate embeddings
        # Note: Model loading will be lazy-loaded during embed_documents execution!
        embedder = EmbeddingFactory.get_embedder("sentence-transformers", normalize_embeddings=True)
        
        start_embed = time.perf_counter()
        embedded_chunks = embedder.embed_documents(chunks)
        embed_time = time.perf_counter() - start_embed
        print(f"[TIMING] Generated embeddings for {len(embedded_chunks)} chunks in {embed_time:.4f} seconds.")

        # Verify metadata upgrades on first chunk
        if embedded_chunks:
            first_chunk = embedded_chunks[0]
            metadata = first_chunk.metadata
            print("\nVerification of metadata keys:")
            for key in ["document_id", "chunk_id", "file_type", "file_size_bytes", "loaded_at", 
                        "chunk_index", "total_chunks", "chunk_size", "chunk_overlap", 
                        "chunking_strategy", "source_length", "chunk_start", "chunk_end",
                        "embedding_model", "embedding_provider", "embedding_dimension", "embedded_at"]:
                val = metadata.get(key)
                # Truncate large output for clean display
                display_val = str(val)[:30] + "..." if val and len(str(val)) > 30 else val
                print(f"  - {key}: {display_val}")
            
            # Print segment of embedding vector
            embedding = metadata.get("embedding")
            if embedding:
                print(f"  - Vector Length: {len(embedding)}")
                print(f"  - First 5 values (L2 Normalized): {[round(v, 6) for v in embedding[:5]]}")

        # Query embedding timing
        start_query = time.perf_counter()
        query_vector = embedder.embed_query("Who is Rishab?")
        query_time = time.perf_counter() - start_query
        print(f"\n[TIMING] Query embedded in {query_time:.4f} seconds (Vector length: {len(query_vector)}).")

    except Exception as e:
        print(f"[ERROR] Test 1 failed: {e}")
        import traceback
        traceback.print_exc()

    # ----------------------------------------------------
    # Test 2: Edge Case - Empty/Whitespace-Only Documents
    # ----------------------------------------------------
    print("\n--- TEST 2: Edge Case - Empty Documents ---")
    try:
        empty_doc = Document(page_content="    \n   ", metadata={"source": "dummy_empty.txt", "document_id": "123"})
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        
        print("Feeding empty document to chunker (should log warning and return empty list)...")
        empty_chunks = chunker.split_documents([empty_doc])
        print(f"Resulting chunks count: {len(empty_chunks)} (Expected: 0)")
        
    except Exception as e:
        print(f"[ERROR] Test 2 failed: {e}")

    # ----------------------------------------------------
    # Test 3: Edge Case - Unsupported File Formats
    # ----------------------------------------------------
    print("\n--- TEST 3: Edge Case - Unsupported File Format ---")
    try:
        unsupported_path = Path("data/raw/unsupported_file.docx")
        print(f"Retrieving loader for unsupported file '{unsupported_path.name}'...")
        loader = DocumentLoaderFactory.get_loader(unsupported_path)
    except ValueError as val_err:
        print(f"Caught expected ValueError: {val_err}")
    except Exception as e:
        print(f"[ERROR] Test 3 failed: Unexpected exception type: {e}")

    print("\n" + "=" * 60)
    print("ALL UPGRADE FOUNDATION TESTS RUN")
    print("=" * 60)

if __name__ == "__main__":
    test_embeddings_framework()
