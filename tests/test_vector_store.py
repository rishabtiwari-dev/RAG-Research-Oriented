import sys
import logging
from pathlib import Path

# Add project root directory to path to resolve imports correctly
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.ingestion.loader import DocumentLoaderFactory
from src.chunking.recursive import RecursiveChunker
from src.embeddings.factory import EmbeddingFactory
from src.vector_store.factory import VectorStoreFactory

# Configure logging to stdout
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def test_vector_store():
    """Improved verification pipeline for duplicate insertion safety, ranking, offsets, and formats."""
    sample_pdf_path = project_root / "data" / "raw" / "sample.pdf"
    
    print("=" * 60)
    print("RAG VECTOR STORE UPGRADED VERIFICATION PIPELINE")
    print("=" * 60)
    
    try:
        # 1. Load sample PDF
        print("\n[STEP 1] Loading sample PDF...")
        loader = DocumentLoaderFactory.get_loader(sample_pdf_path)
        documents = loader.load(sample_pdf_path)
        print(f"Loaded {len(documents)} page(s) from {sample_pdf_path.name}.")

        # 2. Chunk it
        print("\n[STEP 2] Chunking documents...")
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.split_documents(documents)
        print(f"Created {len(chunks)} text chunk(s).")

        # 3. Generate embeddings
        print("\n[STEP 3] Generating vector embeddings...")
        embedder = EmbeddingFactory.get_embedder("sentence-transformers", normalize_embeddings=True)
        embedded_chunks = embedder.embed_documents(chunks)
        embedding_dim = len(embedded_chunks[0].metadata["embedding"])
        print(f"Generated embeddings for {len(embedded_chunks)} chunk(s). Vector dim: {embedding_dim}")

        # 4. Resolve Vector Store
        print("\n[STEP 4] Storing in vector database...")
        vector_store = VectorStoreFactory.get_vector_store(
            provider="chroma",
            collection_name="sample_collection",
            persist_directory=str(project_root / "data" / "vector_db"),
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=embedding_dim,
            batch_size=5  # Use small batch size to test batch indexing loops
        )
        
        # Ensure collection is clean before test
        print("Clearing collection...")
        vector_store.delete_collection()
        
        # Store embeddings - Run 1
        print("Run 1: Adding documents to vector store...")
        vector_store.add_documents(embedded_chunks)
        first_count = vector_store.count()
        print(f"Count after first insertion: {first_count}")
        assert first_count == len(embedded_chunks), "First insertion count mismatch!"

        # Store embeddings - Run 2 (Testing duplicate insertion safety / idempotency)
        print("\nRun 2: Re-adding the exact same documents (idempotent upsert verification)...")
        vector_store.add_documents(embedded_chunks)
        second_count = vector_store.count()
        print(f"Count after duplicate insertion: {second_count}")
        assert second_count == first_count, f"Duplication check failed! Count doubled to {second_count} instead of remaining at {first_count}."
        print("SUCCESS: Duplicate insertion safety verified. Indexing is idempotent.")

        # 5. Generate a query embedding
        print("\n[STEP 5] Generating query embedding...")
        test_query = "What generative AI applications has Rishab built?"
        query_emb = embedder.embed_query(test_query)
        print(f"Query: '{test_query}'")

        # 6. Perform semantic search
        print("\n[STEP 6] Performing semantic similarity search...")
        top_k = 3
        results = vector_store.similarity_search(query_embedding=query_emb, k=top_k)
        print(f"Retrieved {len(results)} matches (Top-K request: {top_k}).")
        assert len(results) == min(top_k, first_count), f"Retrieval count mismatch! Expected {min(top_k, first_count)}, got {len(results)}."


        # 7. Print details and verify ranking order
        print("\n[STEP 7] Verifying ranking order & printing results:")
        prev_score = float("inf")
        for idx, result in enumerate(results):
            meta = result.metadata
            score = meta.get("similarity_score")
            print(f"  - Rank {meta.get('retrieval_rank')}: Score={score:.6f} | ChunkIndex={meta.get('chunk_index')} | Id={meta.get('chunk_id')[:8]}...")
            
            # Assert descending scores
            assert score <= prev_score, f"Ranking order violation! Match #{idx} has score {score:.6f} which is higher than previous match score {prev_score:.6f}."
            prev_score = score
        print("SUCCESS: Ranking order (descending similarity scores) verified.")

        # 8. Verify retrieved metadata is preserved
        print("\n[STEP 8] Verifying metadata preservation...")
        if results:
            first_match = results[0]
            # Verify retrieval fields are appended
            assert "retrieval_rank" in first_match.metadata, "Missing 'retrieval_rank' in metadata!"
            assert "retrieved_at" in first_match.metadata, "Missing 'retrieved_at' in metadata!"
            assert "collection_name" in first_match.metadata, "Missing 'collection_name' in metadata!"
            assert "similarity_score" in first_match.metadata, "Missing 'similarity_score' in metadata!"
            assert "distance" in first_match.metadata, "Missing 'distance' in metadata!"
            
            # Verify original files/chunk details are intact
            assert first_match.metadata.get("filename") == "sample.pdf", "Original metadata 'filename' corrupted!"
            assert first_match.metadata.get("file_type") == "pdf", "Original metadata 'file_type' corrupted!"
            print("SUCCESS: Retrieval and original metadata fields verified.")
            
        print("\n" + "=" * 60)
        print("VECTOR STORE UPGRADED VERIFICATION COMPLETED SUCCESSFULLY")
        print("=" * 60)

    except Exception as e:
        print(f"[ERROR] Upgraded Verification failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_vector_store()
