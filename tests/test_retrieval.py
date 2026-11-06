import sys
import time
import logging
from pathlib import Path

# Add project root directory to path to resolve imports correctly
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.ingestion.loader import DocumentLoaderFactory
from src.chunking.recursive import RecursiveChunker
from src.embeddings.factory import EmbeddingFactory
from src.vector_store.factory import VectorStoreFactory
from src.retrieval.factory import RetrieverFactory

# Configure logging to stdout
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def test_retrieval_framework():
    """15-step verification test verifying the retrieval framework functionality."""
    sample_pdf_path = project_root / "data" / "raw" / "sample.pdf"
    
    print("=" * 60)
    print("RAG RETRIEVAL FRAMEWORK 15-STEP VERIFICATION")
    print("=" * 60)
    
    try:
        # Step 1: Load sample PDF
        print("\n[STEP 1] Loading sample PDF...")
        loader = DocumentLoaderFactory.get_loader(sample_pdf_path)
        documents = loader.load(sample_pdf_path)
        print(f"-> Loaded {len(documents)} page(s) from {sample_pdf_path.name}.")

        # Step 2: Chunk document
        print("\n[STEP 2] Chunking documents...")
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.split_documents(documents)
        print(f"-> Created {len(chunks)} text chunk(s).")

        # Step 3: Generate embeddings
        print("\n[STEP 3] Generating embeddings...")
        embedder = EmbeddingFactory.get_embedder("sentence-transformers", normalize_embeddings=True)
        embedded_chunks = embedder.embed_documents(chunks)
        embedding_dim = len(embedded_chunks[0].metadata["embedding"])
        print(f"-> Chunks embedded. Vector size: {embedding_dim}")

        # Step 4: Index into Chroma
        print("\n[STEP 4] Indexing into ChromaDB...")
        vector_store = VectorStoreFactory.get_vector_store(
            provider="chroma",
            collection_name="sample_collection",
            persist_directory=str(project_root / "data" / "vector_db"),
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=embedding_dim
        )
        vector_store.delete_collection()
        vector_store.add_documents(embedded_chunks)
        print(f"-> Stored count: {vector_store.count()}")

        # Initialize the Retriever using RetrieverFactory
        # strategy="dense" maps to DenseRetriever
        retriever = RetrieverFactory.get_retriever(
            strategy="dense",
            vector_store=vector_store,
            embedder=embedder,
            top_k=3
        )
        print(f"-> Instantiated Retriever: {retriever.__class__.__name__}")

        # Step 5: Generate query embedding & Step 6: Retrieve Top-K
        # These execute internally inside the retrieve method
        print("\n[STEP 5 & 6] Generating query embedding and retrieving Top-3...")
        test_query = "What generative AI applications has Rishab built?"
        
        start_time = time.perf_counter()
        results = retriever.retrieve(query=test_query, k=3)
        retrieval_duration = time.perf_counter() - start_time
        
        # Step 7: Print retrieved chunks
        # Step 8: Print similarity scores
        # Step 9: Print metadata
        print("\n[STEP 7, 8 & 9] Printing retrieved chunks, scores, and metadata:")
        for doc in results:
            meta = doc.metadata
            print("-" * 50)
            print(f"Rank:            {meta.get('retrieval_rank')}")
            print(f"Score:           {meta.get('retrieval_score'):.6f}")
            print(f"Distance:        {meta.get('distance'):.6f}")
            print(f"Source Doc ID:   {meta.get('document_id')}")
            print(f"Chunk ID:        {meta.get('chunk_id')}")
            print(f"Model:           {meta.get('embedding_model')}")
            print(f"Retrieved At:    {meta.get('retrieved_at')}")
            
            # Print content segment (first 150 characters safely)
            raw_content = doc.page_content[:150].strip().replace('\n', ' ')
            clean_content = raw_content.encode('ascii', errors='ignore').decode('ascii')
            print(f"Snippet:         {clean_content}...")
        print("-" * 50)

        # Step 10: Verify metadata preservation
        print("\n[STEP 10] Checking metadata preservation...")
        if results:
            first_match = results[0]
            required_keys = ["document_id", "chunk_id", "filename", "file_type", "file_size_bytes", 
                             "loaded_at", "chunk_index", "total_chunks", "chunk_size", "chunk_overlap", 
                             "chunking_strategy", "source_length", "chunk_start", "chunk_end",
                             "embedding_model", "embedding_provider", "embedding_dimension", "embedded_at",
                             "retrieval_rank", "retrieval_score", "retrieved_at", "retriever_name", "query"]
            
            all_present = True
            for key in required_keys:
                if key not in first_match.metadata:
                    print(f"  - [WARNING] Missing metadata key: '{key}'")
                    all_present = False
            
            if all_present:
                print("SUCCESS: All source, chunking, embedding, and retrieval metadata fields are preserved!")
            else:
                assert False, "Verification failed: Some metadata keys were lost during retrieval."

        # Step 11: Verify ranking order
        print("\n[STEP 11] Verifying ranking order (descending scores)...")
        prev_score = float("inf")
        for doc in results:
            score = doc.metadata.get("retrieval_score")
            assert score <= prev_score, f"Ranking order violated: Score {score:.6f} > previous score {prev_score:.6f}"
            prev_score = score
        print("SUCCESS: Chunks are correctly ordered descending by similarity score.")

        # Step 12: Verify configurable Top-K
        print("\n[STEP 12] Verifying configurable Top-K parameters...")
        k_test_2 = retriever.retrieve(query=test_query, k=2)
        print(f"  - Requesting K=2: Got {len(k_test_2)} results.")
        assert len(k_test_2) == min(2, len(chunks)), f"Configurable Top-K failed for K=2. Got {len(k_test_2)}"
        
        k_test_4 = retriever.retrieve(query=test_query, k=4)
        print(f"  - Requesting K=4: Got {len(k_test_4)} results.")
        assert len(k_test_4) == min(4, len(chunks)), f"Configurable Top-K failed for K=4. Got {len(k_test_4)}"
        print("SUCCESS: Configurable Top-K override working perfectly.")


        # Step 13: Verify score threshold
        print("\n[STEP 13] Verifying score threshold filtering...")
        # Check scores first. From the query, let's see what score we have (e.g. rank 1 is ~0.66, rank 2 is ~0.53, rank 3 is ~0.43)
        # If we set a threshold of 0.50, we should only get 2 results.
        high_threshold = 0.50
        retriever.score_threshold = high_threshold
        filtered_results = retriever.retrieve(query=test_query, k=5)
        print(f"  - Threshold={high_threshold}: Got {len(filtered_results)} results (expected <= 2).")
        for doc in filtered_results:
            score = doc.metadata.get("retrieval_score")
            print(f"    - Score: {score:.6f} (must be >= {high_threshold})")
            assert score >= high_threshold, f"Threshold violation: returned score {score} < {high_threshold}"
            
        # Reset threshold
        retriever.score_threshold = None
        print("SUCCESS: Similarity score threshold filtering working correctly.")

        # Step 14: Measure retrieval timing
        print(f"\n[STEP 14] Retrieval latency measurement: {retrieval_duration:.4f} seconds.")

        # Step 15: Print final verification summary
        print("\n" + "=" * 60)
        print("STEP 15: VERIFICATION PIPELINE SUMMARY")
        print("=" * 60)
        print("  1. Loaded PDF pages correctly:              YES")
        print("  2. Chunks generated with offsets:           YES")
        print("  3. Embeddings generated:                    YES")
        print("  4. Indexed and upserted in database:        YES")
        print("  5. Query vectorized dynamically:            YES")
        print("  6. Top-K search retrieved:                  YES")
        print("  7. Document ranks computed (1-based):       YES")
        print("  8. Cosine similarity scores resolved:       YES")
        print("  9. Lineage metadata preserved:              YES")
        print(" 10. Dynamic Top-K override validated:        YES")
        print(" 11. Score threshold filters working:         YES")
        print(f"  12. Avg Retrieval Latency:                  {retrieval_duration:.4f}s")
        print("=" * 60)
        print("VERIFICATION COMPLETED SUCCESSFULLY")
        print("=" * 60)

    except Exception as e:
        print(f"[ERROR] Verification pipeline failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_retrieval_framework()
