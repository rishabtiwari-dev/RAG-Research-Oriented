import sys
from pathlib import Path

# Add project root directory to path to resolve imports correctly
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.ingestion.loader import DocumentLoaderFactory
from src.chunking import FixedChunker, RecursiveChunker

def test_chunking_strategies():
    """Verifies FixedChunker and RecursiveChunker against sample.pdf documents."""
    sample_pdf_path = project_root / "data" / "raw" / "sample.pdf"
    
    print("=" * 60)
    print("RAG CHUNKING FRAMEWORK VERIFICATION")
    print("=" * 60)
    
    try:
        # Load sample documents
        loader = DocumentLoaderFactory.get_loader(sample_pdf_path)
        documents = loader.load(sample_pdf_path)
        print(f"Loaded {len(documents)} source pages from {sample_pdf_path.name}.\n")

        # Configuration parameters
        chunk_size = 500
        chunk_overlap = 50

        print(f"--- 1. Testing FixedChunker (Size={chunk_size}, Overlap={chunk_overlap}) ---")
        fixed_chunker = FixedChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        fixed_chunks = fixed_chunker.split_documents(documents)
        print(f"-> Created {len(fixed_chunks)} fixed chunks.")
        if fixed_chunks:
            first_chunk = fixed_chunks[0]
            print(f"   First chunk size: {first_chunk.metadata.get('chunk_size')} chars")
            print(f"   Metadata keys:    {list(first_chunk.metadata.keys())}")
            # Ensure text snippet output is Windows console safe
            snippet = first_chunk.page_content[:200].strip().replace('\n', ' ')
            clean_snippet = snippet.encode('ascii', errors='ignore').decode('ascii')
            print(f"   Snippet:          {clean_snippet}...\n")

        print(f"--- 2. Testing RecursiveChunker (Size={chunk_size}, Overlap={chunk_overlap}) ---")
        recursive_chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        recursive_chunks = recursive_chunker.split_documents(documents)
        print(f"-> Created {len(recursive_chunks)} recursive chunks.")
        if recursive_chunks:
            first_chunk = recursive_chunks[0]
            print(f"   First chunk size: {first_chunk.metadata.get('chunk_size')} chars")
            print(f"   Metadata keys:    {list(first_chunk.metadata.keys())}")
            snippet = first_chunk.page_content[:200].strip().replace('\n', ' ')
            clean_snippet = snippet.encode('ascii', errors='ignore').decode('ascii')
            print(f"   Snippet:          {clean_snippet}...\n")

        print("=" * 60)
        print("VERIFICATION COMPLETED SUCCESSFULLY")
        print("=" * 60)

    except Exception as e:
        print(f"[ERROR] Verification failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_chunking_strategies()
