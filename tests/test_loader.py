import sys
from pathlib import Path

# Append the project root directory to sys.path to allow imports from src/
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.ingestion.loader import DocumentLoaderFactory

def verify_loader():
    """Ingestion module verification script to load sample.pdf and print its details."""
    sample_pdf_path = project_root / "data" / "raw" / "sample.pdf"
    
    print("=" * 60)
    print("RAG INGESTION MODULE VERIFICATION")
    print("=" * 60)
    print(f"Target PDF Path: {sample_pdf_path}")
    
    try:
        # Retrieve the appropriate loader using the factory mapping
        loader = DocumentLoaderFactory.get_loader(sample_pdf_path)
        print(f"Instantiated Loader: {loader.__class__.__name__}\n")
        
        # Load the document pages
        documents = loader.load(sample_pdf_path)
        
        # Print number of documents loaded
        print(f"Verification Results:")
        print(f"-> Total pages loaded: {len(documents)}\n")
        
        # Iterate over all loaded pages and print their metadata and content snippets
        for doc in documents:
            print(f"--- Document Page {doc.metadata.get('page_number')} ---")
            print(f"File Name:                 {doc.metadata.get('filename')}")
            print(f"Page Number:               {doc.metadata.get('page_number')}")
            print(f"Total Pages in Source:     {doc.metadata.get('total_pages')}")
            
            # Print first 300 characters of the page content
            # Clean newlines and non-ASCII characters to prevent console encoding crashes on Windows
            raw_snippet = doc.page_content[:300].strip().replace('\n', ' ')
            snippet = raw_snippet.encode('ascii', errors='ignore').decode('ascii')
            print(f"Content Snippet (300ch):   {snippet}...")
            print("-" * 60)
            
    except FileNotFoundError as fnf_error:
        print(f"[ERROR] File not found: {fnf_error}")
    except ValueError as val_error:
        print(f"[ERROR] Factory resolution error: {val_error}")
    except RuntimeError as run_error:
        print(f"[ERROR] Runtime failure: {run_error}")
    except Exception as e:
        print(f"[ERROR] Unexpected critical failure: {e}")

if __name__ == "__main__":
    verify_loader()
