import unittest
import math
import sys
from pathlib import Path

# Ensure project root is in python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.ingestion.loader import Document
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.rrf import compute_rrf
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.factory import RetrieverFactory
from src.retrieval.dense import DenseRetriever
from src.embeddings.factory import EmbeddingFactory
from src.vector_store.factory import VectorStoreFactory

class MockVectorStore:
    """Mock VectorStore for isolated unit testing of BM25 and RRF."""
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.deleted = False

    def add_documents(self, documents):
        self.docs.extend(documents)

    def get_all_documents(self):
        return self.docs

    def similarity_search(self, query_embedding, k=5):
        # Return first k docs for testing mock
        return self.docs[:k]

    def delete_collection(self):
        self.deleted = True
        self.docs = []

    def persist(self):
        pass

    def count(self):
        return len(self.docs)


class TestHybridRetrieval(unittest.TestCase):
    def setUp(self):
        # Create a set of sample documents for testing keyword vs semantic search
        self.doc1 = Document(
            page_content="Python is a high-level programming language used extensively in data science and machine learning.",
            metadata={"chunk_id": "doc1", "filename": "python.pdf", "page_number": 1}
        )
        self.doc2 = Document(
            page_content="FastAPI is a modern, fast (high-performance) web framework for building APIs with Python.",
            metadata={"chunk_id": "doc2", "filename": "fastapi.pdf", "page_number": 1}
        )
        self.doc3 = Document(
            page_content="ChromaDB is a database designed specifically to store and retrieve high-dimensional vector embeddings.",
            metadata={"chunk_id": "doc3", "filename": "chroma.pdf", "page_number": 1}
        )
        self.doc4 = Document(
            page_content="RAG systems augment language generation by retrieving context documents prior to generating answers.",
            metadata={"chunk_id": "doc4", "filename": "rag.pdf", "page_number": 1}
        )
        
        self.corpus = [self.doc1, self.doc2, self.doc3, self.doc4]
        self.mock_store = MockVectorStore(self.corpus)

    def test_bm25_tokenization_and_indexing(self):
        retriever = BM25Retriever(vector_store=self.mock_store)
        retriever.rebuild_corpus()
        
        self.assertEqual(retriever.num_docs, 4)
        self.assertAlmostEqual(retriever.avgdl, sum(len(retriever._tokenize(d.page_content)) for d in self.corpus) / 4)
        
        # Test term frequencies for self.doc1
        self.assertEqual(retriever.doc_freqs[0].get("python"), 1)
        self.assertEqual(retriever.doc_freqs[0].get("language"), 1)
        
        # Test document frequency mapping
        self.assertEqual(retriever.term_df.get("python"), 2)  # doc1, doc2
        self.assertEqual(retriever.term_df.get("chromadb"), 1)  # doc3

    def test_bm25_retrieval_ranking(self):
        retriever = BM25Retriever(vector_store=self.mock_store, top_k=2)
        
        # Querying "python web framework" should score doc2 highest because of framework + fastapi + python
        results = retriever.retrieve("python web framework")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].metadata["chunk_id"], "doc2")
        self.assertEqual(results[0].metadata["retriever_name"], "BM25Retriever")
        self.assertTrue(results[0].metadata["retrieval_score"] > 0)
        
        # Verify scores are stored and ranks are sequential
        self.assertEqual(results[0].metadata["retrieval_rank"], 1)
        self.assertEqual(results[1].metadata["retrieval_rank"], 2)

    def test_rrf_combination(self):
        # Run 1: dense mock ranked as [doc1, doc2]
        run1 = [
            Document(page_content=self.doc1.page_content, metadata={"chunk_id": "doc1", "retriever_name": "Dense"}),
            Document(page_content=self.doc2.page_content, metadata={"chunk_id": "doc2", "retriever_name": "Dense"})
        ]
        # Run 2: bm25 mock ranked as [doc2, doc3]
        run2 = [
            Document(page_content=self.doc2.page_content, metadata={"chunk_id": "doc2", "retriever_name": "BM25"}),
            Document(page_content=self.doc3.page_content, metadata={"chunk_id": "doc3", "retriever_name": "BM25"})
        ]
        
        # RRF Calculation check (k = 60):
        # doc1: 1/(60+1) = 1/61 = 0.01639
        # doc2: 1/(60+2) + 1/(60+1) = 1/62 + 1/61 = 0.01613 + 0.01639 = 0.03252
        # doc3: 1/(60+2) = 1/62 = 0.01613
        # Expected rank order: doc2, doc1, doc3
        fused = compute_rrf([run1, run2], rrf_k=60, top_k=3)
        
        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0].metadata["chunk_id"], "doc2")
        self.assertEqual(fused[1].metadata["chunk_id"], "doc1")
        self.assertEqual(fused[2].metadata["chunk_id"], "doc3")
        
        # Verify RRF score propagation
        self.assertAlmostEqual(fused[0].metadata["rrf_score"], (1/61 + 1/62))
        self.assertAlmostEqual(fused[1].metadata["rrf_score"], 1/61)
        self.assertAlmostEqual(fused[2].metadata["rrf_score"], 1/62)

    def test_retrieval_factory(self):
        # Build vector store and embedder using standard test factories
        vs = VectorStoreFactory.get_vector_store(
            provider="chroma",
            collection_name="factory_test_col",
            persist_directory="data/vector_db"
        )
        embedder = EmbeddingFactory.get_embedder(
            "sentence-transformers",
            model_name="all-MiniLM-L6-v2"
        )
        
        # Expose factory construction for all three retrieval methods
        dense = RetrieverFactory.get_retriever("dense", vector_store=vs, embedder=embedder, top_k=3)
        self.assertIsInstance(dense, DenseRetriever)
        
        bm25 = RetrieverFactory.get_retriever("bm25", vector_store=vs, top_k=3)
        self.assertIsInstance(bm25, BM25Retriever)
        
        hybrid = RetrieverFactory.get_retriever("hybrid", vector_store=vs, embedder=embedder, top_k=3)
        self.assertIsInstance(hybrid, HybridRetriever)
        self.assertIsInstance(hybrid.dense_retriever, DenseRetriever)
        self.assertIsInstance(hybrid.bm25_retriever, BM25Retriever)

    def test_edge_cases(self):
        retriever = BM25Retriever(vector_store=self.mock_store)
        
        # Case 1: Empty query
        self.assertEqual(retriever.retrieve(""), [])
        self.assertEqual(retriever.retrieve("   "), [])
        
        # Case 2: Out of vocabulary words (should return empty list or lowest scoring docs)
        results = retriever.retrieve("xyzabcqwe")
        self.assertEqual(results, [])
        
        # Case 3: Empty vector store
        empty_store = MockVectorStore([])
        empty_retriever = BM25Retriever(vector_store=empty_store)
        self.assertEqual(empty_retriever.retrieve("python"), [])


if __name__ == "__main__":
    unittest.main()
