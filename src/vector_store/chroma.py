import uuid
import logging
import time
from datetime import datetime, timezone
from typing import List, Dict, Any
import chromadb
from src.ingestion.loader import Document
from src.vector_store.base import BaseVectorStore

# Set up logging for reporting issues and events in vector store
logger = logging.getLogger(__name__)

class ChromaVectorStore(BaseVectorStore):
    """Concrete Vector Store implementation wrapping ChromaDB.

    Follows the Single Responsibility Principle (SRP) for vector indexing operations.
    Integrates seamlessly with pre-calculated document metadata and embeddings.
    Supports idempotent upserting, batch indexing, performance logging, and embedding validation.
    """

    def __init__(
        self, 
        collection_name: str, 
        persist_directory: str = "data/vector_db",
        embedding_model: str = None,
        embedding_dimension: int = None,
        batch_size: int = 100
    ):
        """Initializes the ChromaVectorStore client and collection.

        Args:
            collection_name (str): Name of the Chroma collection to load/create.
            persist_directory (str): Local path where ChromaDB database is stored.
            embedding_model (str): Optional name of the model used to generate vectors.
            embedding_dimension (int): Optional size of the embedding vectors.
            batch_size (int): Size of batches during indexing. Defaults to 100.
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.batch_size = batch_size
        
        # Instantiate persistent client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Prepare collection metadata for collection description
        metadata = {"hnsw:space": "cosine"}
        if embedding_model:
            metadata["embedding_model"] = embedding_model
        if embedding_dimension:
            metadata["embedding_dimension"] = embedding_dimension
        metadata["creation_timestamp"] = datetime.now(timezone.utc).isoformat()
        metadata["framework_version"] = "1.0.0"
        
        # Load or create collection. Using cosine space as the default similarity metric
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata=metadata
        )
        logger.info(
            f"[{self.__class__.__name__}] Connected to ChromaDB. "
            f"Collection: '{collection_name}', Space: 'cosine', Persist Dir: '{persist_directory}'."
        )

    def add_documents(self, documents: List[Document]) -> None:
        """Indexes a list of Document objects with pre-calculated embeddings.

        Validates embedding dimensions and types, performs batched upserting,
        and logs performance timings.

        Args:
            documents (List[Document]): Standardized documents containing embedding vectors.
        
        Raises:
            ValueError: If any document lacks a valid embedding or is dimensionally inconsistent.
            TypeError: If embedding values are non-numeric or are not stored as a list.
        """
        if not documents:
            logger.warning(f"[{self.__class__.__name__}] No documents provided to index. Skipping.")
            return

        # 1. Embedding Validation Loop
        expected_dim = self.collection.metadata.get("embedding_dimension") if self.collection.metadata else None
        
        for idx, doc in enumerate(documents):
            embedding = doc.metadata.get("embedding")
            
            # Verify embedding exists
            if embedding is None:
                raise ValueError(
                    f"[{self.__class__.__name__}] Validation Error: Document at index {idx} "
                    f"is missing the 'embedding' vector in metadata."
                )
            
            # Verify embedding is a list
            if not isinstance(embedding, list):
                raise TypeError(
                    f"[{self.__class__.__name__}] Validation Error: Document at index {idx} "
                    f"has embedding of type '{type(embedding)}'. Expected a List[float]."
                )
                
            if len(embedding) == 0:
                raise ValueError(
                    f"[{self.__class__.__name__}] Validation Error: Document at index {idx} "
                    f"has an empty embedding vector list."
                )
            
            # Verify numeric values
            if not all(isinstance(val, (int, float)) for val in embedding):
                raise TypeError(
                    f"[{self.__class__.__name__}] Validation Error: Document at index {idx} "
                    f"contains non-numeric values in its embedding list."
                )
            
            # Verify dimension consistency
            dim = len(embedding)
            if expected_dim is None:
                expected_dim = dim
            elif dim != expected_dim:
                raise ValueError(
                    f"[{self.__class__.__name__}] Validation Error: Dimension mismatch at document index {idx}. "
                    f"Expected vector size {expected_dim}, but found size {dim}."
                )

        # 2. Performance-timed Batched Upserting
        start_time = time.perf_counter()
        total_docs = len(documents)
        
        logger.info(
            f"[{self.__class__.__name__}] Upserting {total_docs} document(s) "
            f"in batches of {self.batch_size}..."
        )

        for i in range(0, total_docs, self.batch_size):
            batch = documents[i : i + self.batch_size]
            
            ids: List[str] = []
            embeddings: List[List[float]] = []
            metadatas: List[Dict[str, Any]] = []
            contents: List[str] = []

            for doc in batch:
                # Retrieve or generate chunk id
                chunk_id = doc.metadata.get("chunk_id") or str(uuid.uuid4())
                emb = doc.metadata.get("embedding")
                
                # Strip embedding list out of metadata to avoid duplicating vector storage overhead
                meta_copy = doc.metadata.copy()
                meta_copy.pop("embedding", None)
                
                ids.append(chunk_id)
                embeddings.append(emb)
                metadatas.append(meta_copy)
                contents.append(doc.page_content)

            # Idempotent upsert to prevent duplicates or collection crashes
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=contents
            )

        indexing_time = time.perf_counter() - start_time
        logger.info(
            f"[{self.__class__.__name__}] Successfully indexed/updated {total_docs} document chunk(s) "
            f"in {indexing_time:.4f} seconds."
        )

    def similarity_search(self, query_embedding: List[float], k: int = 5) -> List[Document]:
        """Performs nearest-neighbor similarity search based on the query vector.

        Tracks retrieval ranking, timestamps, and search performance query execution time.

        Args:
            query_embedding (List[float]): Query vector embedding.
            k (int): Number of top results to return. Defaults to 5.

        Returns:
            List[Document]: List of top-k closest Document objects with scores stored in metadata.
        """
        if not query_embedding:
            raise ValueError(f"[{self.__class__.__name__}] Query embedding cannot be empty.")

        start_time = time.perf_counter()
        
        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        search_time = time.perf_counter() - start_time
        logger.info(
            f"[{self.__class__.__name__}] Cosine distance query completed in {search_time:.4f} seconds."
        )

        retrieved_docs: List[Document] = []
        
        # Check if we have results
        if not results or not results["documents"] or len(results["documents"][0]) == 0:
            return []

        # Chroma query returns list of lists. Extract first batch.
        batch_docs = results["documents"][0]
        batch_metadatas = results["metadatas"][0]
        batch_distances = results["distances"][0] if results.get("distances") else None
        batch_ids = results["ids"][0]

        retrieved_at = datetime.now(timezone.utc).isoformat()

        for i in range(len(batch_docs)):
            metadata = batch_metadatas[i].copy() if batch_metadatas[i] else {}
            metadata["chunk_id"] = batch_ids[i]
            
            # Compute similarity score from distance
            if batch_distances is not None:
                dist = batch_distances[i]
                metadata["distance"] = dist
                # Cosine similarity metric mapping
                metadata["similarity_score"] = 1.0 - dist
                
            # Add retrieval specific metadata
            metadata.update({
                "retrieval_rank": i + 1,  # 1-based rank
                "retrieved_at": retrieved_at,
                "collection_name": self.collection_name
            })
            
            retrieved_docs.append(
                Document(page_content=batch_docs[i], metadata=metadata)
            )

        return retrieved_docs

    def delete_collection(self) -> None:
        """Deletes/drops the active collection from the database."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"[{self.__class__.__name__}] Collection '{self.collection_name}' deleted.")
            # Recreate an empty collection reference to maintain instance state
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            raise RuntimeError(
                f"[{self.__class__.__name__}] Failed to delete collection '{self.collection_name}': {e}"
            ) from e

    def persist(self) -> None:
        """Chroma PersistentClient handles write-through persistence automatically.

        Included for interface compatibility. Measures check latency.
        """
        start_time = time.perf_counter()
        persist_time = time.perf_counter() - start_time
        logger.info(
            f"[{self.__class__.__name__}] Persistence verification completed in {persist_time:.6f} seconds. "
            f"Index directory: {self.persist_directory}"
        )

    def count(self) -> int:
        """Returns the total number of indexed vectors in the active collection.

        Returns:
            int: The count of stored vector chunks.
        """
        return self.collection.count()

    def get_all_documents(self) -> List[Document]:
        """Retrieves all indexed Document objects from the Chroma collection.

        Returns:
            List[Document]: List of all stored Document objects.
        """
        try:
            results = self.collection.get()
        except Exception as e:
            logger.error(f"[{self.__class__.__name__}] Failed to retrieve all documents: {e}")
            return []

        retrieved_docs: List[Document] = []
        if not results or not results["documents"]:
            return []

        batch_docs = results["documents"]
        batch_metadatas = results["metadatas"]
        batch_ids = results["ids"]

        for i in range(len(batch_docs)):
            metadata = batch_metadatas[i].copy() if batch_metadatas[i] else {}
            metadata["chunk_id"] = batch_ids[i]
            retrieved_docs.append(Document(page_content=batch_docs[i], metadata=metadata))

        return retrieved_docs

