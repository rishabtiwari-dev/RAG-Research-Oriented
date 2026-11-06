import logging
from datetime import datetime, timezone
from typing import List
from sentence_transformers import SentenceTransformer
from src.ingestion.loader import Document
from src.embeddings.base import BaseEmbedder

# Set up logging for reporting issues and timing in embeddings
logger = logging.getLogger(__name__)

class SentenceTransformerEmbedder(BaseEmbedder):
    """Concrete Embedder that generates vector embeddings using SentenceTransformers.

    Implements lazy model loading, configurable batch sizes, embedding normalization,
    and extensive research metadata logging.
    """

    def __init__(
        self, 
        model_name: str = "all-MiniLM-L6-v2", 
        device: str = None, 
        batch_size: int = 32,
        normalize_embeddings: bool = False
    ):
        """Initializes the SentenceTransformerEmbedder.

        Args:
            model_name (str): The name of the model from Hugging Face. Defaults to 'all-MiniLM-L6-v2'.
            device (str): Hardware device to run model on (e.g. 'cuda', 'cpu'). Defaults to auto-select.
            batch_size (int): Size of batches during text encoding. Defaults to 32.
            normalize_embeddings (bool): Whether to normalize the embeddings to unit length (L2 norm). Defaults to False.
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        # Internal model reference for lazy loading
        self._model = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-loaded SentenceTransformer instance.

        Loads model weights from cache/disk only when first required for text encoding,
        preventing high startup latency and memory overhead.

        Returns:
            SentenceTransformer: The loaded model instance.
        """
        if self._model is None:
            logger.info(
                f"[{self.__class__.__name__}] Lazy-loading model '{self.model_name}' "
                f"on device '{self.device or 'default'}'..."
            )
            # This triggers download/loading of the weights
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(
                f"[{self.__class__.__name__}] Model '{self.model_name}' loaded successfully "
                f"on active device: '{self._model.device}'."
            )
        return self._model

    def embed_documents(self, documents: List[Document]) -> List[Document]:
        """Generates and assigns embeddings for a batch of Document objects.

        Args:
            documents (List[Document]): List of documents to embed.

        Returns:
            List[Document]: Standardized documents updated with the 'embedding' metadata tag.
        """
        if not documents:
            logger.info(f"[{self.__class__.__name__}] Received empty document list. Skipping execution.")
            return []

        logger.info(
            f"[{self.__class__.__name__}] Generating embeddings for {len(documents)} document chunk(s) "
            f"using model '{self.model_name}' in batches of {self.batch_size}..."
        )

        # Extract only the text content for model consumption
        texts = [doc.page_content for doc in documents]
        
        # Batch encode texts using configured parameters
        embeddings = self.model.encode(
            texts, 
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True
        )

        embedded_at = datetime.now(timezone.utc).isoformat()
        dimension = embeddings.shape[1] if len(embeddings) > 0 else 0

        # Map each embedding list back to its document's metadata
        for doc, emb in zip(documents, embeddings):
            emb_list = emb.tolist()
            doc.metadata.update({
                "embedding": emb_list,
                "embedding_model": self.model_name,
                "embedding_provider": "sentence-transformers",
                "embedding_dimension": dimension,
                "embedded_at": embedded_at
            })

        logger.info(
            f"[{self.__class__.__name__}] Successfully generated {len(documents)} embedding vector(s) "
            f"of dimension {dimension}."
        )

        return documents

    def embed_query(self, query: str) -> List[float]:
        """Generates a vector embedding for a query string.

        Args:
            query (str): The query string.

        Returns:
            List[float]: A list of floats representing the embedding vector.
        """
        logger.debug(f"[{self.__class__.__name__}] Encoding query text.")
        embedding = self.model.encode(
            query, 
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True
        )
        return embedding.tolist()
