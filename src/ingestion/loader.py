from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List
import uuid
import pypdf

@dataclass
class Document:
    """Standardized document format representing a text chunk and associated metadata."""
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Utility to convert the document to a dictionary representation."""
        return {
            "page_content": self.page_content,
            "metadata": self.metadata
        }


class BaseLoader(ABC):
    """Abstract Base Class defining the interface for all document loaders.

    Follows the Dependency Inversion Principle (DIP) and Open-Closed Principle (OCP).
    To support a new file format, inherit from this class and implement the `load` method.
    """

    @abstractmethod
    def load(self, file_path: Path) -> List[Document]:
        """Loads and parses a document into standard Document objects.

        Args:
            file_path (Path): The path to the file to be loaded.

        Returns:
            List[Document]: A list of loaded Document objects.
        """
        pass


class PDFLoader(BaseLoader):
    """Concrete loader for PDF documents using the pypdf library.

    Follows Single Responsibility Principle (SRP) for PDF loading.
    Extracts text page-by-page and stores page metadata.
    """

    def load(self, file_path: Path) -> List[Document]:
        """Extracts text page-by-page from a PDF file.

        Args:
            file_path (Path): Absolute or relative path to the PDF file.

        Returns:
            List[Document]: Standardized Document objects (one per page).
        
        Raises:
            FileNotFoundError: If the file does not exist.
            RuntimeError: For general pypdf reading errors.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"[{self.__class__.__name__}] PDF file not found at: {path}")

        documents = []
        try:
            file_size = path.stat().st_size
            loaded_at = datetime.now(timezone.utc).isoformat()
            with open(path, "rb") as f:
                reader = pypdf.PdfReader(f)
                num_pages = len(reader.pages)
                
                for page_idx in range(num_pages):
                    page = reader.pages[page_idx]
                    text = page.extract_text() or ""
                    
                    # Store standardized metadata
                    metadata = {
                        "document_id": str(uuid.uuid4()),
                        "source": str(path.resolve()),
                        "filename": path.name,
                        "file_type": "pdf",
                        "file_size_bytes": file_size,
                        "loaded_at": loaded_at,
                        "page_number": page_idx + 1,
                        "total_pages": num_pages
                    }
                    
                    documents.append(Document(page_content=text, metadata=metadata))
        except Exception as e:
            raise RuntimeError(
                f"[{self.__class__.__name__}] Failed to parse PDF file '{path.name}': {str(e)}"
            ) from e

        return documents


class TextLoader(BaseLoader):
    """Concrete loader for plain text (txt) files.

    Follows Single Responsibility Principle (SRP) for text loading.
    """

    def load(self, file_path: Path) -> List[Document]:
        """Loads content from a plain text file.

        Args:
            file_path (Path): Absolute or relative path to the text file.

        Returns:
            List[Document]: A list containing a single Document object representing the entire file.
        
        Raises:
            FileNotFoundError: If the file does not exist.
            RuntimeError: If reading the file fails.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"[{self.__class__.__name__}] Text file not found at: {path}")

        try:
            file_size = path.stat().st_size
            loaded_at = datetime.now(timezone.utc).isoformat()
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                # Fallback encoding if UTF-8 fails
                content = path.read_text(encoding="latin-1")
        except Exception as e:
            raise RuntimeError(
                f"[{self.__class__.__name__}] Failed to read text file '{path.name}': {str(e)}"
            ) from e

        metadata = {
            "document_id": str(uuid.uuid4()),
            "source": str(path.resolve()),
            "filename": path.name,
            "file_type": "txt",
            "file_size_bytes": file_size,
            "loaded_at": loaded_at,
            "page_number": 1,
            "total_pages": 1
        }
        
        return [Document(page_content=content, metadata=metadata)]


class MarkdownLoader(BaseLoader):
    """Concrete loader for markdown (md) files.

    Inherits loading behavior and follows SRP. Can be extended in the future
    to parse markdown headers into separate metadata attributes.
    """

    def load(self, file_path: Path) -> List[Document]:
        """Loads content from a Markdown file.

        Args:
            file_path (Path): Absolute or relative path to the markdown file.

        Returns:
            List[Document]: A list containing a single Document object representing the file.
        """
        # Under the hood, markdown loading is similar to text loading for raw content extraction.
        # This loader is subclassed to allow file-specific parsing (e.g. metadata extraction from YAML frontmatter) later.
        text_loader = TextLoader()
        try:
            documents = text_loader.load(file_path)
            
            # Ensure correct metadata naming and mark as page 1
            for doc in documents:
                doc.metadata["file_type"] = "md"
        except Exception as e:
            raise RuntimeError(
                f"[{self.__class__.__name__}] Failed to load markdown file '{Path(file_path).name}': {str(e)}"
            ) from e
            
        return documents


class DocumentLoaderFactory:
    """Factory class to instantiate the correct loader based on file extension.

    Follows the Open-Closed Principle (OCP) and Simple Factory Pattern.
    """
    
    _loaders: Dict[str, BaseLoader] = {
        ".pdf": PDFLoader(),
        ".txt": TextLoader(),
        ".md": MarkdownLoader()
    }

    @classmethod
    def get_loader(cls, file_path: Path) -> BaseLoader:
        """Determines the file extension and returns the corresponding concrete loader.

        Args:
            file_path (Path): Path to the target file.

        Returns:
            BaseLoader: A concrete implementation of BaseLoader.

        Raises:
            ValueError: If the file extension is not supported.
        """
        ext = Path(file_path).suffix.lower()
        loader = cls._loaders.get(ext)
        if not loader:
            supported = ", ".join(cls._loaders.keys())
            raise ValueError(
                f"Unsupported file format '{ext}' for file: {file_path}. "
                f"Supported formats: {supported}"
            )
        return loader

    @classmethod
    def register_loader(cls, extension: str, loader: BaseLoader) -> None:
        """Allows dynamic registration of new loaders.

        Ensures OCP compliance by allowing users to register new loaders
        at runtime without modifying the factory class itself.

        Args:
            extension (str): File extension (e.g., '.docx').
            loader (BaseLoader): Concrete loader instance.
        """
        if not extension.startswith("."):
            extension = f".{extension}"
        cls._loaders[extension.lower()] = loader

    @classmethod
    def supported_extensions(cls) -> List[str]:
        """Returns a list of all currently supported file extensions.

        Returns:
            List[str]: Registered extensions in the factory.
        """
        return list(cls._loaders.keys())
