"""
Document ingestion pipeline: PDF loading, chunking, and embedding generation
Uses LangChain for text splitting and sentence-transformers for embeddings
"""

from pypdf import PdfReader
from pathlib import Path
from typing import List, Dict
import logging
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# PDF LOADING
# ============================================================================


class PDFLoader:
    """Load and extract text from PDF files"""

    def __init__(self, pdf_directory: Path):
        self.pdf_directory = pdf_directory

    def load_single_pdf(self, pdf_path: Path) -> List[Dict]:
        """
        Load a single PDF and extract text page by page

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of dicts with page text and metadata
        """
        documents = []

        try:
            reader = PdfReader(pdf_path)
            logger.info(f"Loading {pdf_path.name} ({len(reader.pages)} pages)")

            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()

                # Skip empty pages
                if not text.strip():
                    logger.warning(f"Page {page_num} in {pdf_path.name} is empty")
                    continue

                documents.append(
                    {
                        "text": text,
                        "metadata": {
                            "source": pdf_path.name,
                            "page": page_num,
                            "file_path": str(pdf_path),
                        },
                    }
                )

            logger.info(
                f"Successfully loaded {len(documents)} pages from {pdf_path.name}"
            )

        except Exception as e:
            logger.error(f"Error loading {pdf_path}: {e}")

        return documents

    def load_all_pdfs(self) -> List[Dict]:
        """
        Load all PDFs from the directory

        Returns:
            List of all documents with metadata
        """
        all_documents = []
        pdf_files = list(self.pdf_directory.glob("*.pdf"))

        if not pdf_files:
            logger.error(f"No PDF files found in {self.pdf_directory}")
            return []

        logger.info(f"Found {len(pdf_files)} PDF files")

        for pdf_path in pdf_files:
            docs = self.load_single_pdf(pdf_path)
            all_documents.extend(docs)

        logger.info(f"Total pages loaded: {len(all_documents)}")
        return all_documents


# ============================================================================
# TEXT SPLITTING (Using LangChain)
# ============================================================================


class TextSplitter:
    """Split documents into overlapping chunks using LangChain"""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: List[str] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize LangChain's RecursiveCharacterTextSplitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=separators or ["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

        logger.info(
            f"TextSplitter initialized: chunk_size={chunk_size}, overlap={chunk_overlap}"
        )

    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks using LangChain splitter

        Args:
            text: Input text to split

        Returns:
            List of text chunks
        """
        chunks = self.splitter.split_text(text)
        return chunks

    def split_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Split multiple documents into chunks

        Args:
            documents: List of docs with 'text' and 'metadata'

        Returns:
            List of chunked documents with updated metadata
        """
        chunked_docs = []

        for doc in documents:
            text = doc["text"]
            metadata = doc["metadata"]

            chunks = self.split_text(text)

            for chunk_idx, chunk in enumerate(chunks):
                chunked_doc = {
                    "text": chunk,
                    "metadata": {
                        **metadata,
                        "chunk_id": f"{metadata['source']}_page{metadata['page']}_chunk{chunk_idx}",
                        "chunk_index": chunk_idx,
                        "total_chunks": len(chunks),
                    },
                }
                chunked_docs.append(chunked_doc)

        logger.info(f"Split {len(documents)} documents into {len(chunked_docs)} chunks")
        return chunked_docs


# ============================================================================
# EMBEDDING GENERATION
# ============================================================================


class Embedder:
    """Generate embeddings using sentence-transformers"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text

        Args:
            text: Input text

        Returns:
            Embedding vector as list
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of input texts
            batch_size: Batch size for processing

        Returns:
            List of embedding vectors
        """
        logger.info(f"Generating embeddings for {len(texts)} texts")

        embeddings = self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True
        )

        return embeddings.tolist()
