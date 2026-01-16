"""
Document ingestion pipeline: PDF loading with LlamaParse, chunking, and embedding generation
Uses LlamaParse for intelligent document parsing, LangChain for text splitting, and Ollama for embeddings
"""

import os
import requests
from pathlib import Path
from typing import List, Dict
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_parse import LlamaParse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFLoader:
    """Load and extract text from PDF files using LlamaParse"""

    def __init__(self, pdf_directory: Path, llama_cloud_api_key: str = None):
        self.pdf_directory = pdf_directory

        # Set API key from parameter or environment
        if llama_cloud_api_key:
            os.environ["LLAMA_CLOUD_API_KEY"] = llama_cloud_api_key

        # Initialize LlamaParse with markdown output for better structure preservation
        self.parser = LlamaParse(result_type="markdown")
        logger.info("Initialized LlamaParse with markdown output")

    def load_single_pdf(self, pdf_path: Path) -> List[Dict]:
        """Load a single PDF file and extract its content using LlamaParse."""
        documents = []

        try:
            logger.info("Parsing %s with LlamaParse...", pdf_path.name)

            # LlamaParse returns a list of Document objects
            parsed_docs = self.parser.load_data(str(pdf_path))

            for page_num, doc in enumerate(parsed_docs, start=1):
                text = doc.text

                if not text or not text.strip():
                    logger.warning("Page %d in %s is empty", page_num, pdf_path.name)
                    continue

                documents.append(
                    {
                        "text": text,
                        "metadata": {
                            "source": pdf_path.name,
                            "page": page_num,
                            "file_path": str(pdf_path),
                            "parsed_with": "llamaparse",
                        },
                    }
                )

            logger.info(
                "Successfully parsed %s pages from %s", len(documents), pdf_path.name
            )

        except Exception as e:
            logger.error("Error parsing %s: %s", pdf_path, e)

        return documents

    def load_all_pdfs(self) -> List[Dict]:
        """Load all PDF files from the configured directory."""
        all_documents = []
        pdf_files = list(self.pdf_directory.glob("*.pdf"))

        if not pdf_files:
            logger.error("No PDF files found in %s", self.pdf_directory)
            return []

        logger.info("Found %d PDF files", len(pdf_files))

        for pdf_path in pdf_files:
            docs = self.load_single_pdf(pdf_path)
            all_documents.extend(docs)

        logger.info("Total pages loaded: %d", len(all_documents))
        return all_documents


class TextSplitter:
    """Split documents into chunks optimized for markdown content"""

    def __init__(self, chunk_size, chunk_overlap, separators=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.separators = separators or [
            "\n## ",  # H2 headers
            "\n### ",  # H3 headers
            "\n\n",  # Paragraph breaks
            "\n",  # Line breaks
            ". ",  # Sentences
            " ",  # Words
            "",  # Characters
        ]

    def split_documents(self, documents: List[Dict]) -> List[Dict]:
        """Split documents into smaller chunks using markdown-aware splitting."""
        chunked_docs = []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
        )

        for doc in documents:
            text = doc["text"]
            metadata = doc["metadata"]

            chunks = splitter.split_text(text)

            for idx, chunk in enumerate(chunks):
                chunk_id = (
                    f"{metadata['source']}"
                    f"_page{metadata.get('page', 'na')}"
                    f"_chunk{idx}"
                )

                chunked_docs.append(
                    {
                        "text": chunk,
                        "metadata": {
                            **metadata,
                            "chunk_id": chunk_id,
                            "chunk_index": idx,
                            "total_chunks": len(chunks),
                        },
                    }
                )

        logger.info(
            "Created %d chunks from %d documents", len(chunked_docs), len(documents)
        )
        return chunked_docs


class Embedder:
    """Generate embeddings using Ollama"""

    def __init__(
        self,
        model_name: str = "embeddinggemma",
        base_url: str = "http://localhost:11434",
        timeout: int = 60,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        logger.info("Using Ollama embedding model: %s", model_name)

        test_vec = self.embed_text("ping")
        self.embedding_dim = len(test_vec)
        logger.info("Ollama embedding dimension: %d", self.embedding_dim)

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding vector for a single text string."""
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model_name, "prompt": text},
            timeout=self.timeout,
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama embedding failed ({response.status_code}): {response.text}"
            )

        data = response.json()
        return data["embedding"]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of text strings."""
        embeddings = []

        for i, text in enumerate(texts):
            emb = self.embed_text(text)
            embeddings.append(emb)

            if i == 0:
                logger.info("Confirmed embedding dimension: %d", len(emb))

        return embeddings
