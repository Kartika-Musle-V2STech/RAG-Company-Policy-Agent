"""
Main ingestion script: Load PDFs, chunk documents, generate embeddings,
and store them in the vector database.

This script prepares data for retrieval at query time.
"""

import sys
from pathlib import Path
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    PDF_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SEPARATORS,
    LLAMA_CLOUD_API_KEY,
)

from src.ingestion import PDFLoader, TextSplitter, Embedder
from src.retrieval import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Run the complete ingestion pipeline"""
    print("COMPANY POLICY RAG - DOCUMENT INGESTION PIPELINE")

    print()

    print("[1/4] Loading PDF documents...")
    print(f"      Source: {PDF_DIR}")
    print()

    pdf_loader = PDFLoader(PDF_DIR, llama_cloud_api_key=LLAMA_CLOUD_API_KEY)
    documents = pdf_loader.load_all_pdfs()

    if not documents:
        logger.error("No documents loaded. Please add PDF files to data/pdfs/")
        return

    print(f"Loaded {len(documents)} pages from PDFs")
    print()

    print("[2/4] Splitting documents into chunks...")
    print()

    splitter = TextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
    )

    chunked_documents = splitter.split_documents(documents)

    if not chunked_documents:
        logger.error("Chunking failed: no chunks produced")
        return

    print(f"Created {len(chunked_documents)} chunks")
    print()

    print("[3/4] Generating embeddings...")
    print(f"      Model: {EMBEDDING_MODEL}")
    print()

    embedder = Embedder(model_name=EMBEDDING_MODEL)

    texts = [doc["text"] for doc in chunked_documents]
    embeddings = embedder.embed_batch(texts)

    print(f"Generated {len(embeddings)} embeddings")
    print()

    print("[4/4] Storing in ChromaDB...")
    print(f"      Location: {CHROMA_DIR}")
    print(f"      Collection: {CHROMA_COLLECTION_NAME}")
    print()

    vector_store = VectorStore(
        persist_directory=CHROMA_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
    )

    if vector_store.collection.count() > 0:
        print("Resetting existing collection...")
        vector_store.reset_collection()

    vector_store.add_documents(chunked_documents, embeddings)

    print(f"ChromaDB now contains {vector_store.collection.count()} documents")
    print()
    print("INGESTION COMPLETE!")
    print()
    print("Summary:")
    print(f"   • Total pages loaded: {len(documents)}")
    print(f"   • Total chunks created: {len(chunked_documents)}")
    print(f"   • ChromaDB location: {CHROMA_DIR}")
    print()

    source_counts = {}
    for doc in chunked_documents:
        source = doc["metadata"]["source"]
        source_counts[source] = source_counts.get(source, 0) + 1

    print("Chunks per document:")
    for source, count in sorted(source_counts.items()):
        print(f"   • {source}: {count} chunks")
    print()

    print("You can now run query_system.py to test the RAG system!")
    print()


if __name__ == "__main__":
    main()
