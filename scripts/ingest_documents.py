"""
Main ingestion script: Load PDFs, chunk, embed, and store in vector DB + BM25
Run this script to prepare your data before querying
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    PDF_DIR,
    CHROMA_DIR,
    BM25_INDEX_PATH,
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
)
from src.ingestion import PDFLoader, Embedder
from src.retrieval import VectorStore, BM25Retriever
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Run the complete ingestion pipeline"""

    print("=" * 70)
    print("COMPANY POLICY RAG - DOCUMENT INGESTION PIPELINE")
    print("=" * 70)
    print()

    # ------------------------------------------------------------------
    # [1/5] Load PDFs
    # ------------------------------------------------------------------
    print("[1/5] Loading PDF documents...")
    print(f"      Source: {PDF_DIR}")
    print()

    pdf_loader = PDFLoader(PDF_DIR)
    documents = pdf_loader.load_all_pdfs()

    if not documents:
        logger.error("No documents loaded. Please add PDF files to data/raw_pdfs/")
        return

    print(f"✅ Loaded {len(documents)} pages from PDFs")
    print()

    # ------------------------------------------------------------------
    # [2/5] Semantic chunking (BUFFER-BASED, FIXED)
    # ------------------------------------------------------------------
    print("[2/5] Splitting documents into semantic chunks...")
    print()

    chunked_documents = []
    chunk_counter = 0

    for doc in documents:
        text = doc["text"]
        base_metadata = doc["metadata"]
        current_section = None

        lines = [l.strip() for l in text.split("\n") if l.strip()]
        buffer = []

        for line in lines:
            # Section header
            if line.isupper() or line.endswith(":"):
                if buffer:
                    chunked_documents.append(
                        {
                            "text": f"{current_section}\n{' '.join(buffer)}",
                            "metadata": {
                                **base_metadata,
                                "section": current_section,
                                "type": "content",
                                "chunk_id": f"{base_metadata['source']}_{base_metadata['page']}_{chunk_counter}",
                            },
                        }
                    )
                    chunk_counter += 1
                    buffer = []

                current_section = line
                continue

            buffer.append(line)

            # Flush buffer when meaningful
            if len(" ".join(buffer)) >= 180:
                chunked_documents.append(
                    {
                        "text": f"{current_section}\n{' '.join(buffer)}",
                        "metadata": {
                            **base_metadata,
                            "section": current_section,
                            "type": "content",
                            "chunk_id": f"{base_metadata['source']}_{base_metadata['page']}_{chunk_counter}",
                        },
                    }
                )
                chunk_counter += 1
                buffer = []

        # Flush remaining buffer for the page
        if buffer:
            chunked_documents.append(
                {
                    "text": f"{current_section}\n{' '.join(buffer)}",
                    "metadata": {
                        **base_metadata,
                        "section": current_section,
                        "type": "content",
                        "chunk_id": f"{base_metadata['source']}_{base_metadata['page']}_{chunk_counter}",
                    },
                }
            )
            chunk_counter += 1

    print(f"Created {len(chunked_documents)} semantic chunks")
    print()

    # ------------------------------------------------------------------
    # [3/5] Generate embeddings
    # ------------------------------------------------------------------
    print("[3/5] Generating embeddings...")
    print(f"      Model: {EMBEDDING_MODEL}")
    print()

    embedder = Embedder(model_name=EMBEDDING_MODEL)
    texts = [doc["text"] for doc in chunked_documents]
    embeddings = embedder.embed_batch(texts)

    print(f"Generated {len(embeddings)} embeddings")
    print()

    # ------------------------------------------------------------------
    # [4/5] Store in ChromaDB
    # ------------------------------------------------------------------
    print("[4/5] Storing in ChromaDB...")
    print(f"      Location: {CHROMA_DIR}")
    print(f"      Collection: {CHROMA_COLLECTION_NAME}")
    print()

    vector_store = VectorStore(
        persist_directory=CHROMA_DIR, collection_name=CHROMA_COLLECTION_NAME
    )

    if vector_store.collection.count() > 0:
        print("Resetting existing collection...")
        vector_store.reset_collection()

    vector_store.add_documents(chunked_documents, embeddings)

    print(f"ChromaDB now contains {vector_store.collection.count()} documents")
    print()

    # ------------------------------------------------------------------
    # [5/5] Build BM25 index
    # ------------------------------------------------------------------
    print("[5/5] 🔍 Building BM25 index...")
    print(f"      Location: {BM25_INDEX_PATH}")
    print()

    bm25_retriever = BM25Retriever(documents=chunked_documents)
    bm25_retriever.save_index(BM25_INDEX_PATH)

    print("BM25 index saved")
    print()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("=" * 70)
    print("INGESTION COMPLETE!")
    print("=" * 70)
    print()
    print("Summary:")
    print(f"   • Total pages loaded: {len(documents)}")
    print(f"   • Total chunks created: {len(chunked_documents)}")
    print(f"   • ChromaDB location: {CHROMA_DIR}")
    print(f"   • BM25 index location: {BM25_INDEX_PATH}")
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
