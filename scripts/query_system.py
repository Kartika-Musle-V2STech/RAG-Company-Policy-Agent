"""
Query system script: Test the RAG system with questions
Run this after ingestion to query your company policies
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    CHROMA_DIR,
    BM25_INDEX_PATH,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
    VECTOR_WEIGHT,
    BM25_WEIGHT,
    TOP_K_VECTOR,
    TOP_K_BM25,
)
from src.ingestion import Embedder
from src.retrieval import VectorStore, BM25Retriever, HybridRetriever
from src.agents.graph import create_graph
from src.agents.state import GraphState
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def initialize_rag_system():
    """Initialize the RAG system components"""
    print("Initializing RAG system...")

    embedder = Embedder(model_name=EMBEDDING_MODEL)

    vector_store = VectorStore(
        persist_directory=CHROMA_DIR, collection_name=CHROMA_COLLECTION_NAME
    )

    bm25_retriever = BM25Retriever()
    bm25_retriever.load_index(BM25_INDEX_PATH)

    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        embedder=embedder,
        vector_weight=VECTOR_WEIGHT,
        bm25_weight=BM25_WEIGHT,
    )

    graph = create_graph(hybrid_retriever)

    return graph


def main():
    """Main function"""

    graph = initialize_rag_system()

    print("\n" + "=" * 70)
    print("🤖 COMPANY POLICY RAG - QUERY SYSTEM")
    print("=" * 70)
    print("\nType your questions (or 'quit' to exit)\n")

    while True:
        try:

            question = input("Ask a question (or 'quit'): ").strip()

            if not question:
                continue

            if question.lower() in ["quit", "exit", "q"]:
                print("\n👋 Goodbye!")
                break

            state = {
                "question": question,
                "generation": "",
                "documents": [],
                "retries": 0,
            }

            result = graph.invoke(state)

            print()
            print("📝 ANSWER:")
            print()
            print(f"\n{result['generation']}\n")

            # Display sources
            if result.get("documents"):
                print()
                print("SOURCES:")
                print()
                sources = set()
                for doc in result["documents"]:
                    source = doc["metadata"]["source"]
                    page = doc["metadata"]["page"]
                    sources.add(f"{source} (page {page})")

                for i, source in enumerate(sorted(sources), 1):
                    print(f"{i}. {source}")
                print()

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            import traceback

            traceback.print_exc()
            print()


if __name__ == "__main__":
    main()
