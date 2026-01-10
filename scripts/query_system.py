"""
Entry point to query the RAG system
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.graph import create_graph
from src.agents.state import GraphState
from src.retrieval import VectorStore, BM25Retriever, HybridRetriever
from src.ingestion import Embedder
from src.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    BM25_INDEX_PATH,
    EMBEDDING_MODEL,
    VECTOR_WEIGHT,
    BM25_WEIGHT,
)


def main():
    print("Initializing RAG system...")

    embedder = Embedder(EMBEDDING_MODEL)

    vector_store = VectorStore(
        persist_directory=CHROMA_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
    )

    bm25 = BM25Retriever()
    bm25.load_index(BM25_INDEX_PATH)

    retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25,
        embedder=embedder,
        vector_weight=VECTOR_WEIGHT,
        bm25_weight=BM25_WEIGHT,
    )

    graph = create_graph(retriever)

    while True:
        question = input("\nAsk a question (or 'quit'): ").strip()
        if question.lower() in {"quit", "exit"}:
            break

        state = GraphState(
            question=question,
            documents=[],
            generation="",
            retries=0,
        )

        result = graph.invoke(state)
        print("\nANSWER:\n", result["generation"])


if __name__ == "__main__":
    main()
