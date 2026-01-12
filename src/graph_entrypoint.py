"""
LangGraph Studio entrypoint
Initializes and exports the graph for LangGraph Studio/CLI
"""

from src.config import (
    CHROMA_DIR,
    BM25_INDEX_PATH,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
    VECTOR_WEIGHT,
    BM25_WEIGHT,
)
from src.ingestion import Embedder
from src.retrieval import VectorStore, BM25Retriever, HybridRetriever
from src.agents.graph import create_graph
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def initialize_graph():
    """
    Initialize and return the RAG graph for LangGraph Studio

    Returns:
        Compiled LangGraph
    """
    logger.info("Initializing graph for LangGraph Studio...")

    # Initialize components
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

    # Create and return graph
    graph = create_graph(hybrid_retriever)

    logger.info("Graph initialized successfully!")

    return graph


# Export graph instance
graph = initialize_graph()
