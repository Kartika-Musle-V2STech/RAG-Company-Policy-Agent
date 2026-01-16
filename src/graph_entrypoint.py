"""
LangGraph Studio entrypoint
Initializes and exports the graph for LangGraph Studio/CLI
"""

from src.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
    VECTOR_WEIGHT,
    BM25_WEIGHT,
    TOP_K_VECTOR,
    TOP_K_BM25,
)

from langchain_core.documents import Document


from src.retrieval import VectorStore, BM25KeywordRetriever, HybridRetriever
from src.agents.graph import create_graph
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def initialize_graph():
    """
    Initialize and return the RAG graph for LangGraph Studio.
    """
    logger.info("Initializing graph for LangGraph Studio...")

    # Vector store
    vector_store = VectorStore(
        persist_directory=CHROMA_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
    )
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K_VECTOR})

    raw_docs = vector_store.get_all_documents()

    documents = [
        Document(
            page_content=doc["text"],
            metadata=doc["metadata"],
        )
        for doc in raw_docs
    ]

    bm25_retriever = BM25KeywordRetriever(
        documents=documents,
        top_k=TOP_K_BM25,
    )

    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25_retriever.retriever,
        vector_retriever=vector_retriever,
        bm25_weight=BM25_WEIGHT,
        vector_weight=VECTOR_WEIGHT,
    )

    graph = create_graph(hybrid_retriever)

    logger.info("Graph initialized successfully!")
    return graph


graph = initialize_graph()
