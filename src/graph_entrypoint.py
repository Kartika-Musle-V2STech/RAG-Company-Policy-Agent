import logging

from src.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    BM25_INDEX_PATH,
    EMBEDDING_MODEL,
    VECTOR_WEIGHT,
    BM25_WEIGHT,
)
from src.ingestion import Embedder
from src.retrieval import VectorStore, BM25Retriever, HybridRetriever
from src.agents.graph import create_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def initialize_graph():
    logger.info("Initializing LangGraph CLI graph...")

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

    return create_graph(retriever)


graph = initialize_graph()
