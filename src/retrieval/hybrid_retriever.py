"""
Hybrid retriever combining vector search and BM25
"""

import logging
from typing import List
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRetriever:
    """Hybrid retriever using BM25 keyword + vector search"""

    def __init__(
        self,
        bm25_retriever,
        vector_retriever,
        bm25_weight: float = 0.4,
        vector_weight: float = 0.6,
    ):
        """
        Initialize a hybrid retriever that combines keyword-based (BM25) and semantic (vector) retrieval strategies.
        """
        if abs(bm25_weight + vector_weight - 1.0) > 0.001:
            raise ValueError("Retriever weights must sum to 1.0")

        logger.info(
            "Initializing hybrid retriever (BM25=%s, Vector=%s)",
            bm25_weight,
            vector_weight,
        )

        self.retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[bm25_weight, vector_weight],
        )

    def search(self, query: str) -> List[Document]:
        """
        Execute a hybrid search for the given query.
        """
        logger.info("Hybrid search for query: '%s'", query)
        return self.retriever.invoke(
            query
        )  # does all, bm25 retriever, vector runs, duplicates removed, all
