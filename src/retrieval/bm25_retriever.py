"""
BM25 retriever for keyword based query
"""

import logging
from typing import List
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BM25KeywordRetriever:
    """Class for BM25"""

    def __init__(self, documents: List[Document], top_k: int = 5):
        if not documents:
            raise ValueError("BM25 requires at least one document")

        logger.info("Initializing BM25 retrieve with %d documents", len(documents))

        self.top_k = top_k
        self.retriever = BM25Retriever.from_documents(
            documents
        )  # performs all operations
        self.retriever.k = top_k

    def search(self, query: str) -> List[Document]:
        """query string returns a list of documents"""

        logger.info("BM25 search for query: '%s'", query)
        return self.retriever.invoke(
            query
        )  # imp, does all tokenize query, compute score
