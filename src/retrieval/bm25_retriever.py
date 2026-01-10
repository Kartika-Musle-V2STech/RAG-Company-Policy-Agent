"""
BM25 retriever for keyword based query
"""

from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path
from typing import List, Dict
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BM25Retriever:
    """BM25 retriever"""

    def __init__(self, documents: List[Dict] = None, index_path: Path = None):
        self.documents = documents or []
        self.index_path = index_path
        self.bm25 = None
        self.tokenized_corpus = []

        if documents:
            self._build_index()

    def _preprocess(self, text: str) -> List[str]:
        """Preprocessing tokenization"""
        tokens = text.lower().split()

        tokens = [
            token
            for token in tokens
            if len(token) > 2 and any(c.isalnum() for c in token)
        ]

        return tokens

    def _build_index(self):
        """Build index from documents"""
        logger.info(f"Building BM25 index for {len(self.documents)} documents")

        self.tokenized_corpus = [
            self._preprocess(doc["text"]) for doc in self.documents
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info("BM24 index built successfully")

    def save_index(self, path: Path):
        """Save BM25 index"""
        if self.bm25 is None:
            raise ValueError("No index to save. Build index first")

        index_data = {
            "bm25": self.bm25,
            "documents": self.documents,
            "tokenized_corpus": self.tokenized_corpus,
        }

        with open(path, "wb") as f:
            pickle.dump(index_data, f)

        logger.info(f"BM24 index saved to {path}")

    def load_index(self, path: Path):
        """Load BM25 index from disk"""
        with open(path, "rb") as f:
            index_data = pickle.load(f)

        self.bm25 = index_data["bm25"]
        self.documents = index_data["documents"]
        self.tokenized_corpus = index_data["tokenized_corpus"]

        logger.info(f"BM25 index loaded from {path}")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search using BM25"""

        if self.bm25 is None:
            raise ValueError("Index not built")

        tokenized_query = self._preprocess(query)

        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
            :top_k
        ]

        results = []
        for idx in top_indices:
            doc = self.documents[idx].copy()
            doc["bm25_score"] = float(scores[idx])
            results.append(doc)

        return results
