"""
Hybrid retriever combining vector search and BM25
"""

from typing import List, Dict
import logging
from .vector_store import VectorStore
from .bm25_retriever import BM25Retriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combine vector search and BM25 for better retrieval"""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        embedder,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
    ):
        """
        Initialize hybrid retriever

        Args:
            vector_store: VectorStore instance
            bm25_retriever: BM25Retriever instance
            embedder: Embedder instance for query embedding
            vector_weight: Weight for vector search scores
            bm25_weight: Weight for BM25 scores
        """
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.embedder = embedder
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

        # Validate weights
        if not abs(vector_weight + bm25_weight - 1.0) < 0.001:
            logger.warning(f"Weights don't sum to 1.0: {vector_weight} + {bm25_weight}")

    def search(
        self,
        query: str,
        top_k_vector: int = 5,
        top_k_bm25: int = 3,
        final_top_k: int = 5,
    ) -> List[Dict]:
        """
        Hybrid search combining vector and BM25 results

        Args:
            query: Search query
            top_k_vector: Number of results from vector search
            top_k_bm25: Number of results from BM25
            final_top_k: Final number of results to return

        Returns:
            List of top documents with combined scores
        """
        logger.info(f"Hybrid search for query: '{query}'")

        # 1. Vector search
        query_embedding = self.embedder.embed_text(query)
        vector_results = self.vector_store.query(
            query_embedding=query_embedding, top_k=top_k_vector
        )

        # 2. BM25 search
        bm25_results = self.bm25_retriever.search(query, top_k=top_k_bm25)

        # 3. Combine and normalize scores
        combined_scores = {}

        # Process vector results (convert distance to similarity)
        for i, (doc, metadata, distance) in enumerate(
            zip(
                vector_results["documents"],
                vector_results["metadatas"],
                vector_results["distances"],
            )
        ):
            chunk_id = metadata["chunk_id"]
            # Convert distance to similarity (lower distance = higher similarity)
            similarity = 1 / (1 + distance)

            combined_scores[chunk_id] = {
                "text": doc,
                "metadata": metadata,
                "vector_score": similarity * self.vector_weight,
                "bm25_score": 0.0,
            }

        # Process BM25 results
        max_bm25_score = (
            max([r["bm25_score"] for r in bm25_results]) if bm25_results else 1.0
        )

        for result in bm25_results:
            chunk_id = result["metadata"]["chunk_id"]
            normalized_bm25 = (
                result["bm25_score"] / max_bm25_score if max_bm25_score > 0 else 0
            )

            if chunk_id in combined_scores:
                combined_scores[chunk_id]["bm25_score"] = (
                    normalized_bm25 * self.bm25_weight
                )
            else:
                combined_scores[chunk_id] = {
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "vector_score": 0.0,
                    "bm25_score": normalized_bm25 * self.bm25_weight,
                }

        # Calculate final scores and sort
        final_results = []
        for chunk_id, scores in combined_scores.items():
            final_score = scores["vector_score"] + scores["bm25_score"]
            final_results.append(
                {
                    "text": scores["text"],
                    "metadata": scores["metadata"],
                    "score": final_score,
                    "vector_score": scores["vector_score"],
                    "bm25_score": scores["bm25_score"],
                }
            )

        # Sort by final score and return top-k
        final_results.sort(key=lambda x: x["score"], reverse=True)

        logger.info(f"Retrieved {len(final_results[:final_top_k])} documents")

        return final_results[:final_top_k]
