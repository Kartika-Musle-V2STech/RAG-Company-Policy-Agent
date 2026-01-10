"""
ChromaDB vector store for semantic search
"""
import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """Manage ChromaDB operations for vector search"""

    def __init__(
        self, persist_directory: Path, collection_name: str = "company_policies"
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(persist_directory), settings=Settings(anonymized_telemetry=False)
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Company policy documents for RAG"},
        )

        logger.info(f"Connected to ChromaDB at {persist_directory}")
        logger.info(
            f"Collection '{collection_name}' has {self.collection.count()} documents"
        )

    def add_documents(self, documents: List[Dict], embeddings: List[List[float]]):
        """
        Add documents to ChromaDB

        Args:
            documents: List of dicts with 'text' and 'metadata'
            embeddings: Corresponding embedding vectors
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        ids = [doc["metadata"]["chunk_id"] for doc in documents]
        texts = [doc["text"] for doc in documents]
        metadatas = [doc["metadata"] for doc in documents]

        # Clean metadata for ChromaDB compatibility
        metadatas = [self._clean_metadata(m) for m in metadatas]

        logger.info(f"Adding {len(documents)} documents to ChromaDB")

        # Add in batches to avoid memory issues
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i : i + batch_size]
            batch_texts = texts[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size]

            self.collection.add(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
            )

        logger.info(
            f"Successfully added documents. Total count: {self.collection.count()}"
        )

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Query the vector store

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_metadata: Optional metadata filters

        Returns:
            Query results with documents, metadatas, distances
        """
        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k, where=filter_metadata
        )

        return {
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0],
            "distances": results["distances"][0],
        }

    def delete_collection(self):
        """Delete the entire collection"""
        self.client.delete_collection(name=self.collection_name)
        logger.info(f"Deleted collection '{self.collection_name}'")

    def reset_collection(self):
        """Reset collection (delete and recreate)"""
        self.delete_collection()
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Company policy documents for RAG"},
        )
        logger.info(f"Reset collection '{self.collection_name}'")

    @staticmethod
    def _clean_metadata(metadata: Dict) -> Dict:
        """Clean metadata to ensure ChromaDB compatibility"""
        cleaned = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            else:
                cleaned[key] = str(value)
        return cleaned
