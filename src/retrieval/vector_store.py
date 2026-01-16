"""
ChromaDB vector store for semantic search
"""

import chromadb
import logging
from src.ingestion import Embedder
from src.config import EMBEDDING_MODEL
from langchain_core.documents import Document
from langchain_core.runnables import Runnable
from chromadb.config import Settings
from pathlib import Path
from typing import List, Dict, Optional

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
            path=str(persist_directory),
            settings=Settings(anonymized_telemetry=False),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Company policy documents for RAG"},
        )

        logger.info("Connected to ChromaDB at %s", persist_directory)
        logger.info(
            "Collection '%s' has %d documents", collection_name, self.collection.count()
        )

    def get_count(self) -> int:
        """Get the number of documents in the collection"""
        return self.collection.count()

    def get_all_documents(self) -> List[Dict]:
        """
        Fetch all stored documents and metadata from ChromaDB.
        Used to build BM25 at query time.
        """
        results = self.collection.get(include=["documents", "metadatas"])

        documents = []
        for text, metadata in zip(results["documents"], results["metadatas"]):
            documents.append(
                {
                    "text": text,
                    "metadata": metadata,
                }
            )

        logger.info("Fetched %d documents from ChromaDB", len(documents))
        return documents

    def as_retriever(self, search_kwargs: Dict):  # Need 4 spaces here
        """
        Return a LangChain-compatible retriever interface
        backed by this VectorStore.
        """
        top_k = search_kwargs.get("k", 5)

        class _VectorRetriever(Runnable):
            def __init__(self, store, k):
                super().__init__()
                self.store = store
                self.k = k

            def invoke(self, query: str, _config=None):
                """
                Retrieve documents relevant to the query.

                Args:
                    query: The query string to search for.
                    _config: Optional configuration for the runnable.

                Returns:
                    List[Document]: A list of retrieved documents.
                """
                embedder = Embedder(model_name=EMBEDDING_MODEL)
                query_embedding = embedder.embed_text(query)

                results = self.store.query(
                    query_embedding=query_embedding,
                    top_k=self.k,
                )

                docs = []
                for text, metadata in zip(results["documents"], results["metadatas"]):
                    docs.append(
                        Document(
                            page_content=text,
                            metadata=metadata,
                        )
                    )

                return docs

        return _VectorRetriever(self, top_k)

    def add_documents(self, documents: List[Dict], embeddings: List[List[float]]):
        """
        Add documents and their embeddings to the ChromaDB collection.

        Args:
            documents (List[Dict]): List of dictionaries containing document text and metadata.
                                  Each dictionary must have 'text' and 'metadata' keys.
            embeddings (List[List[float]]): List of embedding vectors corresponding to the documents.

        Raises:
            ValueError: If the number of documents does not match the number of embeddings.
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        ids = [doc["metadata"]["chunk_id"] for doc in documents]
        texts = [doc["text"] for doc in documents]
        metadatas = [doc["metadata"] for doc in documents]

        metadatas = [self._clean_metadata(m) for m in metadatas]

        logger.info("Adding %d documents to ChromaDB", len(documents))

        batch_size = 100
        for i in range(0, len(ids), batch_size):
            self.collection.add(
                ids=ids[i : i + batch_size],
                documents=texts[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        logger.info(
            "Successfully added documents. Total count: %d", self.collection.count()
        )

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None,
    ) -> Dict:
        """query function"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata,
        )

        return {
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0],
            "distances": results["distances"][0],
        }

    def get_count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()

    def delete_collection(self):
        """Function to delete collection"""

        self.client.delete_collection(name=self.collection_name)
        logger.info("Deleted collection '%s'", self.collection_name)

    def reset_collection(self):
        """reset collection function"""
        self.delete_collection()
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Company policy documents for RAG"},
        )
        logger.info("Reset collection '%s'", self.collection_name)

    @staticmethod
    def _clean_metadata(metadata: Dict) -> Dict:
        cleaned = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            else:
                cleaned[key] = str(value)
        return cleaned
