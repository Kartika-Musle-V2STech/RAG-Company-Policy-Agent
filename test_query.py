import sys

sys.path.insert(0, ".")

print("1. Importing modules...")

from langchain_core.documents import Document


from src.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K_VECTOR,
    TOP_K_BM25,
    VECTOR_WEIGHT,
    BM25_WEIGHT,
)
from src.retrieval import VectorStore, BM25KeywordRetriever, HybridRetriever

# 1. Vector store
vector_store = VectorStore(
    persist_directory=CHROMA_DIR,
    collection_name=CHROMA_COLLECTION_NAME,
)

# 2. Vector retriever (THIS LINE IS REQUIRED)
vector_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K_VECTOR})

# 3. Load docs for BM25
raw_docs = vector_store.get_all_documents()

documents = [
    Document(page_content=doc["text"], metadata=doc["metadata"]) for doc in raw_docs
]

# 4. BM25 retriever
bm25_retriever = BM25KeywordRetriever(
    documents=documents,
    top_k=TOP_K_BM25,
)

# 5. Hybrid retriever (NOW it exists)
hybrid_retriever = HybridRetriever(
    bm25_retriever=bm25_retriever.retriever,
    vector_retriever=vector_retriever,
    bm25_weight=BM25_WEIGHT,
    vector_weight=VECTOR_WEIGHT,
)


print("\n✅ Everything works!")
