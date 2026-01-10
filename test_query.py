import sys
sys.path.insert(0, '.')

print("1. Importing modules...")
from src.config import CHROMA_DIR, BM25_INDEX_PATH, EMBEDDING_MODEL
from src.ingestion import Embedder
from src.retrieval import VectorStore, BM25Retriever, HybridRetriever

print("2. Loading embedder...")
embedder = Embedder(model_name=EMBEDDING_MODEL)

print("3. Loading vector store...")
vector_store = VectorStore(persist_directory=CHROMA_DIR)

print("4. Loading BM25...")
bm25_retriever = BM25Retriever()
bm25_retriever.load_index(BM25_INDEX_PATH)

print("5. Creating hybrid retriever...")
hybrid_retriever = HybridRetriever(
    vector_store=vector_store,
    bm25_retriever=bm25_retriever,
    embedder=embedder
)

print("6. Testing search...")
results = hybrid_retriever.search("holiday policy", final_top_k=2)
print(f"Found {len(results)} results")
print(results[0]["text"][:200])

print("\n✅ Everything works!")

