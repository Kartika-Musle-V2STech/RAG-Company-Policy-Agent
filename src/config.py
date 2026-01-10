"""Configuration settings for the RAG system"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = Path("data/pdfs")
CHROMA_DIR = DATA_DIR / "chroma_db"
BM25_INDEX_PATH = DATA_DIR / "bm25_index.pkl"

OLLAMA_BASE_URL = "http://localhost:11434"

OLLAMA_MODEL = "gemma2:2b"

TEMPERATURE = 0.0
MAX_TOKENS = 2000

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

TOP_K_VECTOR = 5
TOP_K_BM25 = 3
VECTOR_WEIGHT = 0.6
BM25_WEIGHT = 0.4
RELEVANCE_THRESHOLD = 0.7

CHROMA_COLLECTION_NAME = "company_policies"

MAX_RETRIES = 2
ENABLE_WEB_SEARCH_FALLBACK = False

LOG_LEVEL = "INFO"
