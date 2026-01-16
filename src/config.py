"""Configuration settings for the RAG system"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = Path("data/pdfs")
CHROMA_DIR = DATA_DIR / "chroma_db"

LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")


OLLAMA_BASE_URL = "http://localhost:11434"

OLLAMA_MODEL = "gemma2:2b"

TEMPERATURE = 0.0
MAX_TOKENS = 2000
NUM_PREDICT = 200

EMBEDDING_MODEL = "embeddinggemma:latest"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

TOP_K_VECTOR = 5
TOP_K_BM25 = 3
VECTOR_WEIGHT = 0.6
BM25_WEIGHT = 0.4
RELEVANCE_THRESHOLD = 0.6

CHROMA_COLLECTION_NAME = "company_policies"

MAX_RETRIES = 2
ENABLE_WEB_SEARCH_FALLBACK = False

LOG_LEVEL = "INFO"
