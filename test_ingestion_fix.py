import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

# Add project root to path
sys.path.append("/home/v2stech/Desktop/RAG Project")

try:
    print("Testing imports...")
    from src.ingestion import PDFLoader, TextSplitter, Embedder

    print("Imports successful!")

    print("Testing instantiation...")
    # Mock dependencies
    loader = PDFLoader(Path("."), use_vision=False)
    splitter = TextSplitter()
    embedder = Embedder()
    print("Instantiation successful!")

    print("Checking methods...")
    assert hasattr(loader, "load_all_pdfs")
    assert hasattr(splitter, "split_documents")
    assert hasattr(embedder, "embed_batch")
    print("Method checks successful!")

    print("VERIFICATION PASSED")

except Exception as e:
    print(f"VERIFICATION FAILED: {e}")
    sys.exit(1)
