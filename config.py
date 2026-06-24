import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM (the only piece that needs a key, and it's free-tier) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

# --- Embeddings (local, free, no key) ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# --- Vector store (local, free) ---
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "financial_docs")

# --- Retrieval / correction loop ---
TOP_K = int(os.getenv("TOP_K", 6))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 2))

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
