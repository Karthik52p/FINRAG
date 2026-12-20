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
TOP_K = int(os.getenv("TOP_K", 6))  # kept for compatibility; graph.py now uses FETCH_K / RERANK_TOP_N
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 1))  # was 2; each retry costs LLM calls

# --- Local reranker (replaces per-chunk LLM grading, costs 0 LLM calls) ---
FETCH_K = int(os.getenv("FETCH_K", 12))            # candidates pulled from Chroma
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", 6))   # chunks sent to the LLM
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", 0.0))  # lower (e.g. -3) if good chunks get dropped

# --- Local answer verification (0 LLM calls): NLI entailment + citation validation ---
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
NLI_MIN_ENTAILMENT = float(os.getenv("NLI_MIN_ENTAILMENT", 0.5))  # lower if correct claims get flagged
REQUIRE_SENTENCE_CITATION = os.getenv("REQUIRE_SENTENCE_CITATION", "false").lower() == "true"

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
