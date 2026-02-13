"""
Configuration file for the RAG application
"""

import os

# Disable ChromaDB telemetry to prevent "capture() takes 1 positional argument but 3 were given" error
os.environ["CHROMA_TELEMETRY_ENABLED"] = "False"

# Vector Database Configuration
VECTOR_DB_PATH = "./chroma_db"
COLLECTION_NAME = "rag_documents"

# Embedding Model Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, fast embedding model

# LLM Configuration (Hugging Face Transformers)
# Use a lightweight model that can run on CPU
# Options: "TinyLlama/TinyLlama-1.1B-Chat-v1", "google/flan-t5-base", etc.


LLM_MODEL = os.getenv("LLM_MODEL", "google/flan-t5-base")
# LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7


# OpenAI Configuration
USE_OPENAI = os.getenv("USE_OPENAI", "False").lower() == "true"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Chunk Configuration
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# Retrieval Configuration
TOP_K_RESULTS = 2

# Supported file types
SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".docx", ".md"]
