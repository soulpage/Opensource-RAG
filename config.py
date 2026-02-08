"""
Configuration file for the RAG application
"""
import os

# Vector Database Configuration
VECTOR_DB_PATH = "./chroma_db"
COLLECTION_NAME = "rag_documents"

# Embedding Model Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, fast embedding model

# LLM Configuration (Hugging Face Transformers)
# Use a lightweight model that can run on CPU
# Options: "google/flan-t5-base", "TinyLlama/TinyLlama-1.1B-Chat-v1", "microsoft/phi-2", etc.
LLM_MODEL = os.getenv("LLM_MODEL", "google/flan-t5-base")  # Default model, can be changed
MAX_NEW_TOKENS = 512  # Maximum tokens to generate
TEMPERATURE = 0.7  # Sampling temperature

# Chunk Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval Configuration
TOP_K_RESULTS = 3

# Supported file types
SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".docx", ".md"]

