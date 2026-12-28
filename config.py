import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class Settings:
    # Environment
    ENV = os.getenv("ENV", "development").lower()  # 'development' or 'production'

    # Project Paths
    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / "data"
    DOCUMENTS_DIR = DATA_DIR / "documents"
    VECTOR_DB_DIR = DATA_DIR / "vector_store"

    # Ingestion & Chunking
    CHUNK_SIZE = 600  # Target characters/tokens per chunk
    CHUNK_OVERLAP = 100  # Overlap between adjacent chunks
    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
    SYNC_INTERVAL_MINUTES = int(os.getenv("SYNC_INTERVAL_MINUTES", "0"))  # 0 disables background auto-sync

    # Embedding Model (runs locally, free of charge)
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    # Retrieval
    TOP_K = int(os.getenv("TOP_K", "3"))
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.40"))

    # LLM Settings
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock").lower()  # Options: 'gemini', 'anthropic', 'openai', 'mock'
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Beta Security & Rate Limiting
    BETA_API_KEY = os.getenv("BETA_API_KEY", "")  # When set, protected endpoints require X-API-Key or Bearer token
    ALLOWED_ORIGINS = [
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:8000,http://127.0.0.1:8000,http://localhost:8501,http://127.0.0.1:8501"
        ).split(",")
        if origin.strip()
    ]
    RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))

    # Production AWS Mapping Variables (Illustrative)
    AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
    OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "https://search-rag-demo.us-east-1.es.amazonaws.com")
    OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "rag-knowledge-index")
    S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "rag-document-ingestion-bucket")


settings = Settings()

# Ensure standard directories exist
settings.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
settings.VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
