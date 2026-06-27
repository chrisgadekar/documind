"""Central configuration for DocuMind, loaded from environment / .env."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # Storage
    chroma_dir: str = str(DATA_DIR / "chroma")
    upload_dir: str = str(DATA_DIR / "uploads")
    collection_name: str = "documind"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4

    # OCR fallback for scanned / image-only PDFs
    ocr_enabled: bool = True
    ocr_dpi: int = 150
    ocr_max_pages: int = 60  # safety cap on slow CPU OCR per upload

    # LLM provider: "ollama" (free/local, default) | "openai_compatible"
    llm_provider: str = "ollama"

    # Ollama (free, local)
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Generic OpenAI-compatible endpoint (e.g. Groq free tier) — optional
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_api_key: str = ""
    openai_model: str = "llama-3.1-8b-instant"


settings = Settings()

Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
