"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


def _get_int_env(name: str, default: int, minimum: int = 1) -> int:
    """Read an integer from the environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc

    if value < minimum:
        if minimum == 0:
            raise ValueError(f"{name} must be zero or greater.")

        raise ValueError(f"{name} must be at least {minimum}.")

    return value


@dataclass(frozen=True)
class Settings:
    """Runtime settings for ingestion, retrieval, and generation."""

    openai_api_key: str | None
    chunk_size: int = 1000
    chunk_overlap: int = 200
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    chroma_persist_directory: str = "./chroma_db"
    chroma_collection_name: str = "docqa"


settings = Settings(
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    chunk_size=_get_int_env("CHUNK_SIZE", 1000),
    chunk_overlap=_get_int_env("CHUNK_OVERLAP", 200, minimum=0),
    embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    chroma_persist_directory=os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db"),
    chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "docqa"),
)


OPENAI_API_KEY = settings.openai_api_key
CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap
EMBEDDING_MODEL = settings.embedding_model
LLM_MODEL = settings.llm_model
CHROMA_PERSIST_DIRECTORY = settings.chroma_persist_directory
CHROMA_COLLECTION_NAME = settings.chroma_collection_name


def require_openai_api_key() -> str:
    """Return the OpenAI API key or raise a helpful configuration error."""
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file before querying documents."
        )

    return settings.openai_api_key
