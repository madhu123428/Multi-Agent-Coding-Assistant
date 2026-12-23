"""Local Ollama embedding client for RAG ingestion and queries."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_EMBED_MODEL = "nomic-embed-text"


class OllamaEmbedder:
    """Computes dense embeddings locally using Ollama's OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.batch_size = batch_size
        self._client = OpenAI(base_url=self.base_url, api_key="ollama")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in resp.data)
        return vectors
