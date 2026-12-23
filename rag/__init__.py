"""Standalone local PDF RAG package."""

from __future__ import annotations

from typing import Any

__all__ = [
    "COLLECTION_NAME",
    "DEFAULT_CHROMA_DIR",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_PDF_DIR",
    "OllamaEmbedder",
    "RetrievedChunk",
    "TextChunk",
    "answer_with_local_rag",
    "chunk_text",
    "delete_pdf",
    "format_context",
    "ingest_pdfs",
    "search_docs",
]


def __getattr__(name: str) -> Any:
    if name in {"TextChunk", "chunk_text"}:
        from rag import chunking

        return getattr(chunking, name)
    if name in {"DEFAULT_EMBED_MODEL", "OllamaEmbedder"}:
        from rag import embeddings

        return getattr(embeddings, name)
    if name in {"COLLECTION_NAME", "DEFAULT_CHROMA_DIR", "DEFAULT_PDF_DIR", "delete_pdf", "ingest_pdfs"}:
        from rag import ingest

        return getattr(ingest, name)
    if name in {"RetrievedChunk", "answer_with_local_rag", "format_context", "search_docs"}:
        from rag import retriever

        return getattr(retriever, name)
    raise AttributeError(f"module 'rag' has no attribute {name!r}")
