"""Text chunking utilities preserving overlap and clean word boundaries."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A single chunk extracted from a page of text."""

    text: str
    chunk_index: int


def _normalize_text(text: str) -> str:
    """Collapse excessive spaces while preserving paragraph breaks."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    """Split text into overlapping character chunks without breaking words unnecessarily."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    normalized = _normalize_text(text)
    if not normalized:
        return []

    chunks: list[TextChunk] = []
    start = 0
    idx = 0
    length = len(normalized)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on a paragraph, sentence, or whitespace boundary.
            window = normalized[start:end]
            split_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind(" "))
            if split_at > chunk_size // 2:
                end = start + split_at + 1

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(TextChunk(text=piece, chunk_index=idx))
            idx += 1

        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks
