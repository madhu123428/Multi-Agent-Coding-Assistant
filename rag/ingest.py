"""Standalone PDF ingestion pipeline using PyMuPDF, Ollama embeddings, and Chroma."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Protocol

import chromadb
import pymupdf

from rag.chunking import chunk_text
from rag.embeddings import OllamaEmbedder

DEFAULT_PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "pdfs"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
COLLECTION_NAME = "company_docs"


class Embedder(Protocol):
    """Protocol for embedding providers used by ingestion and retrieval."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, text) pairs from a PDF file."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((page_idx, text))
    return pages


def ingest_pdfs(
    pdf_dir: Path | str = DEFAULT_PDF_DIR,
    db_dir: Path | str = DEFAULT_CHROMA_DIR,
    chunk_size: int = 1000,
    overlap: int = 150,
    reset: bool = False,
    embedder: Embedder | None = None,
) -> dict[str, int]:
    """Parse PDFs in pdf_dir, chunk by page, embed locally, and upsert into Chroma."""
    pdf_root = Path(pdf_dir)
    db_root = Path(db_dir)
    db_root.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(pdf_root.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_root}")

    client = chromadb.PersistentClient(path=str(db_root))
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    embed_client = embedder or OllamaEmbedder()
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    total_pages = 0

    for pdf_path in pdf_files:
        pages = extract_pdf_pages(pdf_path)
        total_pages += len(pages)
        for page_num, text in pages:
            for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
                ids.append(f"{pdf_path.name}::p{page_num}::c{chunk.chunk_index}")
                documents.append(chunk.text)
                metadatas.append(
                    {
                        "source": pdf_path.name,
                        "page": page_num,
                        "chunk_index": chunk.chunk_index,
                    }
                )

    if documents:
        embeddings = embed_client.embed(documents)
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    return {
        "files": len(pdf_files),
        "pages": total_pages,
        "chunks": len(documents),
    }


def delete_pdf(
    filename: str,
    pdf_dir: Path | str = DEFAULT_PDF_DIR,
    db_dir: Path | str = DEFAULT_CHROMA_DIR,
) -> dict[str, str]:
    """Delete a PDF from pdf_dir and remove its indexed chunks from Chroma."""
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename or not safe_name.lower().endswith(".pdf"):
        raise ValueError("Invalid PDF filename")

    pdf_root = Path(pdf_dir)
    target = pdf_root / safe_name
    if not target.is_file():
        raise FileNotFoundError(f"PDF not found: {safe_name}")

    target.unlink()

    db_root = Path(db_dir)
    if db_root.exists():
        client = chromadb.PersistentClient(path=str(db_root))
        try:
            collection = client.get_collection(name=COLLECTION_NAME)
            collection.delete(where={"source": safe_name})
        except Exception:
            pass

    return {"deleted": safe_name}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into local Chroma vector DB")
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR))
    parser.add_argument("--db-dir", default=str(DEFAULT_CHROMA_DIR))
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--reset", action="store_true", help="Drop existing collection before ingesting.")
    args = parser.parse_args()

    stats = ingest_pdfs(
        pdf_dir=args.pdf_dir,
        db_dir=args.db_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        reset=args.reset,
    )
    print(
        f"Ingested {stats['chunks']} chunks from {stats['pages']} pages "
        f"across {stats['files']} PDF(s) into {args.db_dir}."
    )


if __name__ == "__main__":
    main()
