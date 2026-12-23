"""Retriever and local-only cited Q&A over ingested company PDFs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import chromadb

from llm.client import create_client
from rag.embeddings import OllamaEmbedder
from rag.ingest import COLLECTION_NAME, DEFAULT_CHROMA_DIR, Embedder


@dataclass(frozen=True)
class RetrievedChunk:
    """A single search hit with document and page citation metadata."""

    source: str
    page: int
    chunk_index: int
    distance: float
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.source} p.{self.page}]"


def search_docs(
    query: str,
    top_k: int = 5,
    db_dir: Path | str = DEFAULT_CHROMA_DIR,
    embedder: Embedder | None = None,
) -> list[RetrievedChunk]:
    """Search the local Chroma collection and return ranked chunks with citations."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query must not be empty")

    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_collection(name=COLLECTION_NAME)

    embed_client = embedder or OllamaEmbedder()
    query_vec = embed_client.embed([cleaned])[0]

    result = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    hits: list[RetrievedChunk] = []
    for doc, meta, dist in zip(docs, metas, dists):
        hits.append(
            RetrievedChunk(
                source=str(meta.get("source", "unknown")),
                page=int(meta.get("page", 0)),
                chunk_index=int(meta.get("chunk_index", 0)),
                distance=float(dist),
                text=str(doc),
            )
        )
    return hits


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source/page citations."""
    if not chunks:
        return "No relevant documents found."
    sections = []
    for chunk in chunks:
        sections.append(f"{chunk.citation} (distance={chunk.distance:.3f})\n{chunk.text}")
    return "\n\n---\n\n".join(sections)


def answer_with_local_rag(
    query: str,
    top_k: int = 5,
    db_dir: Path | str = DEFAULT_CHROMA_DIR,
    model: str | None = None,
    embedder: Embedder | None = None,
) -> tuple[str, list[RetrievedChunk]]:
    """Answer a question using retrieved chunks and the local Ollama model only."""
    chunks = search_docs(query=query, top_k=top_k, db_dir=db_dir, embedder=embedder)
    context = format_context(chunks)

    # Confidential PDFs always stay local on Ollama rather than going to external free APIs.
    client, cfg, chosen_model = create_client(provider="ollama", model=model)
    resp = client.chat.completions.create(
        model=chosen_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer strictly using the provided internal document excerpts. "
                    "Cite sources inline using [filename p.N]. If the excerpts do not "
                    "contain the answer, say you could not find it in the docs."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
        extra_body={"options": {"num_ctx": 8192}},
    )
    answer = (resp.choices[0].message.content or "").strip()
    return answer, chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Search ingested company PDFs")
    parser.add_argument("query", help="Search query or question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db-dir", default=str(DEFAULT_CHROMA_DIR))
    parser.add_argument("--ask", action="store_true", help="Synthesize a cited answer via local Ollama.")
    parser.add_argument("--model", default=None, help="Override local Ollama model for --ask.")
    args = parser.parse_args()

    if args.ask:
        answer, hits = answer_with_local_rag(
            query=args.query,
            top_k=args.top_k,
            db_dir=args.db_dir,
            model=args.model,
        )
        print(answer)
        print("\nSources:", ", ".join(dict.fromkeys(h.citation for h in hits)))
    else:
        hits = search_docs(query=args.query, top_k=args.top_k, db_dir=args.db_dir)
        print(format_context(hits))


if __name__ == "__main__":
    main()
