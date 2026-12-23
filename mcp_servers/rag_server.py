"""MCP server exposing the local PDF RAG retriever over stdio."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from rag.ingest import DEFAULT_CHROMA_DIR, DEFAULT_PDF_DIR
from rag.retriever import format_context, search_docs


def create_rag_server(
    pdf_dir: Path | str = DEFAULT_PDF_DIR,
    db_dir: Path | str = DEFAULT_CHROMA_DIR,
) -> MCPServer:
    """Create an MCPServer exposing local PDF search and listing tools."""
    pdf_root = Path(pdf_dir)
    db_root = Path(db_dir)
    mcp = MCPServer("company-rag")

    @mcp.tool()
    def search_company_docs(query: str, top_k: int = 5) -> str:
        """Search ingested company PDFs locally and return relevant excerpts with [filename p.N] citations."""
        hits = search_docs(query=query, top_k=top_k, db_dir=db_root)
        return format_context(hits)

    @mcp.tool()
    def list_company_docs() -> str:
        """List available company PDF documents in the knowledge base."""
        if not pdf_root.exists():
            return "(no pdf directory found)"
        pdfs = sorted(p.name for p in pdf_root.glob("*.pdf"))
        return "\n".join(pdfs) if pdfs else "(no PDFs found)"

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local PDF RAG MCP server (stdio)")
    parser.add_argument("--pdf-dir", default=os.getenv("RAG_PDF_DIR", str(DEFAULT_PDF_DIR)))
    parser.add_argument("--db-dir", default=os.getenv("RAG_DB_DIR", str(DEFAULT_CHROMA_DIR)))
    args = parser.parse_args()

    server = create_rag_server(pdf_dir=args.pdf_dir, db_dir=args.db_dir)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
