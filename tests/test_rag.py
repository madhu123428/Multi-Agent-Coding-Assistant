"""Offline unit tests for the Phase 3 standalone PDF RAG pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag.chunking import chunk_text


class ChunkingTests(unittest.TestCase):
    def test_empty_or_whitespace_returns_empty_list(self) -> None:
        self.assertEqual(chunk_text("   \n\t  "), [])

    def test_overlap_and_chunk_indices_preserved(self) -> None:
        text = " ".join(f"word{i}" for i in range(120))
        chunks = chunk_text(text, chunk_size=120, overlap=25)
        self.assertGreater(len(chunks), 2)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        # Adjacent chunks should share overlapping content at the boundary.
        tail_words = chunks[0].text.split()[-3:]
        self.assertTrue(any(w in chunks[1].text for w in tail_words))

    def test_invalid_chunk_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=0, overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=100, overlap=100)


class IngestAndRetrieveTests(unittest.TestCase):
    def test_ingest_pdf_and_retrieve_with_citations(self) -> None:
        import pymupdf

        from rag.ingest import delete_pdf, ingest_pdfs
        from rag.retriever import format_context, search_docs

        class FakeEmbedder:
            def embed(self, texts: list[str]) -> list[list[float]]:
                vectors = []
                for t in texts:
                    low = t.lower()
                    vectors.append(
                        [
                            float("rate limit" in low or "100 requests" in low),
                            float("pytest" in low or "coverage" in low),
                            float("postgres" in low or "redis" in low),
                            0.1,
                        ]
                    )
                return vectors

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_dir = root / "pdfs"
            db_dir = root / "chroma"
            pdf_dir.mkdir()

            doc = pymupdf.open()
            p1 = doc.new_page()
            p1.insert_text((72, 72), "API Security Policy\nAll public endpoints must enforce a rate limit of 100 requests per minute.")
            p2 = doc.new_page()
            p2.insert_text((72, 72), "Testing Standards\nEvery module must have pytest unit tests with at least 80% coverage.")
            doc.save(pdf_dir / "policy.pdf")
            doc.close()

            stats = ingest_pdfs(
                pdf_dir=pdf_dir,
                db_dir=db_dir,
                chunk_size=500,
                overlap=50,
                reset=True,
                embedder=FakeEmbedder(),
            )
            self.assertEqual(stats, {"files": 1, "pages": 2, "chunks": 2})

            hits = search_docs(
                "What is the API rate limit?",
                top_k=1,
                db_dir=db_dir,
                embedder=FakeEmbedder(),
            )
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].source, "policy.pdf")
            self.assertEqual(hits[0].page, 1)
            self.assertIn("[policy.pdf p.1]", format_context(hits))

            deleted = delete_pdf("policy.pdf", pdf_dir=pdf_dir, db_dir=db_dir)
            self.assertEqual(deleted, {"deleted": "policy.pdf"})
            self.assertFalse((pdf_dir / "policy.pdf").exists())
            self.assertEqual(
                search_docs("What is the API rate limit?", top_k=1, db_dir=db_dir, embedder=FakeEmbedder()),
                [],
            )


if __name__ == "__main__":
    unittest.main()
