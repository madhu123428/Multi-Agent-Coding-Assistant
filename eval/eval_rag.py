"""Sample internal PDF generator and 20-question RAG retrieval evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from rag.ingest import DEFAULT_CHROMA_DIR, DEFAULT_PDF_DIR, ingest_pdfs
from rag.retriever import search_docs

SAMPLE_DOCUMENTS: dict[str, list[str]] = {
    "security_policy.pdf": [
        (
            "ACME Engineering Security Policy - Page 1: Authentication & Secrets\n\n"
            "1. API Keys and Secrets\n"
            "All service credentials must be loaded from environment variables or a secrets manager. "
            "Hardcoding API keys, JWT secrets, or database passwords in source files is strictly prohibited.\n\n"
            "2. Token Expiration\n"
            "Access tokens (JWT) must expire within 15 minutes. Refresh tokens must be rotated on every use "
            "and expire after 7 days of inactivity."
        ),
        (
            "ACME Engineering Security Policy - Page 2: Rate Limiting & Input Validation\n\n"
            "3. API Rate Limiting\n"
            "Public endpoints must enforce a sliding-window rate limit of 100 requests per minute per IP address. "
            "Authenticated endpoints allow up to 600 requests per minute per user ID, returning HTTP 429 with "
            "a Retry-After header when exceeded.\n\n"
            "4. Input Validation & PII Logging\n"
            "All external request payloads must be validated with strict schemas (such as Pydantic). "
            "Application logs must never record passwords, authorization headers, or customer SSNs."
        ),
    ],
    "coding_standards.pdf": [
        (
            "ACME Python Coding Standards - Page 1: Style & Error Handling\n\n"
            "1. Type Hints & Docstrings\n"
            "All public functions and classes must include Python type annotations and a concise docstring. "
            "Functions should remain small with shallow nesting and early returns.\n\n"
            "2. Exception Handling\n"
            "Never use bare 'except:' clauses. Catch specific exceptions and raise domain errors with "
            "clear context messages."
        ),
        (
            "ACME Python Coding Standards - Page 2: Testing & Code Review\n\n"
            "3. Unit Testing Requirements\n"
            "Every new feature or bug fix requires automated pytest tests covering happy paths and edge cases. "
            "Minimum line coverage target for backend modules is 85 percent.\n\n"
            "4. Pull Request Checklist\n"
            "PRs must pass linting, unit tests, and include updated documentation before merging to main."
        ),
    ],
    "architecture_overview.pdf": [
        (
            "ACME Platform Architecture - Page 1: Services & Data Layer\n\n"
            "1. Service Boundaries\n"
            "The API gateway runs on FastAPI and delegates long-running tasks to background workers via Redis queues. "
            "Direct cross-service database queries are disallowed; services communicate over internal REST or gRPC.\n\n"
            "2. Primary Storage\n"
            "PostgreSQL 16 is the system of record for transactional data. All schema migrations must use Alembic."
        ),
        (
            "ACME Platform Architecture - Page 2: Caching & Observability\n\n"
            "3. Caching Policy\n"
            "Read-heavy catalog endpoints use Redis with a default TTL of 300 seconds and explicit cache invalidation on writes.\n\n"
            "4. Observability\n"
            "Every HTTP service must emit structured JSON logs with a X-Request-ID correlation header and expose "
            "a /healthz readiness endpoint."
        ),
    ],
}


@dataclass(frozen=True)
class RagEvalCase:
    """Single retrieval test case expecting a specific source PDF, page, and keyword."""

    question: str
    expected_source: str
    expected_page: int
    expected_keyword: str


RAG_EVAL_CASES: list[RagEvalCase] = [
    RagEvalCase("How should service credentials and API keys be stored?", "security_policy.pdf", 1, "environment variables"),
    RagEvalCase("Are hardcoded database passwords allowed in source code?", "security_policy.pdf", 1, "prohibited"),
    RagEvalCase("What is the expiration time for JWT access tokens?", "security_policy.pdf", 1, "15 minutes"),
    RagEvalCase("How long do refresh tokens remain valid after inactivity?", "security_policy.pdf", 1, "7 days"),
    RagEvalCase("What rate limit applies to public API endpoints?", "security_policy.pdf", 2, "100 requests"),
    RagEvalCase("What HTTP status code and header should rate-limited requests return?", "security_policy.pdf", 2, "429"),
    RagEvalCase("What is the rate limit for authenticated users?", "security_policy.pdf", 2, "600 requests"),
    RagEvalCase("Which sensitive fields must never appear in application logs?", "security_policy.pdf", 2, "passwords"),
    RagEvalCase("Are bare except blocks allowed in Python code?", "coding_standards.pdf", 1, "bare"),
    RagEvalCase("What is required on all public Python functions and classes?", "coding_standards.pdf", 1, "type annotations"),
    RagEvalCase("What testing framework is required for backend modules?", "coding_standards.pdf", 2, "pytest"),
    RagEvalCase("What is the minimum test coverage percentage for backend modules?", "coding_standards.pdf", 2, "85"),
    RagEvalCase("What checks must pass before merging a pull request to main?", "coding_standards.pdf", 2, "linting"),
    RagEvalCase("Which web framework powers the API gateway?", "architecture_overview.pdf", 1, "FastAPI"),
    RagEvalCase("How are long-running tasks delegated to background workers?", "architecture_overview.pdf", 1, "Redis queues"),
    RagEvalCase("Are services allowed to query another service's database directly?", "architecture_overview.pdf", 1, "disallowed"),
    RagEvalCase("Which database and migration tool are used for transactional data?", "architecture_overview.pdf", 1, "Alembic"),
    RagEvalCase("What is the default Redis cache TTL for catalog endpoints?", "architecture_overview.pdf", 2, "300 seconds"),
    RagEvalCase("Which HTTP header is required for log correlation?", "architecture_overview.pdf", 2, "X-Request-ID"),
    RagEvalCase("What health check endpoint must every HTTP service expose?", "architecture_overview.pdf", 2, "/healthz"),
]


def create_sample_pdfs(pdf_dir: Path | str = DEFAULT_PDF_DIR) -> list[Path]:
    """Write the 3 sample internal company PDFs into pdf_dir."""
    root = Path(pdf_dir)
    root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename, pages in SAMPLE_DOCUMENTS.items():
        path = root / filename
        doc = pymupdf.open()
        for body in pages:
            page = doc.new_page()
            rect = pymupdf.Rect(54, 54, page.rect.width - 54, page.rect.height - 54)
            page.insert_textbox(rect, body, fontsize=11)
        doc.save(path)
        doc.close()
        created.append(path)
    return created


def evaluate_retrieval(top_k: int = 3, db_dir: Path | str = DEFAULT_CHROMA_DIR) -> tuple[int, float]:
    """Run the 20 retrieval questions and compute Hit@K and Mean Reciprocal Rank."""
    hits_at_k = 0
    mrr_sum = 0.0

    for idx, case in enumerate(RAG_EVAL_CASES, start=1):
        results = search_docs(case.question, top_k=top_k, db_dir=db_dir)
        rank = None
        for pos, hit in enumerate(results, start=1):
            if (
                hit.source == case.expected_source
                and hit.page == case.expected_page
                and case.expected_keyword.lower() in hit.text.lower()
            ):
                rank = pos
                break

        if rank is not None:
            hits_at_k += 1
            mrr_sum += 1.0 / rank
            print(f"[PASS @{rank}] Q{idx:02d}: {case.question} -> {case.expected_source} p.{case.expected_page}")
        else:
            got = ", ".join(h.citation for h in results) or "(none)"
            print(
                f"[FAIL]    Q{idx:02d}: {case.question} "
                f"(expected {case.expected_source} p.{case.expected_page}, got {got})"
            )

    mrr = mrr_sum / len(RAG_EVAL_CASES)
    print(f"\nHit@{top_k}: {hits_at_k}/{len(RAG_EVAL_CASES)} | MRR: {mrr:.3f}")
    return hits_at_k, mrr


def main() -> None:
    parser = argparse.ArgumentParser(description="Create sample PDFs, ingest, and evaluate RAG retrieval")
    parser.add_argument("--setup", action="store_true", help="Generate sample PDFs and ingest into Chroma.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR))
    parser.add_argument("--db-dir", default=str(DEFAULT_CHROMA_DIR))
    args = parser.parse_args()

    if args.setup:
        files = create_sample_pdfs(args.pdf_dir)
        stats = ingest_pdfs(pdf_dir=args.pdf_dir, db_dir=args.db_dir, reset=True)
        print(f"Created {len(files)} sample PDFs and ingested {stats['chunks']} chunks.\n")

    hits, _ = evaluate_retrieval(top_k=args.top_k, db_dir=args.db_dir)
    raise SystemExit(0 if hits >= 18 else 1)


if __name__ == "__main__":
    main()
