"""Phase 5 multi-agent coding assistant CLI (LangGraph + MCP + Hybrid LLMs)."""

from __future__ import annotations

import argparse
import asyncio

from agents import AgentProviders
from graph import run_multi_agent
from llm.client import PROVIDERS
from tools.workspace import DEFAULT_WORKSPACE


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent coding assistant (Phase 5 LangGraph)")
    parser.add_argument("--task", default=None, help="Coding task to plan, implement, and review.")
    parser.add_argument(
        "--workspace-dir",
        default=str(DEFAULT_WORKSPACE),
        help="Target project folder to inspect, edit, and mount into Docker.",
    )
    parser.add_argument("--planner-provider", choices=sorted(PROVIDERS), default="groq")
    parser.add_argument("--docs-provider", choices=sorted(PROVIDERS), default="ollama")
    parser.add_argument("--coder-provider", choices=sorted(PROVIDERS), default="gemini")
    parser.add_argument("--reviewer-provider", choices=sorted(PROVIDERS), default="ollama")
    parser.add_argument("--max-retries", type=int, default=2, help="Max Reviewer -> Coder retry loops.")
    parser.add_argument("--sandbox", dest="sandbox", action="store_true", default=None)
    parser.add_argument("--no-sandbox", dest="sandbox", action="store_false")
    parser.add_argument("--auto-approve", action="store_true")
    parser.add_argument("--no-rag", action="store_true", help="Disable the RAG MCP server.")
    args = parser.parse_args()

    task = args.task or input("Task: ").strip()
    if not task:
        print("No task provided.")
        return

    providers = AgentProviders(
        planner=args.planner_provider,
        docs=args.docs_provider,
        coder=args.coder_provider,
        reviewer=args.reviewer_provider,
    )
    final_state = asyncio.run(
        run_multi_agent(
            task=task,
            providers=providers,
            workspace_dir=args.workspace_dir,
            sandbox=args.sandbox,
            auto_approve=args.auto_approve,
            include_rag=not args.no_rag,
            max_retries=args.max_retries,
        )
    )
    print("\n" + "=" * 60 + "\n" + final_state["final_answer"])


if __name__ == "__main__":
    main()
