"""Docs/RAG agent: queries internal company PDFs via MCP using a local model."""

from __future__ import annotations

from typing import Any, Callable

from agent import _run_loop_async
from agents.schemas import filter_tool_schemas
from tools.mcp_client import MCPClientManager

DOCS_TOOLS = {"search_company_docs", "list_company_docs"}

DOCS_SYSTEM_PROMPT = (
    "You are the Docs/RAG specialist agent. Use search_company_docs and list_company_docs "
    "to find exact requirements from internal company PDFs. Always preserve [filename p.N] "
    "citations and summarize the relevant rules concisely for the Coder and Reviewer agents."
)


async def run_docs_agent(
    task: str,
    instructions: list[str],
    mcp_client: MCPClientManager,
    provider: str = "ollama",
    model: str | None = None,
    max_steps: int = 5,
    verbose: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """Run the Docs/RAG worker with only RAG MCP tools."""
    schemas = filter_tool_schemas(mcp_client.schemas(), DOCS_TOOLS)
    if not schemas:
        return "No RAG MCP tools are available."

    prompt = (
        f"Original user request:\n{task}\n\n"
        "Your assigned documentation lookup steps:\n"
        + "\n".join(f"- {step}" for step in instructions)
        + "\n\nUse search_company_docs and report the exact rules with [filename p.N] citations."
    )
    return await _run_loop_async(
        task=prompt,
        provider=provider,
        model=model,
        schemas=schemas,
        call_tool_fn=mcp_client.call_tool,
        max_steps=max_steps,
        verbose=verbose,
        label="[docs-agent]",
        system_prompt=DOCS_SYSTEM_PROMPT,
        on_event=on_event,
    )
