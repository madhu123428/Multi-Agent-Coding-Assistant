"""Coder agent: implements code and runs tests using workspace and Docker MCP tools."""

from __future__ import annotations

from typing import Any, Callable

from agent import _run_loop_async
from agents.schemas import filter_tool_schemas
from tools.mcp_client import MCPClientManager

CODER_TOOLS = {"list_files", "read_file", "write_file", "run_command"}

CODER_SYSTEM_PROMPT = (
    "You are the Coder specialist agent working inside /workspace. "
    "Use list_files, read_file, write_file, and (when available) run_command in the Docker sandbox "
    "to implement clean, concise, tested code (with type hints and brief docstrings). Follow any "
    "retrieved company policy rules and address any Reviewer feedback before reporting a concise "
    "summary of files changed and test results."
)


async def run_coder_agent(
    task: str,
    instructions: list[str],
    docs_notes: str,
    review_feedback: str,
    mcp_client: MCPClientManager,
    provider: str = "gemini",
    model: str | None = None,
    max_steps: int = 14,
    verbose: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """Run the Coder worker with only workspace/sandbox MCP tools."""
    schemas = filter_tool_schemas(mcp_client.schemas(), CODER_TOOLS)
    if not schemas:
        return "No workspace MCP tools are available."

    sections = [f"Original user request:\n{task}"]
    if instructions:
        sections.append("Assigned coding steps:\n" + "\n".join(f"- {s}" for s in instructions))
    if docs_notes and docs_notes != "No internal docs lookup needed.":
        sections.append(f"Relevant company documentation:\n{docs_notes}")
    if review_feedback:
        sections.append(f"Reviewer feedback to fix from previous attempt:\n{review_feedback}")

    return await _run_loop_async(
        task="\n\n".join(sections),
        provider=provider,
        model=model,
        schemas=schemas,
        call_tool_fn=mcp_client.call_tool,
        max_steps=max_steps,
        verbose=verbose,
        label="[coder-agent]",
        system_prompt=CODER_SYSTEM_PROMPT,
        on_event=on_event,
    )
