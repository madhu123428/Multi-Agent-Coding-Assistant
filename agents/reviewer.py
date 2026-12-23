"""Reviewer agent: inspects workspace output against the task, docs, and tests."""

from __future__ import annotations

import asyncio
import json

from agents.schemas import ReviewVerdict, structured_chat
from tools.mcp_client import MCPClientManager

REVIEWER_SYSTEM_PROMPT = (
    "You are a grounded Reviewer agent.\n"
    "Evaluate the output strictly against what the User task and Plan goal actually asked for:\n"
    "- If the task is read-only (e.g. summarize, explain, or inspect files), DO NOT ask for code edits, "
    "extra docstrings, or new unit tests—set approved=true if the Coder's answer accurately matches the files.\n"
    "- If the task asks to write or fix code, verify that the requested behavior, retrieved company docs "
    "(if any), and tests are actually satisfied.\n"
    "- Only report concrete issues you directly observed in the Workspace snapshot or Coder summary.\n\n"
    "Respond ONLY with a valid JSON object matching the ReviewVerdict schema."
)


async def _collect_workspace_snapshot(mcp_client: MCPClientManager, max_files: int = 10) -> str:
    """Read key files from the workspace over MCP for review context."""
    listing = await mcp_client.call_tool("list_files", {"path": "."})
    if listing == "(empty)":
        return "(workspace is empty)"

    chunks = [f"Workspace files:\n{listing}"]
    skip = {".pytest_cache", "__pycache__", ".git", "rate_limit_note.txt"}
    file_names = [
        line.strip()
        for line in listing.splitlines()
        if line.strip() and not line.strip().endswith("/") and line.strip() not in skip
    ][:max_files]

    for fname in file_names:
        try:
            content = await mcp_client.call_tool("read_file", {"path": fname})
            chunks.append(f"=== {fname} ===\n{content[:3000]}")
        except Exception as exc:
            chunks.append(f"=== {fname} ===\n[error reading: {exc}]")

    return "\n\n".join(chunks)


async def run_reviewer(
    task: str,
    plan_goal: str,
    docs_notes: str,
    coder_summary: str,
    mcp_client: MCPClientManager,
    provider: str = "ollama",
    model: str | None = None,
) -> ReviewVerdict:
    """Inspect workspace files via MCP and return a Pydantic-validated ReviewVerdict."""
    snapshot = await _collect_workspace_snapshot(mcp_client)
    schema_hint = json.dumps(ReviewVerdict.model_json_schema(), indent=2)

    user_prompt = (
        f"User task:\n{task}\n\n"
        f"Plan goal:\n{plan_goal}\n\n"
        f"Company docs notes:\n{docs_notes}\n\n"
        f"Coder summary:\n{coder_summary}\n\n"
        f"Workspace snapshot:\n{snapshot}\n\n"
        f"Output JSON matching this schema:\n{schema_hint}"
    )
    return await asyncio.to_thread(
        structured_chat,
        ReviewVerdict,
        REVIEWER_SYSTEM_PROMPT,
        user_prompt,
        provider,
        model,
    )
