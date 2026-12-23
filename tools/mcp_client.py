"""MCP stdio client manager that discovers tools and adapts them to OpenAI schemas."""

from __future__ import annotations

import asyncio
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from rag.ingest import DEFAULT_CHROMA_DIR, DEFAULT_PDF_DIR
from tools.workspace import DEFAULT_WORKSPACE

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class MCPServerSpec:
    """Launch specification for a local stdio MCP server."""

    name: str
    command: str
    args: list[str]
    env: dict[str, str] | None = None
    cwd: Path | str = REPO_ROOT


def mcp_tool_to_openai_schema(tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool definition into an OpenAI function-calling schema."""
    raw_schema = getattr(tool, "input_schema", None)
    if raw_schema is None:
        raw_schema = getattr(tool, "inputSchema", None)
    parameters = dict(raw_schema or {})
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or f"MCP tool '{tool.name}'",
            "parameters": parameters,
        },
    }


def _extract_tool_output(result: Any) -> str:
    """Extract plain text from an MCP CallToolResult."""
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        parts.append(text if text is not None else str(block))

    body = "\n".join(parts).strip() or "(no output)"
    is_err = bool(getattr(result, "is_error", False) or getattr(result, "isError", False))
    if is_err and not body.startswith("Error:"):
        return f"Error: {body}"
    return body


class MCPClientManager:
    """Manages stdio MCP server connections, tool discovery, and guarded execution."""

    def __init__(
        self,
        specs: list[MCPServerSpec],
        protected_tools: set[str] | None = None,
        auto_approve: bool = False,
        approval_fn: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.specs = specs
        self.protected_tools = protected_tools if protected_tools is not None else {"run_command"}
        self.auto_approve = auto_approve
        self._approval_fn = approval_fn or self._prompt_user
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._tool_routes: dict[str, ClientSession] = {}
        self._schemas: list[dict[str, Any]] = []

    @staticmethod
    def _prompt_user(tool_name: str, arguments: dict[str, Any]) -> bool:
        reply = input(f"[approve] Run via MCP `{tool_name}({arguments})`? [y/N]: ").strip().lower()
        return reply in {"y", "yes"}

    async def __aenter__(self) -> MCPClientManager:
        await self._stack.__aenter__()
        try:
            for spec in self.specs:
                params = StdioServerParameters(
                    command=spec.command,
                    args=spec.args,
                    env=spec.env,
                    cwd=str(spec.cwd),
                )
                read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
                await session.initialize()
                self._sessions[spec.name] = session

                listed = await session.list_tools()
                for tool in listed.tools:
                    if tool.name in self._tool_routes:
                        raise ValueError(f"Duplicate MCP tool name '{tool.name}' across servers")
                    self._tool_routes[tool.name] = session
                    self._schemas.append(mcp_tool_to_openai_schema(tool))
        except Exception:
            await self._stack.aclose()
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._stack.aclose()

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI function schemas discovered from all connected MCP servers."""
        return list(self._schemas)

    def tool_names(self) -> list[str]:
        """Return discovered MCP tool names in registration order."""
        return [s["function"]["name"] for s in self._schemas]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Invoke a discovered MCP tool by name with optional client-side approval."""
        session = self._tool_routes.get(name)
        if session is None:
            raise ValueError(f"Unknown MCP tool: {name}")

        if name in self.protected_tools and not self.auto_approve:
            approved = await asyncio.to_thread(self._approval_fn, name, arguments)
            if not approved:
                return "Command rejected by user. Do not retry this command; stop or proceed without running it."

        result = await session.call_tool(name, arguments=arguments)
        return _extract_tool_output(result)


def build_default_mcp_specs(
    workspace_dir: Path | str = DEFAULT_WORKSPACE,
    enable_sandbox: bool = False,
    include_rag: bool = True,
    pdf_dir: Path | str = DEFAULT_PDF_DIR,
    db_dir: Path | str = DEFAULT_CHROMA_DIR,
) -> list[MCPServerSpec]:
    """Build stdio launch specs for the built-in workspace and RAG MCP servers."""
    ws_args = ["-m", "mcp_servers.workspace_server", "--workspace-dir", str(workspace_dir)]
    if enable_sandbox:
        ws_args.append("--sandbox")

    specs = [
        MCPServerSpec(
            name="workspace-tools",
            command=sys.executable,
            args=ws_args,
        )
    ]
    if include_rag:
        specs.append(
            MCPServerSpec(
                name="company-rag",
                command=sys.executable,
                args=[
                    "-m",
                    "mcp_servers.rag_server",
                    "--pdf-dir",
                    str(pdf_dir),
                    "--db-dir",
                    str(db_dir),
                ],
            )
        )
    return specs
