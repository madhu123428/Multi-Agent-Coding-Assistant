"""Unit and live stdio integration tests for Phase 4 MCP servers and client."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools.mcp_client import (
    MCPClientManager,
    MCPServerSpec,
    build_default_mcp_specs,
    mcp_tool_to_openai_schema,
)


class MCPClientTests(unittest.TestCase):
    def test_converts_mcp_tool_to_openai_schema(self) -> None:
        fake_tool = SimpleNamespace(
            name="search_company_docs",
            description="Search company PDFs",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        schema = mcp_tool_to_openai_schema(fake_tool)
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "search_company_docs")
        self.assertEqual(schema["function"]["parameters"]["required"], ["query"])

    def test_live_stdio_discovery_and_tool_calls(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                ws = Path(tmpdir)
                specs = build_default_mcp_specs(
                    workspace_dir=ws,
                    enable_sandbox=True,
                    include_rag=True,
                )
                async with MCPClientManager(
                    specs,
                    auto_approve=False,
                    approval_fn=lambda _name, _args: False,
                ) as client:
                    names = set(client.tool_names())
                    self.assertEqual(
                        names,
                        {
                            "list_files",
                            "read_file",
                            "write_file",
                            "run_command",
                            "search_company_docs",
                            "list_company_docs",
                        },
                    )

                    write_res = await client.call_tool(
                        "write_file",
                        {"path": "note.txt", "content": "hello from mcp"},
                    )
                    self.assertIn("Wrote 14 chars", write_res)

                    read_res = await client.call_tool("read_file", {"path": "note.txt"})
                    self.assertEqual(read_res, "hello from mcp")

                    pdfs = await client.call_tool("list_company_docs", {})
                    self.assertIn("security_policy.pdf", pdfs)

                    rejected = await client.call_tool("run_command", {"command": "echo hi"})
                    self.assertIn("Command rejected by user.", rejected)

        asyncio.run(_run())

    def test_duplicate_tool_names_raise(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                spec1 = MCPServerSpec(
                    name="ws1",
                    command=sys.executable,
                    args=["-m", "mcp_servers.workspace_server", "--workspace-dir", tmpdir],
                )
                spec2 = MCPServerSpec(
                    name="ws2",
                    command=sys.executable,
                    args=["-m", "mcp_servers.workspace_server", "--workspace-dir", tmpdir],
                )
                with self.assertRaises(ValueError):
                    async with MCPClientManager([spec1, spec2]):
                        pass

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
