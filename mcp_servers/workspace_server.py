"""MCP server exposing sandboxed workspace file tools and optional Docker command runner."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from tools.sandbox import DockerSandbox
from tools.workspace import DEFAULT_WORKSPACE, WorkspaceToolbox


def create_workspace_server(
    workspace_dir: Path | str = DEFAULT_WORKSPACE,
    enable_sandbox: bool = False,
) -> MCPServer:
    """Create an MCPServer exposing workspace file tools and optional Docker execution."""
    # Note: Interactive approval must happen in the MCP client, not on stdio stdin.
    sandbox = DockerSandbox(workspace_dir=workspace_dir, auto_approve=True) if enable_sandbox else None
    toolbox = WorkspaceToolbox(workspace_dir=workspace_dir, sandbox=sandbox)
    mcp = MCPServer("workspace-tools")

    @mcp.tool()
    def list_files(path: str = ".") -> str:
        """List files and folders inside the workspace."""
        return toolbox.list_files(path=path)

    @mcp.tool()
    def read_file(path: str) -> str:
        """Read a UTF-8 text file from the workspace."""
        return toolbox.read_file(path=path)

    @mcp.tool()
    def write_file(path: str, content: str) -> str:
        """Write or overwrite a text file inside the workspace."""
        return toolbox.write_file(path=path, content=content)

    if enable_sandbox:

        @mcp.tool()
        def run_command(command: str) -> str:
            """Run a shell command inside the isolated Docker sandbox mounted at /workspace."""
            return toolbox.execute("run_command", {"command": command})

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the sandboxed workspace MCP server (stdio)")
    parser.add_argument("--workspace-dir", default=os.getenv("WORKSPACE_DIR", str(DEFAULT_WORKSPACE)))
    parser.add_argument("--sandbox", action="store_true", help="Expose Docker-isolated run_command tool.")
    args = parser.parse_args()

    server = create_workspace_server(
        workspace_dir=args.workspace_dir,
        enable_sandbox=args.sandbox,
    )
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
