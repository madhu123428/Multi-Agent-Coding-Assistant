"""Sandboxed workspace file tools and OpenAI function-calling schemas."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tools.sandbox import DockerSandbox

DEFAULT_WORKSPACE = Path(__file__).resolve().parent.parent / "workspace"
MAX_READ_CHARS = 12_000


class WorkspaceToolbox:
    """File inspection, editing, and optional sandboxed execution restricted to a workspace."""

    def __init__(
        self,
        workspace_dir: Path | str = DEFAULT_WORKSPACE,
        sandbox: DockerSandbox | None = None,
    ) -> None:
        self.workspace_dir = Path(os.path.realpath(workspace_dir))
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._sandbox = sandbox
        self._handlers: dict[str, Any] = {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "write_file": self.write_file,
        }
        if sandbox is not None:
            self._handlers["run_command"] = sandbox.run_command

    def _safe_path(self, relative_path: str) -> Path:
        """Resolve a path and verify it stays inside the workspace root."""
        if not relative_path:
            relative_path = "."
        candidate = Path(os.path.realpath(self.workspace_dir / relative_path))
        root_str = str(self.workspace_dir)
        cand_str = str(candidate)
        if os.path.commonpath([root_str, cand_str]) != root_str:
            raise ValueError(f"Path '{relative_path}' escapes workspace boundary")
        return candidate

    def list_files(self, path: str = ".") -> str:
        """List files and folders inside a workspace directory."""
        target = self._safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        entries = []
        for item in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if item.name == ".gitkeep":
                continue
            entries.append(f"{item.name}/" if item.is_dir() else item.name)
        return "\n".join(entries) if entries else "(empty)"

    def read_file(self, path: str) -> str:
        """Read a UTF-8 text file from the workspace."""
        target = self._safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is a directory, not a file: {path}")

        content = target.read_text(encoding="utf-8")
        if len(content) > MAX_READ_CHARS:
            return (
                content[:MAX_READ_CHARS]
                + f"\n... [truncated {len(content) - MAX_READ_CHARS} chars]"
            )
        return content

    def write_file(self, path: str, content: str) -> str:
        """Write UTF-8 text content to a file inside the workspace."""
        target = self._safe_path(path)
        if target == self.workspace_dir:
            raise ValueError("Cannot overwrite the workspace root directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a named tool with keyword arguments and return string output."""
        handler = self._handlers.get(name)
        if handler is None:
            raise ValueError(f"Unknown tool: {name}")
        return handler(**arguments)

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function-calling schemas for enabled tools."""
        tool_schemas = [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and folders inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative folder path inside workspace (default '.').",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a text file from the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative file path inside workspace.",
                            }
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write or overwrite a text file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative file path inside workspace.",
                            },
                            "content": {
                                "type": "string",
                                "description": "Full text content to write.",
                            },
                        },
                        "required": ["path", "content"],
                    },
                },
            },
        ]
        if self._sandbox is not None:
            tool_schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_command",
                        "description": (
                            "Run a shell command inside an isolated Docker sandbox mounted at /workspace "
                            "(network disabled). Use this to execute Python scripts or pytest."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "Shell command to run inside /workspace (e.g. 'pytest -v').",
                                }
                            },
                            "required": ["command"],
                        },
                    },
                }
            )
        return tool_schemas
