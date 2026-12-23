"""FastAPI Web UI package for the Multi-Agent Coding Assistant."""

from __future__ import annotations

from typing import Any

__all__ = ["create_app"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from ui.server import create_app

        return create_app
    raise AttributeError(f"module 'ui' has no attribute {name!r}")
