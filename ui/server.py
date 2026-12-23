"""FastAPI server exposing SSE agent runs, interactive approvals, workspace viewer, and local PDF RAG."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from agents.schemas import AgentProviders
from graph.workflow import run_multi_agent
from llm.client import PROVIDERS
from rag.ingest import DEFAULT_CHROMA_DIR, DEFAULT_PDF_DIR, delete_pdf, ingest_pdfs
from rag.retriever import answer_with_local_rag
from tools.sandbox import DockerSandbox
from tools.workspace import DEFAULT_WORKSPACE, WorkspaceToolbox

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RunRequest(BaseModel):
    """Request payload to start a multi-agent workflow run."""

    task: str = Field(..., min_length=1)
    planner_provider: str = "groq"
    docs_provider: str = "ollama"
    coder_provider: str = "gemini"
    reviewer_provider: str = "ollama"
    sandbox: bool | None = None
    auto_approve: bool = False
    include_rag: bool = True
    max_retries: int = Field(default=2, ge=0, le=5)
    workspace_dir: str | None = None


class SelectWorkspaceRequest(BaseModel):
    """Request payload to switch the active project workspace folder."""

    path: str = Field(..., min_length=1)


class WriteFileRequest(BaseModel):
    """Request payload to create or update a file inside the workspace."""

    path: str = Field(..., min_length=1)
    content: str = ""


class RunCommandRequest(BaseModel):
    """Request payload to run a command inside the workspace Docker sandbox."""

    command: str = Field(..., min_length=1)


class ApprovalRequest(BaseModel):
    """User decision for a pending sandbox command."""

    approved: bool


class AskDocsRequest(BaseModel):
    """Local-only RAG question payload."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)


@dataclass
class RunRecord:
    """In-memory state and event stream for a single workflow execution."""

    run_id: str
    loop: asyncio.AbstractEventLoop
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: list[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=list)
    done: bool = False
    approval_event: threading.Event | None = None
    approval_result: bool = False
    pending_approval: dict[str, Any] | None = None

    def publish(self, event: dict[str, Any]) -> None:
        """Thread-safe event broadcast to history and active SSE subscribers."""
        def _dispatch() -> None:
            self.events.append(event)
            for q in self.subscribers:
                q.put_nowait(event)

        self.loop.call_soon_threadsafe(_dispatch)

    def finish(self) -> None:
        """Mark run complete and close subscriber streams."""
        def _close() -> None:
            self.done = True
            for q in self.subscribers:
                q.put_nowait(None)

        self.loop.call_soon_threadsafe(_close)


_BLOCKED_ROOTS = {"/", "/System", "/Library", "/usr", "/bin", "/sbin", "/etc", "/var"}


def _resolve_workspace_dir(raw_path: str) -> Path:
    """Resolve and validate a user-chosen project directory."""
    resolved = Path(os.path.realpath(Path(raw_path).expanduser()))
    if str(resolved) in _BLOCKED_ROOTS:
        raise ValueError(f"Refusing system directory as workspace: {resolved}")
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"Workspace directory does not exist: {raw_path}")
    return resolved


def _scan_workspace(workspace_dir: Path, limit: int = 300) -> tuple[list[str], list[str]]:
    """Collect relative file and directory paths inside workspace, skipping caches."""
    if not workspace_dir.exists():
        return [], []
    skip_dirs = {
        "__pycache__",
        ".pytest_cache",
        ".git",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        "dist",
        "build",
    }
    files: list[str] = []
    dir_paths: list[str] = []
    for root, dirs, filenames in os.walk(workspace_dir):
        dirs[:] = sorted([d for d in dirs if d not in skip_dirs], key=str.lower)
        root_path = Path(root)
        for d in dirs:
            dir_paths.append(str((root_path / d).relative_to(workspace_dir)))
        for fname in sorted(filenames, key=str.lower):
            if fname in {".gitkeep", ".DS_Store"}:
                continue
            files.append(str((root_path / fname).relative_to(workspace_dir)))
            if len(files) >= limit:
                return files, dir_paths
    return files, dir_paths


def create_app(
    workspace_dir: Path | str = DEFAULT_WORKSPACE,
    pdf_dir: Path | str = DEFAULT_PDF_DIR,
    db_dir: Path | str = DEFAULT_CHROMA_DIR,
) -> FastAPI:
    """Create a configured FastAPI application."""
    ws_root = Path(os.path.realpath(workspace_dir))
    ws_root.mkdir(parents=True, exist_ok=True)
    pdf_root = Path(pdf_dir)
    pdf_root.mkdir(parents=True, exist_ok=True)
    db_root = Path(db_dir)

    app = FastAPI(title="Multi-Agent Coding Assistant UI")
    runs: dict[str, RunRecord] = {}
    state: dict[str, Path] = {"workspace": ws_root}

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        defaults = AgentProviders()
        return {
            "providers": sorted(PROVIDERS),
            "defaults": {
                "planner_provider": defaults.planner,
                "docs_provider": defaults.docs,
                "coder_provider": defaults.coder,
                "reviewer_provider": defaults.reviewer,
            },
            "docker_available": DockerSandbox.is_docker_available(),
        }

    @app.post("/api/runs")
    async def start_run(req: RunRequest) -> dict[str, str]:
        for role_name, prov in [
            ("planner", req.planner_provider),
            ("docs", req.docs_provider),
            ("coder", req.coder_provider),
            ("reviewer", req.reviewer_provider),
        ]:
            if prov not in PROVIDERS:
                raise HTTPException(status_code=400, detail=f"Invalid {role_name} provider: {prov}")

        try:
            target_ws = (
                _resolve_workspace_dir(req.workspace_dir)
                if req.workspace_dir
                else state["workspace"]
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        loop = asyncio.get_running_loop()
        run_id = uuid.uuid4().hex[:12]
        record = RunRecord(run_id=run_id, loop=loop)
        runs[run_id] = record

        def approval_fn(tool_name: str, arguments: dict[str, Any]) -> bool:
            ev = threading.Event()
            record.approval_event = ev
            record.approval_result = False
            record.pending_approval = {"tool": tool_name, "arguments": arguments}
            record.publish({"type": "approval_required", "tool": tool_name, "arguments": arguments})
            answered = ev.wait(timeout=180)
            record.pending_approval = None
            record.approval_event = None
            return bool(answered and record.approval_result)

        async def _execute() -> None:
            try:
                providers = AgentProviders(
                    planner=req.planner_provider,
                    docs=req.docs_provider,
                    coder=req.coder_provider,
                    reviewer=req.reviewer_provider,
                )
                await run_multi_agent(
                    task=req.task.strip(),
                    providers=providers,
                    workspace_dir=target_ws,
                    sandbox=req.sandbox,
                    auto_approve=req.auto_approve,
                    include_rag=req.include_rag,
                    max_retries=req.max_retries,
                    verbose=False,
                    on_event=record.publish,
                    approval_fn=None if req.auto_approve else approval_fn,
                    pdf_dir=pdf_root,
                    db_dir=db_root,
                )
            except Exception as exc:
                record.publish({"type": "error", "message": str(exc)})
            finally:
                record.finish()

        asyncio.create_task(_execute())
        return {"run_id": run_id}

    @app.get("/api/runs/{run_id}/events")
    async def stream_events(run_id: str) -> StreamingResponse:
        record = runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found")

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        for past in record.events:
            queue.put_nowait(past)
        if record.done:
            queue.put_nowait(None)
        else:
            record.subscribers.append(queue)

        async def _event_stream() -> AsyncIterator[str]:
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        yield "event: end\ndata: {}\n\n"
                        break
                    yield f"data: {json.dumps(item)}\n\n"
            finally:
                if queue in record.subscribers:
                    record.subscribers.remove(queue)

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    @app.post("/api/runs/{run_id}/approve")
    async def resolve_approval(run_id: str, body: ApprovalRequest) -> dict[str, bool]:
        record = runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if record.approval_event is None:
            raise HTTPException(status_code=409, detail="No pending approval for this run")

        record.approval_result = body.approved
        record.publish({"type": "approval_resolved", "approved": body.approved})
        record.approval_event.set()
        return {"approved": body.approved}

    @app.get("/api/workspace")
    async def list_workspace() -> dict[str, Any]:
        current = state["workspace"]
        files, dirs = _scan_workspace(current)
        return {
            "workspace_dir": str(current),
            "default_workspace": str(ws_root),
            "files": files,
            "dirs": dirs,
        }

    @app.post("/api/workspace/select")
    async def select_workspace(body: SelectWorkspaceRequest) -> dict[str, Any]:
        try:
            chosen = _resolve_workspace_dir(body.path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state["workspace"] = chosen
        files, dirs = _scan_workspace(chosen)
        return {
            "workspace_dir": str(chosen),
            "files": files,
            "dirs": dirs,
        }

    @app.get("/api/workspace/dirs")
    async def browse_directories(path: str | None = Query(default=None)) -> dict[str, Any]:
        target = Path(path).expanduser() if path else Path.home()
        resolved = Path(os.path.realpath(target))
        if not resolved.exists() or not resolved.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a directory: {target}")
        subdirs = [
            {"name": entry.name, "path": str(entry)}
            for entry in sorted(resolved.iterdir(), key=lambda p: p.name.lower())
            if entry.is_dir() and not entry.name.startswith(".")
        ]
        parent = str(resolved.parent) if resolved.parent != resolved else None
        return {"current": str(resolved), "parent": parent, "dirs": subdirs}

    @app.get("/api/workspace/file")
    async def read_workspace_file(path: str = Query(..., min_length=1)) -> dict[str, str]:
        toolbox = WorkspaceToolbox(state["workspace"])
        try:
            content = toolbox.read_file(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FileNotFoundError, IsADirectoryError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"path": path, "content": content}

    @app.put("/api/workspace/file")
    async def write_workspace_file(body: WriteFileRequest) -> dict[str, str]:
        toolbox = WorkspaceToolbox(state["workspace"])
        try:
            message = toolbox.write_file(body.path, body.content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"path": body.path, "message": message}

    @app.delete("/api/workspace/file")
    async def delete_workspace_file(path: str = Query(..., min_length=1)) -> dict[str, str]:
        toolbox = WorkspaceToolbox(state["workspace"])
        try:
            target = toolbox._safe_path(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if target == toolbox.workspace_dir:
            raise HTTPException(status_code=400, detail="Cannot delete workspace root")
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"File does not exist: {path}")
        if not target.is_file():
            raise HTTPException(status_code=400, detail=f"Path is not a file: {path}")
        target.unlink()
        return {"deleted": path}

    @app.post("/api/workspace/run")
    async def run_workspace_command(body: RunCommandRequest) -> dict[str, str]:
        sandbox = DockerSandbox(workspace_dir=state["workspace"], auto_approve=True)
        try:
            output = await asyncio.to_thread(sandbox.run_command, body.command)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"output": output}

    @app.get("/api/workspace/diff")
    async def workspace_git_diff() -> dict[str, Any]:
        ws = state["workspace"]

        def _read_git() -> dict[str, Any]:
            check = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=ws,
                capture_output=True,
                text=True,
                check=False,
            )
            if check.returncode != 0:
                return {"is_git": False, "status": "", "diff": "Active workspace is not a Git repository."}
            status = subprocess.run(
                ["git", "status", "-sb"],
                cwd=ws,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            diff = subprocess.run(
                ["git", "diff"],
                cwd=ws,
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            if len(diff) > 16_000:
                diff = diff[:16_000] + "\n... [truncated]"
            return {"is_git": True, "status": status, "diff": diff or "(no unstaged changes)"}

        return await asyncio.to_thread(_read_git)

    @app.get("/api/pdfs")
    async def list_pdfs() -> dict[str, list[dict[str, Any]]]:
        items = []
        for pdf in sorted(pdf_root.glob("*.pdf"), key=lambda p: p.name.lower()):
            items.append({"name": pdf.name, "size_kb": round(pdf.stat().st_size / 1024, 1)})
        return {"pdfs": items}

    @app.post("/api/pdfs/upload")
    async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = Path(file.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty")

        dest = pdf_root / filename
        dest.write_bytes(data)
        return {"name": filename, "size_kb": round(len(data) / 1024, 1)}

    @app.delete("/api/pdfs/{filename}")
    async def remove_pdf(filename: str) -> dict[str, str]:
        try:
            return await asyncio.to_thread(delete_pdf, filename, pdf_root, db_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/rag/ingest")
    async def run_ingest() -> dict[str, int]:
        try:
            return await asyncio.to_thread(ingest_pdfs, pdf_root, db_root, reset=True)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/rag/ask")
    async def ask_docs(req: AskDocsRequest) -> dict[str, Any]:
        try:
            answer, hits = await asyncio.to_thread(
                answer_with_local_rag,
                req.query,
                req.top_k,
                db_root,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "answer": answer,
            "sources": [
                {
                    "citation": h.citation,
                    "source": h.source,
                    "page": h.page,
                    "distance": round(h.distance, 3),
                    "text": h.text,
                }
                for h in hits
            ],
        }

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Multi-Agent Coding Assistant Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workspace-dir", default=str(DEFAULT_WORKSPACE))
    args = parser.parse_args()
    configured_app = create_app(workspace_dir=args.workspace_dir)
    uvicorn.run(configured_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
