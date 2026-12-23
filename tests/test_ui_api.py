"""FastAPI TestClient tests for the Web UI backend endpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from ui.server import create_app


class UIApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.ws = root / "workspace"
        self.pdfs = root / "pdfs"
        self.db = root / "chroma"
        self.ws.mkdir()
        self.pdfs.mkdir()
        (self.ws / "sample.py").write_text("print('ok')\n", encoding="utf-8")

        self.app = create_app(workspace_dir=self.ws, pdf_dir=self.pdfs, db_dir=self.db)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_serves_index_and_config(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Multi-Agent Coding Assistant", resp.text)

        cfg = self.client.get("/api/config")
        self.assertEqual(cfg.status_code, 200)
        data = cfg.json()
        self.assertIn("groq", data["providers"])
        self.assertIn("ollama", data["providers"])

    def test_workspace_listing_read_and_traversal_blocked(self) -> None:
        listing = self.client.get("/api/workspace")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()["files"], ["sample.py"])

        read_ok = self.client.get("/api/workspace/file", params={"path": "sample.py"})
        self.assertEqual(read_ok.status_code, 200)
        self.assertEqual(read_ok.json()["content"], "print('ok')\n")

        blocked = self.client.get("/api/workspace/file", params={"path": "../secret.txt"})
        self.assertEqual(blocked.status_code, 400)

    def test_workspace_switching_and_dir_browsing(self) -> None:
        other = self.ws.parent / "external_project"
        other.mkdir()
        (other / "app_main.py").write_text("x = 42\n", encoding="utf-8")
        (other / ".venv").mkdir()
        (other / ".venv" / "ignored.py").write_text("pass\n", encoding="utf-8")

        self.assertEqual(
            self.client.post("/api/workspace/select", json={"path": "/"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/workspace/select", json={"path": str(other / "missing")}).status_code,
            400,
        )

        switched = self.client.post("/api/workspace/select", json={"path": str(other)})
        self.assertEqual(switched.status_code, 200)
        self.assertEqual(switched.json()["files"], ["app_main.py"])

        read_new = self.client.get("/api/workspace/file", params={"path": "app_main.py"})
        self.assertEqual(read_new.status_code, 200)
        self.assertEqual(read_new.json()["content"], "x = 42\n")

        dirs = self.client.get("/api/workspace/dirs", params={"path": str(self.ws.parent)})
        self.assertEqual(dirs.status_code, 200)
        names = [d["name"] for d in dirs.json()["dirs"]]
        self.assertIn("external_project", names)

    def test_ide_file_write_delete_run_and_diff(self) -> None:
        bad_write = self.client.put("/api/workspace/file", json={"path": "../escape.py", "content": "x"})
        self.assertEqual(bad_write.status_code, 400)

        written = self.client.put(
            "/api/workspace/file",
            json={"path": "nested/mod.py", "content": "def val():\n    return 7\n"},
        )
        self.assertEqual(written.status_code, 200)
        self.assertEqual(
            self.client.get("/api/workspace/file", params={"path": "nested/mod.py"}).json()["content"],
            "def val():\n    return 7\n",
        )

        with patch("ui.server.DockerSandbox.run_command", return_value="exit_code=0\nok"):
            ran = self.client.post("/api/workspace/run", json={"command": "pytest -v"})
        self.assertEqual(ran.status_code, 200)
        self.assertEqual(ran.json()["output"], "exit_code=0\nok")

        diff_non_git = self.client.get("/api/workspace/diff")
        self.assertEqual(diff_non_git.status_code, 200)
        self.assertFalse(diff_non_git.json()["is_git"])

        self.assertEqual(
            self.client.delete("/api/workspace/file", params={"path": "../escape.py"}).status_code,
            400,
        )
        deleted = self.client.delete("/api/workspace/file", params={"path": "nested/mod.py"})
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(
            self.client.delete("/api/workspace/file", params={"path": "nested/mod.py"}).status_code,
            404,
        )

    def test_pdf_upload_validation_and_ingest(self) -> None:
        bad = self.client.post(
            "/api/pdfs/upload",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
        self.assertEqual(bad.status_code, 400)

        good = self.client.post(
            "/api/pdfs/upload",
            files={"file": ("policy.pdf", b"%PDF-1.4 dummy", "application/pdf")},
        )
        self.assertEqual(good.status_code, 200)
        self.assertEqual(good.json()["name"], "policy.pdf")

        listed = self.client.get("/api/pdfs")
        self.assertEqual([p["name"] for p in listed.json()["pdfs"]], ["policy.pdf"])

        with patch("ui.server.ingest_pdfs", return_value={"files": 1, "pages": 2, "chunks": 3}):
            ing = self.client.post("/api/rag/ingest")
        self.assertEqual(ing.status_code, 200)
        self.assertEqual(ing.json()["chunks"], 3)

        bad_del = self.client.delete("/api/pdfs/not_a_pdf.txt")
        self.assertEqual(bad_del.status_code, 400)

        deleted = self.client.delete("/api/pdfs/policy.pdf")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json(), {"deleted": "policy.pdf"})
        self.assertEqual(self.client.get("/api/pdfs").json()["pdfs"], [])
        self.assertEqual(self.client.delete("/api/pdfs/policy.pdf").status_code, 404)

    def test_start_run_rejects_bad_provider_and_streams_sse(self) -> None:
        bad = self.client.post("/api/runs", json={"task": "hi", "planner_provider": "unknown"})
        self.assertEqual(bad.status_code, 400)

        async def _fake_run(**kwargs):
            on_event = kwargs.get("on_event")
            if on_event:
                on_event({"type": "plan", "provider": "groq", "goal": "demo", "needs_docs": False, "steps": []})
                on_event({"type": "final", "approved": True, "final_answer": "Status: APPROVED", "trace": []})
            return {"approved": True, "final_answer": "Status: APPROVED"}

        with patch("ui.server.run_multi_agent", side_effect=_fake_run):
            started = self.client.post("/api/runs", json={"task": "Build demo"})
            self.assertEqual(started.status_code, 200)
            run_id = started.json()["run_id"]

            stream = self.client.get(f"/api/runs/{run_id}/events")
            self.assertEqual(stream.status_code, 200)
            self.assertIn("Status: APPROVED", stream.text)
            self.assertIn("event: end", stream.text)


if __name__ == "__main__":
    unittest.main()
