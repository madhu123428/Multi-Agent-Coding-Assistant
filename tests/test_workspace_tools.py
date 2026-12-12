"""Offline unit tests for Phase 1 sandboxed workspace tools."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from tools.workspace import WorkspaceToolbox


class WorkspaceToolboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.toolbox = WorkspaceToolbox(self.workspace)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_workspace_hides_gitkeep(self) -> None:
        (self.workspace / ".gitkeep").touch()
        self.assertEqual(self.toolbox.list_files("."), "(empty)")

    def test_write_list_and_read_round_trip(self) -> None:
        msg = self.toolbox.write_file("sub/hello.py", "print('hi')\n")
        self.assertIn("Wrote 12 chars", msg)
        self.assertEqual(self.toolbox.list_files("."), "sub/")
        self.assertEqual(self.toolbox.list_files("sub"), "hello.py")
        self.assertEqual(self.toolbox.read_file("sub/hello.py"), "print('hi')\n")

    def test_blocks_parent_traversal_and_absolute_paths(self) -> None:
        with self.assertRaises(ValueError):
            self.toolbox.read_file("../secret.txt")
        with self.assertRaises(ValueError):
            self.toolbox.write_file("/tmp/outside.txt", "nope")

    def test_blocks_symlink_escape(self) -> None:
        outside = Path(self._tmp.name) / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        link = self.workspace / "escape.txt"
        os.symlink(outside, link)
        with self.assertRaises(ValueError):
            self.toolbox.read_file("escape.txt")

    def test_unknown_tool_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.toolbox.execute("run_shell", {"cmd": "ls"})


if __name__ == "__main__":
    unittest.main()
