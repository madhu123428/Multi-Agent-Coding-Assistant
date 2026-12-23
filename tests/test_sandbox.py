"""Unit tests for the Phase 2 Docker sandbox and toolbox integration."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tools.sandbox import DockerSandbox
from tools.workspace import WorkspaceToolbox


class DockerSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_build_docker_args_includes_isolation_flags(self) -> None:
        sandbox = DockerSandbox(self.workspace, auto_approve=True)
        args = sandbox.build_docker_args("pytest -v")
        self.assertIn("--rm", args)
        self.assertIn("--network=none", args)
        self.assertIn("--security-opt=no-new-privileges", args)
        self.assertIn(f"{self.workspace.resolve()}:/workspace:rw", args)
        self.assertEqual(args[-2:], ["-lc", "pytest -v"])

    def test_empty_command_raises(self) -> None:
        sandbox = DockerSandbox(self.workspace, auto_approve=True)
        with self.assertRaises(ValueError):
            sandbox.run_command("   ")

    def test_rejected_command_skips_subprocess(self) -> None:
        sandbox = DockerSandbox(self.workspace, approval_fn=lambda _: False)
        with patch("tools.sandbox.subprocess.run") as mock_run:
            result = sandbox.run_command("echo hi")
        self.assertEqual(result, "Command rejected by user.")
        mock_run.assert_not_called()

    def test_missing_docker_raises_helpful_error(self) -> None:
        sandbox = DockerSandbox(self.workspace, auto_approve=True)
        with patch("tools.sandbox.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                sandbox.run_command("python3 --version")

    def test_successful_execution_returns_exit_code_and_output(self) -> None:
        sandbox = DockerSandbox(self.workspace, auto_approve=True)
        fake_proc = MagicMock(returncode=0, stdout="2 passed\n", stderr="")
        with (
            patch("tools.sandbox.shutil.which", return_value="/usr/local/bin/docker"),
            patch("tools.sandbox.subprocess.run", return_value=fake_proc),
        ):
            result = sandbox.run_command("pytest")
        self.assertEqual(result, "exit_code=0\n2 passed")

    def test_timeout_returns_error_message(self) -> None:
        sandbox = DockerSandbox(self.workspace, timeout_seconds=5, auto_approve=True)
        with (
            patch("tools.sandbox.shutil.which", return_value="/usr/local/bin/docker"),
            patch(
                "tools.sandbox.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="docker", timeout=5),
            ),
        ):
            result = sandbox.run_command("sleep 60")
        self.assertIn("timed out after 5s", result)

    def test_toolbox_includes_run_command_only_when_sandbox_enabled(self) -> None:
        plain = WorkspaceToolbox(self.workspace)
        self.assertEqual(
            [s["function"]["name"] for s in plain.schemas()],
            ["list_files", "read_file", "write_file"],
        )

        sandbox = DockerSandbox(self.workspace, approval_fn=lambda _: False)
        with_sandbox = WorkspaceToolbox(self.workspace, sandbox=sandbox)
        self.assertEqual(
            [s["function"]["name"] for s in with_sandbox.schemas()],
            ["list_files", "read_file", "write_file", "run_command"],
        )
        self.assertEqual(
            with_sandbox.execute("run_command", {"command": "echo hi"}),
            "Command rejected by user.",
        )


if __name__ == "__main__":
    unittest.main()
