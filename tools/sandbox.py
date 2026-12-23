"""Docker-isolated command execution for Phase 2."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

DEFAULT_SANDBOX_IMAGE = "coding-assistant-sandbox:latest"
MAX_OUTPUT_CHARS = 8_000


class DockerSandbox:
    """Runs shell commands inside an ephemeral, network-disabled Docker container."""

    def __init__(
        self,
        workspace_dir: Path | str,
        image: str = DEFAULT_SANDBOX_IMAGE,
        timeout_seconds: int = 30,
        auto_approve: bool = False,
        approval_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.auto_approve = auto_approve
        self._approval_fn = approval_fn or self._prompt_user

    @staticmethod
    def _prompt_user(command: str) -> bool:
        reply = input(f"[approve] Run in sandbox: `{command}`? [y/N]: ").strip().lower()
        return reply in {"y", "yes"}

    @staticmethod
    def is_docker_available() -> bool:
        return shutil.which("docker") is not None

    def build_docker_args(self, command: str) -> list[str]:
        """Construct hardened `docker run` arguments bound to the workspace."""
        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--memory=512m",
            "--cpus=1",
            "--pids-limit=64",
            "--security-opt=no-new-privileges",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=64m",
            "-v",
            f"{self.workspace_dir}:/workspace:rw",
            "-w",
            "/workspace",
            self.image,
            "bash",
            "-lc",
            command,
        ]

    def run_command(self, command: str) -> str:
        """Execute a command inside the Docker sandbox after optional approval."""
        cleaned = command.strip()
        if not cleaned:
            raise ValueError("Command must not be empty")

        if not self.auto_approve and not self._approval_fn(cleaned):
            return "Command rejected by user. Do not retry this command; stop or proceed without running it."

        if not self.is_docker_available():
            raise RuntimeError(
                "Docker CLI not found. Install Colima+Docker (`brew install colima docker`) "
                "or OrbStack (`brew install --cask orbstack`), then build the sandbox image: "
                "`docker build -t coding-assistant-sandbox:latest sandbox/`."
            )

        args = self.build_docker_args(cleaned)
        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {self.timeout_seconds}s"

        output = (proc.stdout or "") + (proc.stderr or "")
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS] + f"\n... [truncated {len(output) - MAX_OUTPUT_CHARS} chars]"

        body = output.strip() or "(no output)"
        return f"exit_code={proc.returncode}\n{body}"
