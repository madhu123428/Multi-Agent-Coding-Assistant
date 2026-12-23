"""Phase 2 evaluation benchmark for the single-agent coding loop."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent import run_agent
from llm.client import PROVIDERS
from tools.sandbox import DockerSandbox


@dataclass(frozen=True)
class EvalCase:
    """A single coding task with optional workspace seed files and a deterministic verifier."""

    name: str
    prompt: str
    setup_fn: Callable[[Path], None] | None
    verify_fn: Callable[[Path], tuple[bool, str]]


def _run_py(workspace: Path, code: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode == 0:
        return True, (proc.stdout.strip() or "ok")
    err = (proc.stderr or proc.stdout).strip()
    return False, err


def _verify_is_prime(workspace: Path) -> tuple[bool, str]:
    if not (workspace / "math_utils.py").exists():
        return False, "Missing math_utils.py"
    return _run_py(
        workspace,
        (
            "from math_utils import is_prime\n"
            "assert [is_prime(n) for n in (-5, 0, 1, 2, 3, 4, 17, 18, 97)] == "
            "[False, False, False, True, True, False, True, False, True]\n"
            "print('is_prime assertions passed')"
        ),
    )


def _setup_buggy_stats(workspace: Path) -> None:
    (workspace / "stats.py").write_text(
        "def average(nums: list[float]) -> float:\n"
        "    return sum(nums) / (len(nums) + 1)\n",
        encoding="utf-8",
    )


def _verify_stats(workspace: Path) -> tuple[bool, str]:
    if not (workspace / "stats.py").exists():
        return False, "Missing stats.py"
    return _run_py(
        workspace,
        (
            "from stats import average\n"
            "assert average([]) == 0.0\n"
            "assert average([2, 4, 6]) == 4.0\n"
            "assert average([10]) == 10.0\n"
            "print('average assertions passed')"
        ),
    )


def _verify_word_count(workspace: Path) -> tuple[bool, str]:
    if not (workspace / "word_count.py").exists():
        return False, "Missing word_count.py"
    return _run_py(
        workspace,
        (
            "from word_count import count_words\n"
            "res = count_words('Hello, world! Hello.')\n"
            "assert res == {'hello': 2, 'world': 1}, f'Got {res}'\n"
            "assert count_words('') == {}\n"
            "print('count_words assertions passed')"
        ),
    )


def _setup_json_summary(workspace: Path) -> None:
    (workspace / "data.json").write_text(
        json.dumps({"values": [4, 15, 8, 23, 42]}),
        encoding="utf-8",
    )


def _verify_json_summary(workspace: Path) -> tuple[bool, str]:
    summary_file = workspace / "summary.txt"
    if not summary_file.exists():
        return False, "Missing summary.txt"
    text = summary_file.read_text(encoding="utf-8")
    if "5" in text and "42" in text:
        return True, f"summary.txt contains count=5 and max=42"
    return False, f"Unexpected summary.txt content: {text!r}"


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        name="math_is_prime",
        prompt=(
            "Create math_utils.py implementing is_prime(n: int) -> bool (handling n <= 1 cleanly). "
            "Verify your implementation before finishing."
        ),
        setup_fn=None,
        verify_fn=_verify_is_prime,
    ),
    EvalCase(
        name="bugfix_average",
        prompt=(
            "Inspect stats.py and fix average(nums) so it computes the arithmetic mean and "
            "returns 0.0 for an empty list. Verify your fix before finishing."
        ),
        setup_fn=_setup_buggy_stats,
        verify_fn=_verify_stats,
    ),
    EvalCase(
        name="word_count",
        prompt=(
            "Create word_count.py implementing count_words(text: str) -> dict[str, int] that "
            "lowercases words, strips basic punctuation (.,!?), and returns {} for empty input. "
            "Verify your implementation before finishing."
        ),
        setup_fn=None,
        verify_fn=_verify_word_count,
    ),
    EvalCase(
        name="json_summary",
        prompt=(
            "Read data.json in the workspace and write summary.txt containing the total count "
            "of numbers and the maximum value (e.g. 'count=..., max=...')."
        ),
        setup_fn=_setup_json_summary,
        verify_fn=_verify_json_summary,
    ),
]


def run_benchmark(
    provider: str | None = None,
    model: str | None = None,
    sandbox: bool | None = None,
    max_steps: int = 10,
) -> int:
    """Run all evaluation cases and return the number of passed cases."""
    use_sandbox = DockerSandbox.is_docker_available() if sandbox is None else sandbox
    print(
        f"Running {len(EVAL_CASES)} Phase 2 eval cases (provider={provider or 'default'}, "
        f"sandbox={'docker' if use_sandbox else 'off'})...\n",
        flush=True,
    )

    # Keep temp workspaces under the repo directory so Colima/Docker bind mounts share them on macOS.
    eval_tmp_root = Path(__file__).resolve().parent.parent / ".eval_tmp"
    eval_tmp_root.mkdir(parents=True, exist_ok=True)

    passed = 0
    try:
        for case in EVAL_CASES:
            print(f"[start] {case.name}...", flush=True)
            with tempfile.TemporaryDirectory(dir=eval_tmp_root) as tmpdir:
                ws = Path(tmpdir)
                if case.setup_fn:
                    case.setup_fn(ws)

                started = time.perf_counter()
                try:
                    run_agent(
                        task=case.prompt,
                        provider=provider,
                        model=model,
                        max_steps=max_steps,
                        workspace_dir=ws,
                        sandbox=use_sandbox,
                        auto_approve=True,
                        verbose=False,
                    )
                    ok, detail = case.verify_fn(ws)
                except Exception as exc:
                    ok, detail = False, f"Agent error: {exc}"
                elapsed = time.perf_counter() - started

                status = "PASS" if ok else "FAIL"
                if ok:
                    passed += 1
                print(f"[{status}] {case.name} ({elapsed:.1f}s) - {detail}", flush=True)
    finally:
        try:
            eval_tmp_root.rmdir()
        except OSError:
            pass

    print(f"\nScore: {passed}/{len(EVAL_CASES)} passed", flush=True)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 agent evaluation suite")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--sandbox", dest="sandbox", action="store_true", default=None)
    parser.add_argument("--no-sandbox", dest="sandbox", action="store_false")
    args = parser.parse_args()

    passed = run_benchmark(
        provider=args.provider,
        model=args.model,
        sandbox=args.sandbox,
        max_steps=args.max_steps,
    )
    raise SystemExit(0 if passed == len(EVAL_CASES) else 1)


if __name__ == "__main__":
    main()
