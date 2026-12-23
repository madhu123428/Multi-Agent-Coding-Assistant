"""Phase 1 single-agent tool-calling loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openai import BadRequestError

from llm.client import PROVIDERS, chat_with_tools, create_client, list_models
from tools.sandbox import DockerSandbox
from tools.workspace import DEFAULT_WORKSPACE, WorkspaceToolbox

SYSTEM_PROMPT = (
    "You are a focused coding assistant operating inside an isolated workspace folder. "
    "Use your file tools to inspect existing files and write clean code. When run_command is "
    "available, run your code or tests to verify behavior and fix any errors before finishing. "
    "Stop and report concisely when the task is complete."
)


def _serialize_assistant_message(msg: Any) -> dict[str, Any]:
    """Convert an OpenAI SDK message into a provider-safe dict for conversation history."""
    payload: dict[str, Any] = {"role": "assistant"}
    if msg.content is not None:
        payload["content"] = msg.content
    elif not msg.tool_calls:
        payload["content"] = ""

    if msg.tool_calls:
        serialized_calls = []
        for call in msg.tool_calls:
            if hasattr(call, "model_dump"):
                call_dict = call.model_dump(exclude_none=True)
            else:
                call_dict = {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments or "{}",
                    },
                }
            serialized_calls.append(call_dict)
        payload["tool_calls"] = serialized_calls
    return payload


def run_agent(
    task: str,
    provider: str | None = None,
    model: str | None = None,
    max_steps: int = 10,
    workspace_dir: Path | str = DEFAULT_WORKSPACE,
    sandbox: bool | None = None,
    auto_approve: bool = False,
    verbose: bool = True,
) -> str:
    """Execute a task in a bounded tool-calling loop and return the final response."""
    client, cfg, chosen_model = create_client(provider=provider, model=model)
    use_sandbox = DockerSandbox.is_docker_available() if sandbox is None else sandbox
    sandbox_runner = (
        DockerSandbox(workspace_dir=workspace_dir, auto_approve=auto_approve)
        if use_sandbox
        else None
    )
    toolbox = WorkspaceToolbox(workspace_dir, sandbox=sandbox_runner)
    schemas = toolbox.schemas()

    if verbose:
        mode = "local" if cfg.is_local else "free-api"
        sandbox_label = "docker" if use_sandbox else "disabled"
        print(f"[agent] provider={cfg.name} ({mode}) model={chosen_model} sandbox={sandbox_label}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    tool_parse_retries = 0
    for step in range(1, max_steps + 1):
        try:
            msg = chat_with_tools(client, cfg, chosen_model, messages, schemas)
        except BadRequestError as exc:
            err_text = str(exc).lower()
            is_tool_parse_err = "tool" in err_text and "json" in err_text or "tool_use_failed" in err_text
            if is_tool_parse_err and tool_parse_retries < 2:
                tool_parse_retries += 1
                if verbose:
                    print(f"[step {step}] provider rejected malformed tool call JSON; retrying ({tool_parse_retries}/2)")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call had invalid JSON arguments. "
                            "Retry with valid JSON arguments, or answer directly without calling a tool."
                        ),
                    }
                )
                continue
            raise

        tool_parse_retries = 0
        messages.append(_serialize_assistant_message(msg))

        if not msg.tool_calls:
            return (msg.content or "").strip()

        for call in msg.tool_calls:
            name = call.function.name
            raw_args = call.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                if verbose:
                    print(f"[step {step}] {name}({args})")
                result = toolbox.execute(name, args)
                if verbose and name == "run_command":
                    first_line = str(result).splitlines()[0] if str(result) else ""
                    print(f"[step {step}] {name} -> {first_line}")
            except Exception as exc:
                result = f"Error: {exc}"
                if verbose:
                    print(f"[step {step}] {name} -> {result}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": str(result),
                }
            )

    return f"Stopped: reached max_steps ({max_steps}) without a final answer."


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-agent coding assistant (Phase 1-2)")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default=None,
        help="LLM provider (defaults to LLM_PROVIDER env var or 'groq').",
    )
    parser.add_argument("--model", default=None, help="Override the default model for the provider.")
    parser.add_argument("--max-steps", type=int, default=10, help="Maximum tool-calling turns.")
    parser.add_argument("--task", default=None, help="Task prompt to run immediately.")
    parser.add_argument(
        "--sandbox",
        dest="sandbox",
        action="store_true",
        default=None,
        help="Force-enable Docker run_command tool.",
    )
    parser.add_argument(
        "--no-sandbox",
        dest="sandbox",
        action="store_false",
        help="Disable Docker run_command tool (file tools only).",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip confirmation prompts for sandboxed run_command calls.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available model IDs from the selected provider and exit.",
    )
    args = parser.parse_args()

    if args.list_models:
        for model_id in list_models(args.provider):
            print(model_id)
        return

    task = args.task or input("Task: ").strip()
    if not task:
        print("No task provided.")
        return

    answer = run_agent(
        task=task,
        provider=args.provider,
        model=args.model,
        max_steps=args.max_steps,
        sandbox=args.sandbox,
        auto_approve=args.auto_approve,
    )
    print("\n--- Final Answer ---\n" + answer)


if __name__ == "__main__":
    main()
