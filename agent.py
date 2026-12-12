"""Phase 1 single-agent tool-calling loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from llm.client import PROVIDERS, chat_with_tools, create_client, list_models
from tools.workspace import DEFAULT_WORKSPACE, WorkspaceToolbox

SYSTEM_PROMPT = (
    "You are a focused coding assistant operating inside an isolated workspace folder. "
    "Use your file tools to inspect existing files, write clean code, and read files back "
    "to verify your work. Stop and report concisely when the task is complete."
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
    verbose: bool = True,
) -> str:
    """Execute a task in a bounded tool-calling loop and return the final response."""
    client, cfg, chosen_model = create_client(provider=provider, model=model)
    toolbox = WorkspaceToolbox(workspace_dir)
    schemas = toolbox.schemas()

    if verbose:
        mode = "local" if cfg.is_local else "free-api"
        print(f"[agent] provider={cfg.name} ({mode}) model={chosen_model}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for step in range(1, max_steps + 1):
        msg = chat_with_tools(client, cfg, chosen_model, messages, schemas)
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
    parser = argparse.ArgumentParser(description="Phase 1 single-agent coding assistant")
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
    )
    print("\n--- Final Answer ---\n" + answer)


if __name__ == "__main__":
    main()
