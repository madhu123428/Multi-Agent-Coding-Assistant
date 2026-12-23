"""Phase 1 single-agent tool-calling loop."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable

from openai import BadRequestError

from llm.client import PROVIDERS, chat_with_tools, create_client, list_models
from tools.mcp_client import MCPClientManager, build_default_mcp_specs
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


def _is_tool_json_error(exc: BadRequestError) -> bool:
    err_text = str(exc).lower()
    return ("tool" in err_text and "json" in err_text) or "tool_use_failed" in err_text


def _parse_tool_args(raw_args: str | None) -> dict[str, Any]:
    args = json.loads(raw_args or "{}")
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return args


def _emit(on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    if on_event is not None:
        on_event(event)


async def _run_loop_async(
    task: str,
    provider: str | None,
    model: str | None,
    schemas: list[dict[str, Any]],
    call_tool_fn: Callable[[str, dict[str, Any]], Awaitable[str]],
    max_steps: int,
    verbose: bool,
    label: str,
    system_prompt: str = SYSTEM_PROMPT,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """Shared bounded tool-calling loop used by both direct and MCP execution modes."""
    client, cfg, chosen_model = create_client(provider=provider, model=model)
    if verbose:
        mode = "local" if cfg.is_local else "free-api"
        print(f"[agent] provider={cfg.name} ({mode}) model={chosen_model} {label}")
    _emit(on_event, {"type": "agent_start", "agent": label, "provider": cfg.name, "model": chosen_model})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]

    tool_parse_retries = 0
    for step in range(1, max_steps + 1):
        try:
            msg = await asyncio.to_thread(chat_with_tools, client, cfg, chosen_model, messages, schemas)
        except BadRequestError as exc:
            if _is_tool_json_error(exc) and tool_parse_retries < 3:
                tool_parse_retries += 1
                if verbose:
                    print(f"[step {step}] provider rejected malformed tool call JSON; retrying ({tool_parse_retries}/3)")
                _emit(on_event, {"type": "retry", "agent": label, "step": step, "attempt": tool_parse_retries})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call had invalid JSON arguments (often caused by unescaped quotes or "
                            "newlines in large file content). Keep tool arguments compact with valid JSON escaping, "
                            "or answer directly without calling a tool."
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
            try:
                args = _parse_tool_args(call.function.arguments)
                if verbose:
                    print(f"[step {step}] {name}({args})")
                _emit(on_event, {"type": "tool_call", "agent": label, "step": step, "tool": name, "arguments": args})
                result = await call_tool_fn(name, args)
                _emit(
                    on_event,
                    {
                        "type": "tool_result",
                        "agent": label,
                        "step": step,
                        "tool": name,
                        "result": str(result)[:2000],
                    },
                )
                if verbose and name == "run_command":
                    first_line = str(result).splitlines()[0] if str(result) else ""
                    print(f"[step {step}] {name} -> {first_line}")
            except Exception as exc:
                result = f"Error: {exc}"
                if verbose:
                    print(f"[step {step}] {name} -> {result}")
                _emit(on_event, {"type": "tool_result", "agent": label, "step": step, "tool": name, "result": result})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": str(result),
                }
            )

    return f"Stopped: reached max_steps ({max_steps}) without a final answer."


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
    use_sandbox = DockerSandbox.is_docker_available() if sandbox is None else sandbox
    sandbox_runner = (
        DockerSandbox(workspace_dir=workspace_dir, auto_approve=auto_approve)
        if use_sandbox
        else None
    )
    toolbox = WorkspaceToolbox(workspace_dir, sandbox=sandbox_runner)

    async def _call_local(name: str, args: dict[str, Any]) -> str:
        return await asyncio.to_thread(toolbox.execute, name, args)

    return asyncio.run(
        _run_loop_async(
            task=task,
            provider=provider,
            model=model,
            schemas=toolbox.schemas(),
            call_tool_fn=_call_local,
            max_steps=max_steps,
            verbose=verbose,
            label=f"sandbox={'docker' if use_sandbox else 'disabled'}",
        )
    )


async def run_agent_mcp(
    task: str,
    provider: str | None = None,
    model: str | None = None,
    max_steps: int = 10,
    workspace_dir: Path | str = DEFAULT_WORKSPACE,
    sandbox: bool | None = None,
    auto_approve: bool = False,
    include_rag: bool = True,
    verbose: bool = True,
) -> str:
    """Execute a task discovering tools dynamically from stdio MCP servers."""
    use_sandbox = DockerSandbox.is_docker_available() if sandbox is None else sandbox
    specs = build_default_mcp_specs(
        workspace_dir=workspace_dir,
        enable_sandbox=use_sandbox,
        include_rag=include_rag,
    )
    async with MCPClientManager(specs, auto_approve=auto_approve) as mcp_client:
        schemas = mcp_client.schemas()
        label = (
            f"sandbox={'docker' if use_sandbox else 'disabled'} "
            f"mcp_tools={mcp_client.tool_names()}"
        )
        return await _run_loop_async(
            task=task,
            provider=provider,
            model=model,
            schemas=schemas,
            call_tool_fn=mcp_client.call_tool,
            max_steps=max_steps,
            verbose=verbose,
            label=label,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-agent coding assistant (Phases 1-4)")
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
        "--workspace-dir",
        default=str(DEFAULT_WORKSPACE),
        help="Target project folder (defaults to workspace/).",
    )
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
        "--mcp",
        action="store_true",
        help="Discover and execute tools over stdio MCP servers (workspace + RAG).",
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="When using --mcp, exclude the RAG MCP server.",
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

    if args.mcp:
        answer = asyncio.run(
            run_agent_mcp(
                task=task,
                provider=args.provider,
                model=args.model,
                max_steps=args.max_steps,
                workspace_dir=args.workspace_dir,
                sandbox=args.sandbox,
                auto_approve=args.auto_approve,
                include_rag=not args.no_rag,
            )
        )
    else:
        answer = run_agent(
            task=task,
            provider=args.provider,
            model=args.model,
            max_steps=args.max_steps,
            workspace_dir=args.workspace_dir,
            sandbox=args.sandbox,
            auto_approve=args.auto_approve,
        )
    print("\n--- Final Answer ---\n" + answer)


if __name__ == "__main__":
    main()
