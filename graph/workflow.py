"""LangGraph orchestrator wiring Planner -> Docs/RAG -> Coder -> Reviewer over MCP."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import (
    AgentProviders,
    plan_task,
    run_coder_agent,
    run_docs_agent,
    run_reviewer,
)
from tools.mcp_client import MCPClientManager, build_default_mcp_specs
from tools.sandbox import DockerSandbox
from tools.workspace import DEFAULT_WORKSPACE


class AssistantState(TypedDict):
    """Shared graph state passed across Planner, Docs, Coder, and Reviewer nodes."""

    task: str
    plan: dict[str, Any] | None
    docs_notes: str
    coder_summary: str
    review_feedback: str
    issues: list[str]
    approved: bool
    retries: int
    max_retries: int
    final_answer: str
    trace: list[str]


def _route_after_review(state: AssistantState) -> str:
    if state["approved"] or state["retries"] > state["max_retries"]:
        return "finalize"
    return "coder"


def build_workflow(
    mcp_client: MCPClientManager,
    providers: AgentProviders = AgentProviders(),
    verbose: bool = True,
) -> Any:
    """Compile a LangGraph workflow connected to the active MCPClientManager."""

    async def planner_node(state: AssistantState) -> dict[str, Any]:
        workspace_listing = await mcp_client.call_tool("list_files", {"path": "."})
        available_docs = "(RAG disabled)"
        if "list_company_docs" in mcp_client.tool_names():
            available_docs = await mcp_client.call_tool("list_company_docs", {})

        plan = await asyncio.to_thread(
            plan_task,
            state["task"],
            workspace_listing,
            available_docs,
            providers.planner,
        )
        if verbose:
            print(f"[planner] ({providers.planner}) goal={plan.goal} needs_docs={plan.needs_docs}")
            for step in plan.steps:
                print(f"  {step.id}. [{step.agent}] {step.instruction}")

        return {
            "plan": plan.model_dump(),
            "trace": [*state["trace"], f"planner({providers.planner}): {len(plan.steps)} step(s)"],
        }

    async def docs_node(state: AssistantState) -> dict[str, Any]:
        plan = state["plan"] or {}
        docs_steps = [s["instruction"] for s in plan.get("steps", []) if s.get("agent") == "docs"]
        needs_docs = bool(plan.get("needs_docs")) or bool(docs_steps)

        if not needs_docs or "search_company_docs" not in mcp_client.tool_names():
            notes = "No internal docs lookup needed."
            if verbose:
                print(f"[docs] skipped ({notes})")
            return {"docs_notes": notes, "trace": [*state["trace"], "docs: skipped"]}

        instructions = docs_steps or [f"Search company docs for rules relevant to: {state['task']}"]
        notes = await run_docs_agent(
            task=state["task"],
            instructions=instructions,
            mcp_client=mcp_client,
            provider=providers.docs,
            verbose=verbose,
        )
        return {"docs_notes": notes, "trace": [*state["trace"], f"docs({providers.docs})"]}

    async def coder_node(state: AssistantState) -> dict[str, Any]:
        plan = state["plan"] or {}
        coder_steps = [s["instruction"] for s in plan.get("steps", []) if s.get("agent") == "coder"]
        instructions = coder_steps or [state["task"]]

        summary = await run_coder_agent(
            task=state["task"],
            instructions=instructions,
            docs_notes=state["docs_notes"],
            review_feedback=state["review_feedback"],
            mcp_client=mcp_client,
            provider=providers.coder,
            verbose=verbose,
        )
        attempt = state["retries"] + 1
        return {
            "coder_summary": summary,
            "trace": [*state["trace"], f"coder({providers.coder}) attempt={attempt}"],
        }

    async def reviewer_node(state: AssistantState) -> dict[str, Any]:
        plan = state["plan"] or {}
        verdict = await run_reviewer(
            task=state["task"],
            plan_goal=str(plan.get("goal", state["task"])),
            docs_notes=state["docs_notes"],
            coder_summary=state["coder_summary"],
            mcp_client=mcp_client,
            provider=providers.reviewer,
        )
        if verbose:
            status = "APPROVED" if verdict.approved else "CHANGES REQUESTED"
            print(f"[reviewer] ({providers.reviewer}) {status}: {verdict.feedback}")

        next_retries = state["retries"] if verdict.approved else state["retries"] + 1
        feedback = verdict.feedback
        if verdict.issues:
            feedback += "\nIssues:\n" + "\n".join(f"- {issue}" for issue in verdict.issues)

        return {
            "approved": verdict.approved,
            "review_feedback": feedback,
            "issues": verdict.issues,
            "retries": next_retries,
            "trace": [
                *state["trace"],
                f"reviewer({providers.reviewer}): {'approved' if verdict.approved else 'rejected'}",
            ],
        }

    async def finalize_node(state: AssistantState) -> dict[str, Any]:
        plan = state["plan"] or {}
        status = "APPROVED" if state["approved"] else f"STOPPED (max_retries={state['max_retries']} reached)"
        parts = [
            f"Status: {status}",
            f"Goal: {plan.get('goal', state['task'])}",
        ]
        if state["docs_notes"] and state["docs_notes"] != "No internal docs lookup needed.":
            parts.append(f"Documentation Notes:\n{state['docs_notes']}")
        parts.append(f"Implementation Summary:\n{state['coder_summary']}")
        parts.append(f"Review:\n{state['review_feedback']}")
        parts.append("Trace: " + " -> ".join(state["trace"]))
        return {"final_answer": "\n\n".join(parts)}

    graph = StateGraph(AssistantState)
    graph.add_node("planner", planner_node)
    graph.add_node("docs", docs_node)
    graph.add_node("coder", coder_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "docs")
    graph.add_edge("docs", "coder")
    graph.add_edge("coder", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        _route_after_review,
        {"coder": "coder", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


async def run_multi_agent(
    task: str,
    providers: AgentProviders = AgentProviders(),
    workspace_dir: Path | str = DEFAULT_WORKSPACE,
    sandbox: bool | None = None,
    auto_approve: bool = False,
    include_rag: bool = True,
    max_retries: int = 2,
    verbose: bool = True,
) -> AssistantState:
    """Run the full Phase 5 LangGraph multi-agent workflow over stdio MCP servers."""
    use_sandbox = DockerSandbox.is_docker_available() if sandbox is None else sandbox
    specs = build_default_mcp_specs(
        workspace_dir=workspace_dir,
        enable_sandbox=use_sandbox,
        include_rag=include_rag,
    )
    async with MCPClientManager(specs, auto_approve=auto_approve) as mcp_client:
        workflow = build_workflow(mcp_client=mcp_client, providers=providers, verbose=verbose)
        initial_state: AssistantState = {
            "task": task,
            "plan": None,
            "docs_notes": "",
            "coder_summary": "",
            "review_feedback": "",
            "issues": [],
            "approved": False,
            "retries": 0,
            "max_retries": max_retries,
            "final_answer": "",
            "trace": [],
        }
        return await workflow.ainvoke(initial_state)
