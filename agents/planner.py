"""Planner agent: breaks a user coding request into a structured ExecutionPlan."""

from __future__ import annotations

import json

from agents.schemas import ExecutionPlan, structured_chat

PLANNER_SYSTEM_PROMPT = (
    "You are the Planner agent in a multi-agent coding assistant.\n"
    "Break the user's request into a small, clear sequence of steps assigned to:\n"
    "- 'docs': searching internal company PDFs for policies, standards, or architecture rules.\n"
    "- 'coder': inspecting workspace files, writing/editing code and tests, and running pytest in Docker.\n\n"
    "Rules:\n"
    "1. If the task mentions company policies, standards, security rules, architecture, or docs, "
    "set needs_docs=true and put 'docs' step(s) BEFORE 'coder' steps.\n"
    "2. Keep steps concise (typically 1-5 steps total).\n"
    "3. Respond ONLY with a valid JSON object matching the ExecutionPlan schema—no extra text."
)


def plan_task(
    task: str,
    workspace_listing: str,
    available_docs: str,
    provider: str = "groq",
    model: str | None = None,
) -> ExecutionPlan:
    """Generate a Pydantic-validated ExecutionPlan for the user's request."""
    schema_hint = json.dumps(ExecutionPlan.model_json_schema(), indent=2)
    user_prompt = (
        f"User task:\n{task}\n\n"
        f"Current workspace files:\n{workspace_listing}\n\n"
        f"Available company PDFs:\n{available_docs}\n\n"
        f"Output JSON matching this schema:\n{schema_hint}"
    )
    return structured_chat(
        schema_cls=ExecutionPlan,
        system_prompt=PLANNER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        provider=provider,
        model=model,
    )
