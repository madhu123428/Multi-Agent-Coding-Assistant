"""Pydantic schemas and role configuration for the Phase 5 multi-agent system."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from llm.client import create_client

T = TypeVar("T", bound=BaseModel)


class PlanStep(BaseModel):
    """A single actionable step assigned to either the docs or coder agent."""

    id: int = Field(..., ge=1)
    agent: Literal["docs", "coder"]
    instruction: str = Field(..., min_length=3)


class ExecutionPlan(BaseModel):
    """Structured task plan emitted by the Planner agent."""

    goal: str = Field(..., min_length=3)
    needs_docs: bool = False
    steps: list[PlanStep] = Field(..., min_length=1, max_length=8)


class ReviewVerdict(BaseModel):
    """Structured pass/fail verdict emitted by the Reviewer agent."""

    approved: bool
    feedback: str = Field(..., min_length=1)
    issues: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class AgentProviders:
    """Provider selection per agent role (hybrid free-API + local Ollama by default)."""

    planner: str = "groq"
    docs: str = "ollama"
    coder: str = "gemini"
    reviewer: str = "ollama"


def filter_tool_schemas(schemas: list[dict[str, Any]], allowed_names: set[str]) -> list[dict[str, Any]]:
    """Filter OpenAI tool schemas to only the tools allowed for a specific agent."""
    return [s for s in schemas if s.get("function", {}).get("name") in allowed_names]


def _extract_json_object(raw_text: str) -> str:
    """Extract a JSON object from raw model output, stripping markdown code fences if present."""
    stripped = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def structured_chat(
    schema_cls: type[T],
    system_prompt: str,
    user_prompt: str,
    provider: str,
    model: str | None = None,
    max_retries: int = 2,
) -> T:
    """Call an LLM and validate its JSON response against a Pydantic model with retries."""
    client, cfg, chosen_model = create_client(provider=provider, model=model)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        kwargs: dict[str, Any] = {"model": chosen_model, "messages": messages}
        if cfg.is_local:
            kwargs["extra_body"] = {"options": {"num_ctx": 8192}}

        resp = client.chat.completions.create(**kwargs)
        content = (resp.choices[0].message.content or "").strip()
        try:
            payload = _extract_json_object(content)
            return schema_cls.model_validate_json(payload)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt >= max_retries:
                break
            messages.append({"role": "assistant", "content": content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your output failed JSON schema validation ({exc}). "
                        f"Reply ONLY with a single valid JSON object matching:\n"
                        f"{json.dumps(schema_cls.model_json_schema(), indent=2)}"
                    ),
                }
            )

    raise RuntimeError(f"Failed to produce valid {schema_cls.__name__}: {last_err}")
