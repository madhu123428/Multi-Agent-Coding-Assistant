"""Unit and graph-routing tests for Phase 5 multi-agent orchestration."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from agents.coder_agent import CODER_TOOLS
from agents.docs_agent import DOCS_TOOLS
from agents.schemas import AgentProviders, ExecutionPlan, PlanStep, ReviewVerdict, filter_tool_schemas, structured_chat
from graph.workflow import build_workflow
from llm.client import ProviderConfig


class MultiAgentSchemaTests(unittest.TestCase):
    def test_structured_chat_retries_and_strips_fences(self) -> None:
        cfg = ProviderConfig(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            model_env="GROQ_MODEL",
            default_model="openai/gpt-oss-120b",
        )
        bad_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))])
        good_json = json.dumps({"approved": True, "feedback": "Looks good.", "issues": []})
        good_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{good_json}\n```"))]
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [bad_resp, good_resp]

        with patch("agents.schemas.create_client", return_value=(mock_client, cfg, cfg.default_model)):
            verdict = structured_chat(
                schema_cls=ReviewVerdict,
                system_prompt="sys",
                user_prompt="usr",
                provider="groq",
            )

        self.assertTrue(verdict.approved)
        self.assertEqual(verdict.feedback, "Looks good.")
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)

    def test_filter_tool_schemas_separates_docs_and_coder_tools(self) -> None:
        all_tools = [
            {"type": "function", "function": {"name": name}}
            for name in ["list_files", "read_file", "write_file", "run_command", "search_company_docs", "list_company_docs"]
        ]
        docs_names = {s["function"]["name"] for s in filter_tool_schemas(all_tools, DOCS_TOOLS)}
        coder_names = {s["function"]["name"] for s in filter_tool_schemas(all_tools, CODER_TOOLS)}
        self.assertEqual(docs_names, {"search_company_docs", "list_company_docs"})
        self.assertEqual(coder_names, {"list_files", "read_file", "write_file", "run_command"})


class WorkflowRoutingTests(unittest.TestCase):
    def _fake_mcp(self) -> MagicMock:
        mcp = MagicMock()
        mcp.tool_names.return_value = [
            "list_files",
            "read_file",
            "write_file",
            "search_company_docs",
            "list_company_docs",
        ]
        mcp.call_tool = AsyncMock(side_effect=lambda name, _args: "security_policy.pdf" if name == "list_company_docs" else "(empty)")
        return mcp

    def test_reviewer_rejection_loops_back_to_coder_and_then_approves(self) -> None:
        plan = ExecutionPlan(
            goal="Implement rate limiter",
            needs_docs=True,
            steps=[
                PlanStep(id=1, agent="docs", instruction="Check rate limits"),
                PlanStep(id=2, agent="coder", instruction="Write rate_limiter.py"),
            ],
        )
        verdicts = [
            ReviewVerdict(approved=False, feedback="Missing Retry-After header.", issues=["Add Retry-After"]),
            ReviewVerdict(approved=True, feedback="All checks pass.", issues=[]),
        ]

        async def _run() -> dict:
            workflow = build_workflow(self._fake_mcp(), providers=AgentProviders(), verbose=False)
            return await workflow.ainvoke(
                {
                    "task": "Add rate limiting",
                    "plan": None,
                    "docs_notes": "",
                    "coder_summary": "",
                    "review_feedback": "",
                    "issues": [],
                    "approved": False,
                    "retries": 0,
                    "max_retries": 2,
                    "final_answer": "",
                    "trace": [],
                }
            )

        with (
            patch("graph.workflow.plan_task", return_value=plan),
            patch("graph.workflow.run_docs_agent", new=AsyncMock(return_value="100 req/min [security_policy.pdf p.2]")),
            patch("graph.workflow.run_coder_agent", new=AsyncMock(side_effect=["Attempt 1", "Attempt 2"])) as mock_coder,
            patch("graph.workflow.run_reviewer", new=AsyncMock(side_effect=verdicts)),
        ):
            final = asyncio.run(_run())

        self.assertTrue(final["approved"])
        self.assertEqual(final["retries"], 1)
        self.assertEqual(mock_coder.await_count, 2)
        self.assertIn("Status: APPROVED", final["final_answer"])

    def test_retry_cap_stops_infinite_review_loops(self) -> None:
        plan = ExecutionPlan(
            goal="Fix bug",
            needs_docs=False,
            steps=[PlanStep(id=1, agent="coder", instruction="Fix stats.py")],
        )
        reject = ReviewVerdict(approved=False, feedback="Still failing.", issues=["Broken edge case"])

        async def _run() -> dict:
            workflow = build_workflow(self._fake_mcp(), providers=AgentProviders(), verbose=False)
            return await workflow.ainvoke(
                {
                    "task": "Fix stats",
                    "plan": None,
                    "docs_notes": "",
                    "coder_summary": "",
                    "review_feedback": "",
                    "issues": [],
                    "approved": False,
                    "retries": 0,
                    "max_retries": 1,
                    "final_answer": "",
                    "trace": [],
                }
            )

        with (
            patch("graph.workflow.plan_task", return_value=plan),
            patch("graph.workflow.run_coder_agent", new=AsyncMock(return_value="Tried fix")) as mock_coder,
            patch("graph.workflow.run_reviewer", new=AsyncMock(return_value=reject)),
        ):
            final = asyncio.run(_run())

        self.assertFalse(final["approved"])
        self.assertEqual(final["retries"], 2)
        self.assertEqual(mock_coder.await_count, 2)
        self.assertIn("STOPPED (max_retries=1 reached)", final["final_answer"])


if __name__ == "__main__":
    unittest.main()
