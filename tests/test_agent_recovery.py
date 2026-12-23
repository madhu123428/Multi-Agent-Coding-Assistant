"""Unit tests for agent loop recovery on provider tool-call JSON errors."""

from __future__ import annotations

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openai import BadRequestError

from agent import run_agent
from llm.client import ProviderConfig


def _make_bad_request(message: str) -> BadRequestError:
    resp = MagicMock()
    resp.status_code = 400
    resp.headers = {}
    return BadRequestError(message=message, response=resp, body={"error": {"message": message}})


class AgentRecoveryTests(unittest.TestCase):
    def test_retries_when_provider_rejects_malformed_tool_json(self) -> None:
        cfg = ProviderConfig(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            model_env="GROQ_MODEL",
            default_model="openai/gpt-oss-120b",
        )
        ok_msg = SimpleNamespace(content="Recovered cleanly.", tool_calls=None)
        err = _make_bad_request("Failed to parse tool call arguments as JSON")

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("agent.create_client", return_value=(MagicMock(), cfg, cfg.default_model)),
            patch("agent.chat_with_tools", side_effect=[err, ok_msg]) as mock_chat,
        ):
            result = run_agent(
                task="Say hi",
                provider="groq",
                workspace_dir=tmpdir,
                sandbox=False,
                verbose=False,
            )

        self.assertEqual(result, "Recovered cleanly.")
        self.assertEqual(mock_chat.call_count, 2)


if __name__ == "__main__":
    unittest.main()
