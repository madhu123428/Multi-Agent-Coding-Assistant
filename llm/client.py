"""Hybrid OpenAI-compatible LLM client supporting free APIs (Groq, Gemini) and local Ollama."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for an OpenAI-compatible LLM provider."""

    name: str
    base_url: str
    api_key_env: str | None
    model_env: str
    default_model: str
    is_local: bool = False


PROVIDERS: dict[str, ProviderConfig] = {
    "groq": ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        default_model="openai/gpt-oss-120b",
    ),
    "gemini": ProviderConfig(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_env="GEMINI_API_KEY",
        model_env="GEMINI_MODEL",
        default_model="gemini-3.5-flash-lite",
    ),
    "ollama": ProviderConfig(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key_env=None,
        model_env="OLLAMA_MODEL",
        default_model="llama3.1:8b",
        is_local=True,
    ),
}


def resolve_provider(provider: str | None = None, model: str | None = None) -> tuple[ProviderConfig, str]:
    """Return the validated ProviderConfig and target model name."""
    name = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    if name not in PROVIDERS:
        valid = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"Unknown provider '{name}'. Choose from: {valid}")

    cfg = PROVIDERS[name]
    if cfg.is_local:
        cfg = ProviderConfig(
            name=cfg.name,
            base_url=os.getenv("OLLAMA_BASE_URL", cfg.base_url),
            api_key_env=None,
            model_env=cfg.model_env,
            default_model=cfg.default_model,
            is_local=True,
        )

    chosen_model = model or os.getenv(cfg.model_env) or os.getenv("LLM_MODEL") or cfg.default_model
    return cfg, chosen_model


def list_models(provider: str | None = None) -> list[str]:
    """Query the provider's /models endpoint and return sorted model IDs."""
    client, _, _ = create_client(provider=provider)
    return sorted(m.id for m in client.models.list().data)


def create_client(provider: str | None = None, model: str | None = None) -> tuple[OpenAI, ProviderConfig, str]:
    """Create an OpenAI SDK client bound to the selected provider."""
    cfg, chosen_model = resolve_provider(provider, model)

    if cfg.api_key_env:
        api_key = os.getenv(cfg.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Missing API key for '{cfg.name}'. Set {cfg.api_key_env} in your shell or .env file."
            )
    else:
        api_key = "ollama"

    client = OpenAI(base_url=cfg.base_url, api_key=api_key)
    return client, cfg, chosen_model


def chat_with_tools(
    client: OpenAI,
    cfg: ProviderConfig,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> Any:
    """Send a chat completion request, applying Ollama context settings when local."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
    }
    if cfg.is_local:
        num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        kwargs["extra_body"] = {"options": {"num_ctx": num_ctx}}

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message
