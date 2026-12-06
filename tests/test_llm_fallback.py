"""Groq-first / Ollama-fallback LLM wiring."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.assistant.chat_model import (
    ChatAssistantModel,
    ChatBackendError,
    FallbackChatBackend,
    build_assistant_model,
    build_chat_backend,
    groq_api_key_configured,
    llm_configured,
)
from src.config import Settings


@dataclass
class StubBackend:
    name: str
    reply: str = "ok"
    fail: bool = False

    def complete(self, messages: list[dict[str, str]]) -> str:
        _ = messages
        if self.fail:
            raise ChatBackendError(f"{self.name}_failed")
        return self.reply


def test_llm_configured_when_groq_or_ollama_url_present():
    assert llm_configured(
        Settings(_env_file=None, app_env="development", groq_api_key="x")  # type: ignore[call-arg]
    )
    assert llm_configured(Settings(_env_file=None, app_env="development"))  # type: ignore[call-arg]


def test_fallback_uses_second_backend_when_first_fails():
    backend = FallbackChatBackend(
        (StubBackend("groq", fail=True), StubBackend("ollama", reply="from-ollama"))
    )
    model = ChatAssistantModel(backend)
    assert model.rewrite_query("annual leave policy", 1) == "from-ollama"


def test_fallback_raises_when_all_backends_fail():
    backend = FallbackChatBackend(
        (StubBackend("groq", fail=True), StubBackend("ollama", fail=True))
    )
    with pytest.raises(ChatBackendError):
        backend.complete([{"role": "user", "content": "hi"}])


def test_build_orders_groq_before_ollama():
    settings = Settings(
        _env_file=None,
        app_env="development",
        groq_api_key="test-groq-key",
        groq_chat_model="test-groq-model",
        llm_base_url="http://localhost:11434/v1",
        ollama_chat_model="test-ollama-model",
    )  # type: ignore[call-arg]
    stack = build_chat_backend(settings)
    assert stack is not None
    names = [b.name for b in stack.backends]
    assert names == ["groq", "ollama"]


def test_build_assistant_model_none_without_config():
    settings = Settings(_env_file=None, app_env="development", llm_base_url="")  # type: ignore[call-arg]
    assert build_assistant_model(settings) is None
    assert not groq_api_key_configured(settings)