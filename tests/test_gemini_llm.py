"""Gemini LLM streaming: retry a 503 only before the first token arrives."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from google.genai import errors

from contextcraft.llm import gemini
from contextcraft.llm.gemini import GeminiLLM


def _err(code: int) -> errors.ServerError:
    status = "UNAVAILABLE" if code == 503 else "INTERNAL"
    return errors.ServerError(code, {"error": {"code": code, "message": "busy", "status": status}})


class _Chunk:
    def __init__(self, text: str) -> None:
        self.text = text


def _llm(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> tuple[GeminiLLM, list[float]]:
    """Each call takes the next outcome: an exception raised on open, or a list of items
    streamed in order (an exception item is raised mid-stream)."""
    llm = GeminiLLM(api_key="test")
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def generate_content_stream(**_: Any) -> AsyncIterator[_Chunk]:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

        async def gen() -> AsyncIterator[_Chunk]:
            for item in outcome:
                if isinstance(item, Exception):
                    raise item
                yield _Chunk(item)

        return gen()

    monkeypatch.setattr(gemini.asyncio, "sleep", sleep)
    monkeypatch.setattr(llm.client.aio.models, "generate_content_stream", generate_content_stream)
    return llm, sleeps


async def _collect(llm: GeminiLLM, tokens: list[str]) -> None:
    async for tok in llm.stream("sys", "user"):
        tokens.append(tok)


async def test_503_before_the_first_token_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    outcomes: list[Any] = [_err(503), [_err(503)], ["Hel", "lo"]]
    llm, sleeps = _llm(monkeypatch, outcomes)
    tokens: list[str] = []
    await _collect(llm, tokens)
    assert tokens == ["Hel", "lo"]
    assert outcomes == []
    assert sleeps == [2.0, 4.0]


async def test_503_three_times_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    outcomes: list[Any] = [_err(503), _err(503), _err(503), ["never"]]
    llm, _ = _llm(monkeypatch, outcomes)
    with pytest.raises(errors.ServerError):
        await _collect(llm, [])
    assert outcomes == [["never"]]


async def test_503_after_tokens_raises_without_replaying(monkeypatch: pytest.MonkeyPatch) -> None:
    outcomes: list[Any] = [["Hel", _err(503)], ["Hel", "lo"]]
    llm, sleeps = _llm(monkeypatch, outcomes)
    tokens: list[str] = []
    with pytest.raises(errors.ServerError):
        await _collect(llm, tokens)
    assert tokens == ["Hel"]
    assert sleeps == []


async def test_other_server_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    outcomes: list[Any] = [_err(500), ["ok"]]
    llm, _ = _llm(monkeypatch, outcomes)
    with pytest.raises(errors.ServerError):
        await _collect(llm, [])
    assert outcomes == [["ok"]]


async def test_generate_returns_empty_text_for_a_blocked_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK's ``response.text`` is None then; str() made it the word "None"."""
    llm = GeminiLLM(api_key="test")

    async def generate_content(**_: Any) -> Any:
        return type("R", (), {"text": None})()

    monkeypatch.setattr(llm.client.aio.models, "generate_content", generate_content)
    assert await llm.generate("system", "question") == ""
