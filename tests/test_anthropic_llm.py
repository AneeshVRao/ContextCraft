"""The Anthropic provider must only pass kwargs the installed SDK accepts."""

from __future__ import annotations

import inspect
from typing import Any

from anthropic.resources.messages import AsyncMessages

from contextcraft.llm.anthropic import AnthropicLLM


class _Block:
    text = "ok"


class _Response:
    content = (_Block(),)


class _Stream:
    async def __aenter__(self) -> _Stream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    @property
    async def text_stream(self) -> Any:
        yield "o"
        yield "k"


class _FakeMessages:
    def __init__(self) -> None:
        self.calls: dict[str, dict[str, Any]] = {}

    async def create(self, **kwargs: Any) -> _Response:
        inspect.signature(AsyncMessages.create).bind(None, **kwargs)
        self.calls["create"] = kwargs
        return _Response()

    def stream(self, **kwargs: Any) -> _Stream:
        inspect.signature(AsyncMessages.stream).bind(None, **kwargs)
        self.calls["stream"] = kwargs
        return _Stream()


def _llm() -> tuple[AnthropicLLM, _FakeMessages]:
    llm = AnthropicLLM(api_key="test", model="claude-sonnet-5-5")
    fake = _FakeMessages()
    llm._client = type("C", (), {"messages": fake})()  # type: ignore[assignment]
    return llm, fake


async def test_generate_kwargs_match_sdk_signature() -> None:
    llm, _ = _llm()
    assert await llm.generate("sys", "hi") == "ok"


async def test_stream_kwargs_match_sdk_signature() -> None:
    llm, _ = _llm()
    assert [t async for t in llm.stream("sys", "hi")] == ["o", "k"]


def test_default_model_is_known_to_sdk() -> None:
    import typing

    from anthropic.types import ModelParam

    from contextcraft.config import Settings

    (known,) = [a for a in typing.get_args(ModelParam) if typing.get_origin(a) is typing.Literal]
    assert Settings.model_fields["anthropic_model"].default in typing.get_args(known)


def test_default_model_is_sonnet_for_cost() -> None:
    from contextcraft.config import Settings

    assert Settings.model_fields["anthropic_model"].default == "claude-sonnet-5-5"
