"""/ask must stream JSON events the web UI can parse (web/src/lib/types.ts AskResponseEvent)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

import contextcraft.llm.gemini as gemini_llm
from contextcraft.api import main as api
from contextcraft.models import ChunkType, CodeChunk, Language, Repository, SearchResult


class _Embedder:
    async def embed_single(self, text: str) -> list[float]:
        return [0.0] * 1536


class _LLM:
    async def stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
        for tok in ("Hello", " world"):
            yield tok


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CodeChunk:
    repo = Repository(id=uuid4(), name="demo", local_path=str(tmp_path))
    chunk = CodeChunk(
        repo_id=repo.id,
        file_path="pkg/a.py",
        chunk_type=ChunkType.FUNCTION,
        name="f",
        content="def f():\n    return 1\n",
        start_line=1,
        end_line=2,
        language=Language.PYTHON,
        git_blame={"last_commit": "abc123", "last_author": "dev"},
    )

    async def list_repositories() -> list[Repository]:
        return [repo]

    async def hybrid_search(**_: Any) -> list[SearchResult]:
        return [SearchResult(chunk=chunk, score=0.5, rank=1)]

    monkeypatch.setattr(api.chunks_repo, "list_repositories", list_repositories)
    monkeypatch.setattr(api, "hybrid_search", hybrid_search)
    monkeypatch.setattr(api, "GeminiEmbedder", _Embedder)
    monkeypatch.setattr(gemini_llm, "GeminiLLM", _LLM)
    monkeypatch.setattr(api.settings, "embedding_provider", "gemini")
    monkeypatch.setattr(api.settings, "gemini_api_key", "test")
    monkeypatch.setattr(api.settings, "llm_provider", "gemini")
    monkeypatch.setattr(api.settings, "rerank_enabled", False)
    return chunk


async def _ask() -> httpx.Response:
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.post("/ask", json={"question": "what is f?"})


async def test_ask_passes_rate_limiter(stubbed: CodeChunk) -> None:
    resp = await _ask()
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")


async def test_ask_streams_json_events(stubbed: CodeChunk) -> None:
    resp = await _ask()
    assert resp.status_code == 200

    events = [
        json.loads(line[len("data:") :])
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    assert [e["type"] for e in events] == ["token", "token", "sources", "done"]
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Hello world"

    (src,) = events[2]["sources"]
    assert src["id"] == str(stubbed.id)
    assert src["file_path"] == "pkg/a.py"
    assert (src["start_line"], src["end_line"]) == (1, 2)
    assert src["content"] == stubbed.content
    assert src["name"] == "f"
    assert src["chunk_type"] == "function"
    assert src["similarity_score"] == 0.5


class _FailingLLM:
    async def stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
        yield "Partial"
        raise RuntimeError("quota exceeded for key AIza-secret")


async def test_llm_error_mid_stream_sends_error_then_done(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gemini_llm, "GeminiLLM", _FailingLLM)
    resp = await _ask()
    events = [
        json.loads(line[len("data:") :])
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    assert [e["type"] for e in events] == ["token", "error", "done"]
    assert events[1]["content"]
    assert "AIza" not in resp.text  # the raw exception never reaches the client
