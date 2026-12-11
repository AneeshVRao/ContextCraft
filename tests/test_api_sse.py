"""/ask must stream JSON events the web UI can parse (web/src/lib/types.ts AskResponseEvent)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, ClassVar
from uuid import uuid4

import httpx
import pytest

import contextcraft.llm.gemini as gemini_llm
from contextcraft.api import main as api
from contextcraft.embeddings.base import embedding_fingerprint
from contextcraft.models import ChunkType, CodeChunk, Language, Repository, SearchResult


class _Embedder:
    """Has only ``embed_query``: a question must be embedded in the query form."""

    queries: ClassVar[list[str]] = []

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.0] * 1536


class _LLM:
    def __init__(self, model: str | None = None) -> None:
        pass

    async def stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
        for tok in ("Hello", " world"):
            yield tok


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CodeChunk:
    repo = Repository(
        id=uuid4(),
        name="demo",
        local_path=str(tmp_path),
        embedding_fingerprint=embedding_fingerprint(),
    )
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
    api.limiter.reset()  # /ask allows 10/minute; each test starts with a fresh budget
    return chunk


async def _ask(headers: dict[str, str] | None = None, **body: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.post(
            "/ask", json={"question": "what is f?", **body}, headers=headers or {}
        )


async def test_ask_passes_rate_limiter(stubbed: CodeChunk) -> None:
    resp = await _ask()
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")


async def test_ask_embeds_the_question_as_a_query(stubbed: CodeChunk) -> None:
    _Embedder.queries.clear()
    resp = await _ask()
    assert resp.status_code == 200
    assert _Embedder.queries == ["what is f?"]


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
    def __init__(self, model: str | None = None) -> None:
        pass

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


async def test_multi_repo_context_reads_each_repo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repos, chunks = [], []
    for label in ("A", "B"):
        root = tmp_path / label
        root.mkdir()
        (root / "a.py").write_text(f"def f():\n    return '{label}-only'\n", encoding="utf-8")
        repo = Repository(id=uuid4(), name=label, local_path=str(root))
        repos.append(repo)
        chunks.append(
            CodeChunk(
                repo_id=repo.id,
                file_path="a.py",
                chunk_type=ChunkType.FUNCTION,
                name="f",
                content="def f(): ...",
                start_line=1,
                end_line=2,
                language=Language.PYTHON,
            )
        )
    seen: list[str] = []

    class _CaptureLLM:
        def __init__(self, model: str | None = None) -> None:
            pass

        async def stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
            seen.append(user_message)
            yield "ok"

    async def list_repositories() -> list[Repository]:
        return repos

    async def hybrid_search(**_: Any) -> list[SearchResult]:
        return [SearchResult(chunk=c, score=0.5, rank=i) for i, c in enumerate(chunks)]

    monkeypatch.setattr(api.chunks_repo, "list_repositories", list_repositories)
    monkeypatch.setattr(api, "hybrid_search", hybrid_search)
    monkeypatch.setattr(api, "GeminiEmbedder", _Embedder)
    monkeypatch.setattr(gemini_llm, "GeminiLLM", _CaptureLLM)
    monkeypatch.setattr(api.settings, "embedding_provider", "gemini")
    monkeypatch.setattr(api.settings, "gemini_api_key", "test")
    monkeypatch.setattr(api.settings, "llm_provider", "gemini")
    monkeypatch.setattr(api.settings, "rerank_enabled", False)

    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/ask", json={"question": "f?", "all_repos": True})
    assert resp.status_code == 200
    assert "A-only" in seen[0] and "B-only" in seen[0]


class _RecordingLLM(_LLM):
    models: ClassVar[list[str | None]] = []

    def __init__(self, model: str | None = None) -> None:
        self.models.append(model)


async def test_ask_model_opts_into_hydrogen(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gemini_llm, "GeminiLLM", _RecordingLLM)
    monkeypatch.setattr(api.settings, "api_token", "s3cret")
    _RecordingLLM.models.clear()
    auth = {"Authorization": "Bearer s3cret"}
    assert (await _ask(headers=auth, model="gemini-4-hydrogen")).status_code == 200
    assert (await _ask()).status_code == 200  # the default model needs no token
    assert _RecordingLLM.models == ["gemini-4-hydrogen", None]


@pytest.mark.parametrize(
    ("token", "headers", "status"),
    [
        ("", {}, 403),  # no token configured: hydrogen is off
        ("", {"Authorization": "Bearer "}, 403),
        ("s3cret", {}, 401),
        ("s3cret", {"Authorization": "Bearer wrong"}, 401),
    ],
)
async def test_ask_hydrogen_needs_the_api_token(
    stubbed: CodeChunk,
    monkeypatch: pytest.MonkeyPatch,
    token: str,
    headers: dict[str, str],
    status: int,
) -> None:
    monkeypatch.setattr(gemini_llm, "GeminiLLM", _RecordingLLM)
    monkeypatch.setattr(api.settings, "api_token", token)
    _Embedder.queries.clear()
    _RecordingLLM.models.clear()
    resp = await _ask(headers=headers, model="gemini-4-hydrogen")
    assert resp.status_code == status
    assert "CONTEXTCRAFT_API_TOKEN" in resp.json()["detail"] or status == 401
    assert _Embedder.queries == [] and _RecordingLLM.models == []  # refused before any cost


@pytest.mark.parametrize(
    ("token", "headers", "model", "status"),
    [
        ("", {}, None, 403),  # hydrogen as the server default is off without a token
        ("s3cret", {}, None, 401),
        ("s3cret", {"Authorization": "Bearer s3cret"}, None, 200),
        ("", {}, "gemini-3.5-flash-lite", 200),  # opting out of the default needs no token
    ],
)
async def test_ask_hydrogen_default_needs_the_api_token(
    stubbed: CodeChunk,
    monkeypatch: pytest.MonkeyPatch,
    token: str,
    headers: dict[str, str],
    model: str | None,
    status: int,
) -> None:
    monkeypatch.setattr(gemini_llm, "GeminiLLM", _RecordingLLM)
    monkeypatch.setattr(api.settings, "api_token", token)
    monkeypatch.setattr(api.settings, "gemini_chat_model", "gemini-4-hydrogen")
    _Embedder.queries.clear()
    resp = await _ask(headers=headers, model=model)
    assert resp.status_code == status
    if status != 200:
        assert _Embedder.queries == []  # refused before any cost


async def test_ask_model_outside_the_allowlist_is_422(stubbed: CodeChunk) -> None:
    assert (await _ask(model="gpt-4o")).status_code == 422


async def test_ask_model_with_a_non_gemini_provider_is_400(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextcraft.llm.anthropic as anthropic_llm

    monkeypatch.setattr(anthropic_llm, "AnthropicLLM", _LLM)  # never reach the real API
    monkeypatch.setattr(api.settings, "llm_provider", "anthropic")
    resp = await _ask(model="gemini-4-hydrogen")
    assert resp.status_code == 400
    assert "gemini" in resp.json()["detail"].lower()


async def test_ask_warns_when_the_repo_was_embedded_differently(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(api.settings, "embedding_model", "gemini-embedding-3")
    resp = await _ask()
    events = [
        json.loads(line[len("data:") :])
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    assert [e["type"] for e in events] == ["warning", "token", "token", "sources", "done"]
    assert events[0]["content"].startswith("demo: indexed with a different embedding model")
    assert f"contextcraft index {tmp_path}" in events[0]["content"]


async def test_ask_include_tests_reaches_search(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    async def hybrid_search(**kw: Any) -> list[SearchResult]:
        seen.append(kw.get("include_tests"))
        return [SearchResult(chunk=stubbed, score=0.5, rank=1)]

    monkeypatch.setattr(api, "hybrid_search", hybrid_search)
    await _ask(include_tests=True)
    await _ask()
    assert seen == [True, False]


async def test_no_results_404_still_carries_the_stale_warning(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def hybrid_search(**_: Any) -> list[SearchResult]:
        return []

    monkeypatch.setattr(api, "hybrid_search", hybrid_search)
    monkeypatch.setattr(api.settings, "embedding_model", "gemini-embedding-3")
    resp = await _ask()
    assert resp.status_code == 404
    detail = resp.json()["detail"]
    assert detail.startswith("No relevant code found")
    assert "contextcraft index" in detail


def _reranked_pair(stubbed: CodeChunk) -> tuple[SearchResult, SearchResult]:
    test = stubbed.model_copy(update={"file_path": "tests/test_a.py", "name": "test_f"})
    return SearchResult(chunk=test, score=0.9, rank=1), SearchResult(
        chunk=stubbed, score=0.8, rank=2
    )


@pytest.mark.parametrize(
    ("include_tests", "first"), [(False, "pkg/a.py"), (True, "tests/test_a.py")]
)
async def test_test_chunks_stay_down_weighted_after_reranking(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch, include_tests: bool, first: str
) -> None:
    """The reranker re-sorts by its own score: the penalty must survive it."""
    test, source = _reranked_pair(stubbed)

    class _Reranker:
        async def rerank(self, query: str, results: list[SearchResult], top_n: int) -> Any:
            return [test.model_copy(deep=True), source.model_copy(deep=True)]

    monkeypatch.setattr(api, "CohereReranker", _Reranker)
    monkeypatch.setattr(api.settings, "rerank_enabled", True)
    monkeypatch.setattr(api.settings, "cohere_api_key", "test")
    resp = await _ask(include_tests=include_tests)
    sources = next(
        json.loads(line[len("data:") :])["sources"]
        for line in resp.text.splitlines()
        if line.startswith("data:") and '"sources"' in line
    )
    assert sources[0]["file_path"] == first


@pytest.mark.parametrize("default", ["models/gemini-4-hydrogen", "gemini-4-hydrogen-preview"])
async def test_ask_hydrogen_default_variants_need_the_api_token(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch, default: str
) -> None:
    monkeypatch.setattr(gemini_llm, "GeminiLLM", _RecordingLLM)
    monkeypatch.setattr(api.settings, "api_token", "")
    monkeypatch.setattr(api.settings, "gemini_chat_model", default)
    _RecordingLLM.models.clear()
    assert (await _ask()).status_code == 403
    assert (await _ask(model="gemini-3.5-flash-lite")).status_code == 200
    assert _RecordingLLM.models == ["gemini-3.5-flash-lite"]


async def test_ask_shows_partial_and_stale_warnings_together(
    stubbed: CodeChunk, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    partial = Repository(
        id=uuid4(), name="demo", local_path=str(tmp_path), chunk_count=10, embedded_chunks=4
    )

    async def list_repositories() -> list[Repository]:
        return [partial]  # no fingerprint stored, so it is also stale

    monkeypatch.setattr(api.chunks_repo, "list_repositories", list_repositories)
    resp = await _ask()
    warnings = [
        json.loads(line[len("data:") :])["content"]
        for line in resp.text.splitlines()
        if line.startswith("data:") and '"warning"' in line
    ]
    assert len(warnings) == 1
    assert "has no vectors from the current embedding model" in warnings[0]
    assert "demo: 4/10 chunks embedded" in warnings[0]
