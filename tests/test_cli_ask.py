"""`contextcraft ask` with fakes: no database, no provider APIs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import typer
from rich.console import Console

from contextcraft.cli import main as cli
from contextcraft.embeddings.base import embedding_fingerprint
from contextcraft.models import ChunkType, CodeChunk, Language, Repository, SearchResult


class _Embedder:
    """Has only ``embed_query``: a question must be embedded in the query form."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.0] * 1536


class _LLM:
    async def stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
        yield "ok"


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Embedder:
    repo = Repository(
        id=uuid4(),
        name="demo",
        local_path=str(tmp_path),
        embedding_fingerprint=embedding_fingerprint(),
    )
    chunk = CodeChunk(
        repo_id=repo.id,
        file_path="a.py",
        chunk_type=ChunkType.FUNCTION,
        name="f",
        content="def f(): ...",
        start_line=1,
        end_line=1,
        language=Language.PYTHON,
    )

    async def noop(*_: Any, **__: Any) -> None:
        return None

    async def list_repositories() -> list[Repository]:
        return [repo]

    async def hybrid_search(**_: Any) -> list[SearchResult]:
        return [SearchResult(chunk=chunk, score=0.5, rank=1)]

    emb = _Embedder()
    monkeypatch.setattr(cli, "run_migrations", noop)
    monkeypatch.setattr(cli, "close_pool", noop)
    monkeypatch.setattr(cli.chunks_repo, "list_repositories", list_repositories)
    monkeypatch.setattr(cli, "hybrid_search", hybrid_search)
    monkeypatch.setattr(cli, "_get_embedder", lambda: emb)
    monkeypatch.setattr(cli, "_get_llm", lambda *_, **__: _LLM())
    monkeypatch.setattr(cli.settings, "embedding_provider", "gemini")
    monkeypatch.setattr(cli.settings, "gemini_api_key", "test")
    monkeypatch.setattr(cli.settings, "rerank_enabled", False)
    return emb


async def test_ask_embeds_the_question_as_a_query(embedder: _Embedder) -> None:
    await cli._ask_async("where is f?", None, False, None, True, False)
    assert embedder.queries == ["where is f?"]


async def test_ask_model_reaches_the_llm_factory(
    embedder: _Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []

    def get_llm(model: str | None = None) -> _LLM:
        seen.append(model)
        return _LLM()

    monkeypatch.setattr(cli, "_get_llm", get_llm)
    monkeypatch.setattr(cli.settings, "llm_provider", "gemini")
    await cli._ask_async("q", None, False, None, True, False, model="gemini-4-hydrogen")
    assert seen == ["gemini-4-hydrogen"]


@pytest.mark.parametrize(
    ("provider", "model"), [("gemini", "gpt-4o"), ("openai", "gemini-4-hydrogen")]
)
async def test_ask_refuses_a_bad_model_before_any_work(
    embedder: _Embedder, monkeypatch: pytest.MonkeyPatch, provider: str, model: str
) -> None:
    monkeypatch.setattr(cli.settings, "llm_provider", provider)
    with pytest.raises(typer.Exit):
        await cli._ask_async("q", None, False, None, True, False, model=model)
    assert embedder.queries == []


def test_get_llm_passes_the_model_to_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.settings, "llm_provider", "gemini")
    monkeypatch.setattr(cli.settings, "gemini_api_key", "test")
    assert cli._get_llm("gemini-4-hydrogen").model == "gemini-4-hydrogen"  # type: ignore[attr-defined]
    assert cli._get_llm().model == cli.settings.gemini_chat_model  # type: ignore[attr-defined]


def _recorded_console(monkeypatch: pytest.MonkeyPatch) -> Console:
    out = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", out)
    return out


async def test_ask_warns_when_the_repo_was_embedded_differently(
    embedder: _Embedder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = _recorded_console(monkeypatch)
    monkeypatch.setattr(cli.settings, "embedding_model", "gemini-embedding-3")
    await cli._ask_async("q", None, False, None, True, False)
    text = out.export_text()
    assert "demo: indexed with a different embedding model" in text
    assert f"contextcraft index {tmp_path}" in text


async def test_ask_is_quiet_when_the_fingerprint_matches(
    embedder: _Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _recorded_console(monkeypatch)
    await cli._ask_async("q", None, False, None, True, False)
    assert "different embedding model" not in out.export_text()


def test_stale_warning_quotes_paths_with_spaces() -> None:
    """The suggested command must survive a paste into PowerShell or bash."""
    from contextcraft.embeddings.base import stale_embedding_warning

    spaced = Repository(name="r", local_path=r"C:\My Projects\r")
    plain = Repository(name="p", local_path=r"C:\src\p")
    warning = stale_embedding_warning([spaced, plain]) or ""
    assert r'contextcraft index "C:\My Projects\r"' in warning
    assert r"contextcraft index C:\src\p" in warning


async def test_ask_include_tests_reaches_search(
    embedder: _Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    async def hybrid_search(**kw: Any) -> list[SearchResult]:
        seen.append(kw.get("include_tests"))
        return []

    monkeypatch.setattr(cli, "hybrid_search", hybrid_search)
    await cli._ask_async("q", None, False, None, True, False, include_tests=True)
    await cli._ask_async("q", None, False, None, True, False)
    assert seen == [True, False]


def test_stale_warning_for_a_repo_without_recorded_vectors() -> None:
    """A NULL fingerprint (never embedded, or indexed before fingerprints) isn't a model change."""
    from contextcraft.embeddings.base import stale_embedding_warning

    warning = stale_embedding_warning([Repository(name="r", local_path="/r")]) or ""
    assert "r: has no vectors from the current embedding model" in warning
    assert "different embedding model" not in warning
    assert "contextcraft index /r" in warning


async def test_ask_keeps_test_chunks_down_weighted_after_reranking(
    embedder: _Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextcraft.reranker.cohere as cohere

    def result(path: str, score: float) -> SearchResult:
        chunk = CodeChunk(
            file_path=path,
            chunk_type=ChunkType.FUNCTION,
            name="f",
            content="def f(): ...",
            start_line=1,
            end_line=1,
            language=Language.PYTHON,
        )
        return SearchResult(chunk=chunk, score=score, rank=1)

    class _Reranker:
        async def rerank(self, query: str, results: list[SearchResult], top_n: int) -> Any:
            return [result("tests/test_a.py", 0.9), result("src/a.py", 0.8)]

    seen: list[list[str]] = []

    def build_context(results: list[SearchResult], **_: Any) -> str:
        seen.append([r.chunk.file_path for r in results])
        return ""

    monkeypatch.setattr(cohere, "CohereReranker", _Reranker)
    monkeypatch.setattr(cli, "build_context", build_context)
    monkeypatch.setattr(cli.settings, "rerank_enabled", True)
    monkeypatch.setattr(cli.settings, "cohere_api_key", "test")
    await cli._ask_async("q", None, False, None, False, False)
    assert seen == [["src/a.py", "tests/test_a.py"]]


async def test_ask_warns_when_the_repo_is_partially_embedded(
    embedder: _Embedder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    partial = Repository(
        id=uuid4(),
        name="fastapi",
        local_path=str(tmp_path),
        embedding_fingerprint=embedding_fingerprint(),
        chunk_count=5581,
        embedded_chunks=3000,
    )

    async def list_repositories() -> list[Repository]:
        return [partial]

    monkeypatch.setattr(cli.chunks_repo, "list_repositories", list_repositories)
    out = _recorded_console(monkeypatch)
    await cli._ask_async("q", None, False, None, True, False)
    assert "fastapi: 3,000/5,581 chunks embedded" in out.export_text()
