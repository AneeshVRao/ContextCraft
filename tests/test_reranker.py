"""Cohere reranker with a fake client: the configured model reaches the API call."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from contextcraft.models import ChunkType, CodeChunk, Language, SearchResult
from contextcraft.reranker import cohere as cohere_reranker


def _result(content: str) -> SearchResult:
    chunk = CodeChunk(
        repo_id=uuid4(),
        file_path="a.py",
        chunk_type=ChunkType.FUNCTION,
        name=content,
        content=content,
        start_line=1,
        end_line=1,
        language=Language.PYTHON,
    )
    return SearchResult(chunk=chunk, score=0.0, rank=1)


async def test_fast_model_from_settings_reaches_cohere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cohere_reranker.settings, "cohere_api_key", "test")
    monkeypatch.setattr(cohere_reranker.settings, "rerank_model", "rerank-v5.0-fast")
    calls: list[dict[str, Any]] = []

    async def rerank(**kw: Any) -> SimpleNamespace:
        calls.append(kw)
        return SimpleNamespace(results=[SimpleNamespace(index=1, relevance_score=0.9)])

    reranker = cohere_reranker.CohereReranker()
    reranker.client = SimpleNamespace(rerank=rerank)  # type: ignore[assignment]
    out = await reranker.rerank("q", [_result("a"), _result("b")], top_n=1)

    assert calls[0]["model"] == "rerank-v5.0-fast"
    assert calls[0]["documents"] == ["a", "b"]
    assert [(r.chunk.content, r.score, r.rank) for r in out] == [("b", 0.9, 1)]
