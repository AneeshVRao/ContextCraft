"""Gemini embedder: per-request 429 retries that honour retryDelay; stop on daily quota."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from google.genai import errors

from contextcraft.embeddings import gemini
from contextcraft.embeddings.base import EmbeddingQuotaExhaustedError
from contextcraft.embeddings.gemini import GeminiEmbedder


def _429(quota_id: str, retry_delay: str) -> errors.ClientError:
    """A 429 shaped like the Gemini API's real RESOURCE_EXHAUSTED response."""
    return errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaMetric": "generativelanguage.googleapis.com/"
                                "embed_content_free_tier_requests",
                                "quotaId": quota_id,
                                "quotaValue": "1000",
                            }
                        ],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay,
                    },
                ],
            }
        },
    )


PER_MINUTE = "EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier"
PER_DAY = "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"


class _Result:
    def __init__(self) -> None:
        self.embeddings = [type("E", (), {"values": [0.5] * 1536})()]


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float, *args: Any) -> None:
        recorded.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(gemini.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(gemini.settings, "embedding_max_concurrent", 1)
    return recorded


def _embedder(failures: list[Exception]) -> tuple[GeminiEmbedder, list[int]]:
    emb = GeminiEmbedder(api_key="test")
    calls = [0]

    async def embed_content(**_: Any) -> _Result:
        calls[0] += 1
        if failures:
            raise failures.pop(0)
        return _Result()

    emb.client = type("C", (), {"aio": type("A", (), {"models": type("M", (), {})()})()})()
    emb.client.aio.models.embed_content = embed_content
    return emb, calls


async def test_per_minute_429_retries_that_request_after_retry_delay(sleeps: list[float]) -> None:
    emb, calls = _embedder([_429(PER_MINUTE, "7s"), _429(PER_MINUTE, "7.5s")])
    assert await emb.embed(["a"]) == [[0.5] * 1536]
    assert calls[0] == 3
    assert 7.0 in sleeps and 7.5 in sleeps


async def test_gives_up_after_three_tries(sleeps: list[float]) -> None:
    emb, calls = _embedder([_429(PER_MINUTE, "1s") for _ in range(5)])
    with pytest.raises(errors.ClientError):
        await emb.embed(["a"])
    assert calls[0] == 3


async def test_daily_quota_stops_at_once(sleeps: list[float]) -> None:
    emb, calls = _embedder([_429(PER_DAY, "75905s")])
    with pytest.raises(EmbeddingQuotaExhaustedError, match="daily embedding quota exhausted"):
        await emb.embed(["a", "b", "c"])
    assert calls[0] == 1
    assert 75905.0 not in sleeps


async def test_network_errors_retry_with_backoff(sleeps: list[float]) -> None:
    emb, calls = _embedder([httpx.ConnectError("reset"), httpx.ReadTimeout("slow")])
    assert await emb.embed(["a"]) == [[0.5] * 1536]
    assert calls[0] == 3
    assert 2.0 in sleeps and 4.0 in sleeps


async def test_network_errors_give_up_after_three_tries(sleeps: list[float]) -> None:
    emb, calls = _embedder([ConnectionResetError("reset") for _ in range(5)])
    with pytest.raises(ConnectionResetError):
        await emb.embed(["a"])
    assert calls[0] == 3


def _recording_embedder() -> tuple[GeminiEmbedder, list[str]]:
    emb, _ = _embedder([])
    sent: list[str] = []

    async def embed_content(**kw: Any) -> _Result:
        sent.append(kw["contents"])
        return _Result()

    emb.client.aio.models.embed_content = embed_content
    return emb, sent


async def test_documents_get_the_retrieval_document_form(sleeps: list[float]) -> None:
    emb, sent = _recording_embedder()
    await emb.embed(["def f(): pass"])
    assert sent == ["title: none | text: def f(): pass"]


async def test_queries_get_the_code_retrieval_task(sleeps: list[float]) -> None:
    emb, sent = _recording_embedder()
    assert await emb.embed_query("where is auth?") == [0.5] * 1536
    assert sent == ["task: code retrieval | query: where is auth?"]


async def test_blank_text_still_skips_the_api(sleeps: list[float]) -> None:
    emb, sent = _recording_embedder()
    assert await emb.embed(["  \n"]) == [[0.0] * 1536]
    assert sent == []


async def test_older_models_get_no_task_prefixes(sleeps: list[float]) -> None:
    """A .env still pinning text-embedding-004 keeps its unprefixed vector space."""
    emb, sent = _recording_embedder()
    emb.model = "text-embedding-004"
    await emb.embed(["def f(): pass"])
    await emb.embed_query("where is auth?")
    assert sent == ["def f(): pass", "where is auth?"]
