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
TOKENS_PER_MINUTE = "EmbedContentTokensPerMinutePerProjectPerModel-FreeTier"
PER_DAY = "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"


class _Result:
    def __init__(self) -> None:
        self.embeddings = [type("E", (), {"values": [0.5] * 1536})()]


class _Clock:
    """Virtual time: ``sleep`` returns at once and moves the clock to the earliest waker."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []
        self._wakes: list[float] = []
        self._real_sleep = asyncio.sleep

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float, *args: Any) -> None:
        self.sleeps.append(delay)
        wake = self.now + delay
        self._wakes.append(wake)
        while self.now < wake:
            for _ in range(20):  # let every task that can run do so before time moves
                await self._real_sleep(0)
            self.now = max(self.now, min(self._wakes))
        self._wakes.remove(wake)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(gemini.asyncio, "sleep", clock.sleep)
    monkeypatch.setattr(gemini.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(gemini.settings, "embedding_max_concurrent", 1)
    return clock


@pytest.fixture
def sleeps(clock: _Clock) -> list[float]:
    return clock.sleeps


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


async def test_other_429_retries_that_request_after_retry_delay(sleeps: list[float]) -> None:
    emb, calls = _embedder([_429("SomeOtherQuota", "7s"), _429("SomeOtherQuota", "7.5s")])
    assert await emb.embed(["a"]) == [[0.5] * 1536]
    assert calls[0] == 3
    assert 7.0 in sleeps and 7.5 in sleeps


async def test_other_429_gives_up_after_three_tries(sleeps: list[float]) -> None:
    emb, calls = _embedder([_429("SomeOtherQuota", "1s") for _ in range(5)])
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


# --- tokens per minute ----------------------------------------------------------------------


def _timed_embedder(clock: _Clock, fail: dict[int, Exception]) -> tuple[Any, list[Any]]:
    """An embedder whose client records ``(time, tokens)`` and fails on the given calls."""
    emb, _ = _embedder([])
    emb.model = "no-prefix"
    sent: list[tuple[float, int]] = []

    async def embed_content(**kw: Any) -> _Result:
        sent.append((clock.now, len(kw["contents"]) // 4))
        if error := fail.get(len(sent)):
            raise error
        return _Result()

    emb.client.aio.models.embed_content = embed_content
    return emb, sent


def _busiest_minute(sent: list[tuple[float, int]]) -> int:
    return max(sum(n for t, n in sent if start <= t < start + 60) for start, _ in sent)


@pytest.mark.parametrize("concurrent", [1, 5])
async def test_a_burst_over_the_token_budget_waits_instead_of_sending(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, concurrent: int
) -> None:
    monkeypatch.setattr(gemini.settings, "embedding_max_concurrent", concurrent)
    monkeypatch.setattr(gemini.settings, "embedding_tokens_per_minute", 1000)
    emb, sent = _timed_embedder(clock, {})
    assert len(await emb.embed(["x" * 1600] * 10)) == 10  # 400 tokens each: two fit
    assert len(sent) == 10
    assert _busiest_minute(sent) == 800
    await emb.embed(["y" * 1600])  # the window is kept between batches
    assert _busiest_minute(sent) == 800


async def test_full_windows_do_not_overlap_when_requests_arrive_late(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API counts when a request arrives, up to 2 s after it was sent."""
    monkeypatch.setattr(gemini.settings, "embedding_tokens_per_minute", 1000)
    emb, sent = _timed_embedder(clock, {})
    await emb.embed(["x" * 1600] * 6)
    arrived = [(t + 1.9 * (i % 4 < 2), n) for i, (t, n) in enumerate(sent)]
    assert _busiest_minute(sorted(arrived)) == 800


async def test_texts_within_the_budget_are_not_slowed_down(clock: _Clock) -> None:
    emb, _ = _timed_embedder(clock, {})
    await emb.embed(["x" * 400] * 10)
    assert clock.sleeps == [3.0] * 10  # only the requests-per-minute pacing


async def test_a_text_larger_than_the_whole_budget_is_sent_alone(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API truncates long input, so such a chunk is valid and must not wait forever."""
    monkeypatch.setattr(gemini.settings, "embedding_tokens_per_minute", 1000)
    emb, sent = _timed_embedder(clock, {})
    await emb.embed(["x" * 400, "x" * 40_000, "x" * 400])
    times = [t for t, _ in sent]
    assert times[1] - times[0] >= 62
    assert times[2] - times[1] >= 62


@pytest.mark.parametrize("quota", [PER_MINUTE, TOKENS_PER_MINUTE])
async def test_per_minute_429_with_no_retry_delay_waits_and_succeeds(
    clock: _Clock, quota: str
) -> None:
    emb, sent = _timed_embedder(clock, {1: _429(quota, "0s")})
    assert await emb.embed(["a"]) == [[0.5] * 1536]
    first, second = (t for t, _ in sent)
    assert second - first >= 60  # the failed request itself has left the window


async def test_per_minute_429_waits_at_least_ten_seconds(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even when our own window is already clear (another process used the quota)."""
    emb, sent = _timed_embedder(clock, {})
    failed_at: list[float] = []

    async def slow_429(**kw: Any) -> _Result:
        if not failed_at:
            clock.now += 300  # the reply took so long that the window has emptied
            failed_at.append(clock.now)
            raise _429(TOKENS_PER_MINUTE, "0s")
        sent.append((clock.now, 0))
        return _Result()

    emb.client.aio.models.embed_content = slow_429
    await emb.embed(["a"])
    assert 10 <= sent[0][0] - failed_at[0] < 20


async def test_per_minute_429_honours_a_longer_retry_delay(clock: _Clock) -> None:
    emb, sent = _timed_embedder(clock, {1: _429(TOKENS_PER_MINUTE, "90s")})
    await emb.embed(["a"])
    assert sent[1][0] - sent[0][0] >= 90


async def test_per_minute_429_gives_up_after_five_tries(clock: _Clock) -> None:
    emb, sent = _timed_embedder(clock, {n: _429(TOKENS_PER_MINUTE, "0s") for n in range(1, 9)})
    with pytest.raises(errors.ClientError):
        await emb.embed(["a"])
    assert len(sent) == 5


async def test_a_per_minute_429_pauses_the_other_requests_too(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gemini.settings, "embedding_max_concurrent", 5)
    emb, sent = _timed_embedder(clock, {1: _429(TOKENS_PER_MINUTE, "0s")})
    await emb.embed(["a"] * 20)
    first = sent[0][0]
    # Only requests already on their way when the 429 arrived may share its minute.
    assert sum(t < first + 60 for t, _ in sent) <= 5
    assert len(sent) == 21


async def test_daily_quota_wins_over_a_per_minute_violation(clock: _Clock) -> None:
    both = _429(TOKENS_PER_MINUTE, "0s")
    both.details["error"]["details"][0]["violations"].append({"quotaId": PER_DAY})
    emb, sent = _timed_embedder(clock, {1: both})
    with pytest.raises(EmbeddingQuotaExhaustedError):
        await emb.embed(["a", "b"])
    assert len(sent) == 1


@pytest.mark.parametrize(
    "other", [errors.ServerError(503, {"error": {"message": "overloaded"}}), ConnectionError("x")]
)
async def test_per_minute_429s_do_not_use_up_the_tries_for_other_errors(
    clock: _Clock, other: Exception
) -> None:
    minute = _429(TOKENS_PER_MINUTE, "0s")
    emb, sent = _timed_embedder(clock, {1: minute, 2: minute, 3: minute, 4: other, 5: other})
    assert await emb.embed(["a"]) == [[0.5] * 1536]
    assert len(sent) == 6


async def test_a_request_already_waiting_for_the_window_honours_a_later_pause(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gemini.settings, "embedding_tokens_per_minute", 1000)
    window = gemini._TokenWindow()
    await window.reserve("x" * 3600)
    start = clock.now
    waiting = asyncio.create_task(window.reserve("x" * 3600))  # would go at start + 62
    await asyncio.sleep(30)
    window.back_off(200)
    await waiting
    assert clock.now - start >= 230
