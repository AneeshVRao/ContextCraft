"""Gemini Embedder.

Uses the official google-genai library to generate embeddings.
Default model is `gemini-embedding-2` (1536 dimensions).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
from collections import deque
from typing import Any

import httpx
from google import genai
from google.genai import errors, types

from contextcraft.config import settings
from contextcraft.embeddings.base import BaseEmbedder, EmbeddingQuotaExhaustedError

logger = logging.getLogger(__name__)

MAX_TRIES = 3
MAX_TRIES_PER_MINUTE_QUOTA = 5  # a 429 that clears within a minute or so

# Transient network failures (timeouts, resets). google-genai's async client uses
# aiohttp when it is installed, httpx otherwise.
_NETWORK_ERRORS: tuple[type[BaseException], ...] = (
    httpx.TransportError,
    TimeoutError,
    ConnectionError,
)
try:
    import aiohttp

    _NETWORK_ERRORS += (aiohttp.ClientConnectionError,)
except ImportError:  # pragma: no cover - aiohttp is optional
    pass


# The API counts a minute by arrival, and requests take different times to arrive. With exactly
# 60 s, the end of one full window and the start of the next can land in the same minute.
WINDOW_SECONDS = 62


class _TokenWindow:
    """Keeps the tokens the API gets in any 60 s within ``embedding_tokens_per_minute``."""

    def __init__(self) -> None:
        self._sent: deque[tuple[float, int]] = deque()  # (time it leaves the window, tokens)
        self._paused_until = 0.0
        self._turn = asyncio.Lock()

    async def reserve(self, text: str) -> None:
        """Wait until *text* fits into the window (or has it alone), then count it."""
        budget = settings.embedding_tokens_per_minute
        # len/4 is an estimate. A text over the whole budget is valid (the API truncates
        # long input), so it counts as a full window instead of waiting forever.
        tokens = min(len(text) // 4 + 1, budget)
        async with self._turn:
            while (wait := self._ready_at(budget - tokens) - time.monotonic()) > 0:
                await asyncio.sleep(wait)
            self._sent.append((time.monotonic() + WINDOW_SECONDS, tokens))

    def _ready_at(self, room: int) -> float:
        """When at most *room* tokens are left in the window and no pause is on."""
        while self._sent and self._sent[0][0] <= time.monotonic():
            self._sent.popleft()
        ready, used = self._paused_until, sum(tokens for _, tokens in self._sent)
        for leaves_at, tokens in self._sent:
            if used <= room:
                break
            ready, used = max(ready, leaves_at), used - tokens
        return ready

    def back_off(self, at_least: float) -> float:
        """Stop all sending until the window is empty, and for *at_least* seconds."""
        now = time.monotonic()
        clear_in = self._sent[-1][0] - now if self._sent else 0.0
        wait = max(at_least, clear_in) + random.uniform(0, 3)
        self._paused_until = max(self._paused_until, now + wait)
        return wait


def _quota_details(err: errors.APIError) -> tuple[bool, bool, float]:
    """Return (daily quota, per-minute quota, retry delay in seconds) from a 429's details.

    The delay is 0 when the API sends none, and also when it sends "0s", which it does
    for the tokens-per-minute quota although retrying at once cannot work.
    """
    body: Any = err.details
    details = body.get("error", body).get("details", []) if isinstance(body, dict) else []
    daily, per_minute, delay = False, False, 0.0
    for d in details:
        if not isinstance(d, dict):
            continue
        for v in d.get("violations", []):
            daily = daily or "PerDay" in str(v.get("quotaId", ""))
            per_minute = per_minute or "PerMinute" in str(v.get("quotaId", ""))
        if "retryDelay" in d:
            with contextlib.suppress(ValueError):
                delay = float(str(d["retryDelay"]).rstrip("s"))
    return daily, per_minute, delay


# Asymmetric retrieval forms for gemini-embedding-2 (ai.google.dev embeddings docs,
# "Code retrieval" row). Our chunks have no title, which the docs spell "none".
# Older models (a .env pinning text-embedding-004) get no prefix, keeping their vectors valid.
# Changing either form or the gating: bump EMBEDDING_FORMAT_VERSION in embeddings/base.py.
DOCUMENT_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: code retrieval | query: "


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini embedding provider."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or settings.gemini_api_key
        if not self.api_key:
            raise ValueError(
                "CONTEXTCRAFT_GEMINI_API_KEY environment variable is missing. "
                "Get a free API key at https://aistudio.google.com/app/apikey"
            )
        self.client = genai.Client(api_key=self.api_key)
        self.model = model or settings.embedding_model
        self._window = _TokenWindow()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed code chunks (documents) for indexing."""
        return await self._embed(texts, self._prefix(DOCUMENT_PREFIX))

    async def embed_query(self, text: str) -> list[float]:
        """Embed a search question."""
        return (await self._embed([text], self._prefix(QUERY_PREFIX)))[0]

    def _prefix(self, prefix: str) -> str:
        return prefix if self.model.startswith("gemini-embedding-2") else ""

    async def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        """Embed ``prefix + text`` for each text using Gemini.

        Requests are spaced by a fixed pause (requests per minute) and by ``_TokenWindow``
        (tokens per minute). A per-minute 429 pauses all requests until the window is
        clear, at least 10 s, and gets ``MAX_TRIES_PER_MINUTE_QUOTA`` tries. Any other 429
        or a 5xx gets ``MAX_TRIES``, waiting the API's ``retryDelay`` or an exponential
        backoff, whichever is longer. An exhausted daily quota raises
        ``EmbeddingQuotaExhaustedError`` at once.
        """
        if not texts:
            return []

        sem = asyncio.Semaphore(settings.embedding_max_concurrent)
        quota_error: list[EmbeddingQuotaExhaustedError] = []

        async def embed_single_text(text: str) -> list[float]:
            if not text.strip():
                return [0.0] * 1536
            async with sem:
                # Sleep to respect 100 Requests Per Minute (RPM) free tier quota limit
                await asyncio.sleep(3.0)
                minute_429s = other_errors = 0  # counted apart: neither uses up the other's tries
                while True:
                    await self._window.reserve(prefix + text)
                    if quota_error:  # another request hit the daily quota: send nothing
                        raise quota_error[0]
                    try:
                        res = await self.client.aio.models.embed_content(
                            model=self.model,
                            contents=prefix + text,
                            config=types.EmbedContentConfig(output_dimensionality=1536),
                        )
                        break
                    except (errors.ClientError, errors.ServerError) as e:
                        if e.code != 429 and not isinstance(e, errors.ServerError):
                            raise
                        daily, per_minute, delay = (
                            _quota_details(e) if e.code == 429 else (False, False, 0.0)
                        )
                        if daily:
                            quota_error.append(
                                EmbeddingQuotaExhaustedError(
                                    "Gemini daily embedding quota exhausted, resets at "
                                    "midnight Pacific; old index kept"
                                )
                            )
                            raise quota_error[0] from e
                        if per_minute:
                            minute_429s += 1
                            attempt, tries = minute_429s, MAX_TRIES_PER_MINUTE_QUOTA
                        else:
                            other_errors += 1
                            attempt, tries = other_errors, MAX_TRIES
                        if attempt >= tries:
                            raise
                        if per_minute:  # reserve() does the waiting, for every request
                            wait = self._window.back_off(max(delay, 10.0))
                        else:
                            wait = max(delay, 2.0**attempt)
                        logger.warning(
                            "Gemini embed %s, retry %d/%d in %.1fs",
                            e.code,
                            attempt,
                            tries - 1,
                            wait,
                        )
                        if not per_minute:
                            await asyncio.sleep(wait)
                    except _NETWORK_ERRORS as e:
                        other_errors += 1
                        if other_errors >= MAX_TRIES:
                            raise
                        wait = 2.0**other_errors
                        logger.warning(
                            "Gemini embed network error (%s), retry %d/%d in %.1fs",
                            type(e).__name__,
                            other_errors,
                            MAX_TRIES - 1,
                            wait,
                        )
                        await asyncio.sleep(wait)
                assert res.embeddings is not None
                assert res.embeddings[0].values is not None
                return list(res.embeddings[0].values)

        tasks = [asyncio.ensure_future(embed_single_text(text)) for text in texts]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for t in tasks:  # stop queued requests, e.g. after a daily-quota error
                t.cancel()
            raise

    async def embed_single(self, text: str) -> list[float]:
        """Embed one text in the document form; use ``embed_query`` for questions."""
        vectors = await self.embed([text])
        return vectors[0]
