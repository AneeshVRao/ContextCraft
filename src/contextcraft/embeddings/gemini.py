"""Gemini Embedder.

Uses the official google-genai library to generate embeddings.
Default model is `gemini-embedding-2` (1536 dimensions).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

import httpx
from google import genai
from google.genai import errors, types

from contextcraft.config import settings
from contextcraft.embeddings.base import BaseEmbedder, EmbeddingQuotaExhaustedError

logger = logging.getLogger(__name__)

MAX_TRIES = 3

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


def _quota_details(err: errors.APIError) -> tuple[bool, float | None]:
    """Return (is_daily_quota, retry_delay_seconds) from a 429's error details."""
    body: Any = err.details
    details = body.get("error", body).get("details", []) if isinstance(body, dict) else []
    daily, delay = False, None
    for d in details:
        if not isinstance(d, dict):
            continue
        for v in d.get("violations", []):
            daily = daily or "PerDay" in str(v.get("quotaId", ""))
        if "retryDelay" in d:
            with contextlib.suppress(ValueError):
                delay = float(str(d["retryDelay"]).rstrip("s"))
    return daily, delay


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

        Each request is retried up to ``MAX_TRIES`` times on 429 / 5xx, waiting the
        ``retryDelay`` the API sends (exponential backoff otherwise). An exhausted
        daily quota raises ``EmbeddingQuotaExhaustedError`` at once.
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
                for attempt in range(1, MAX_TRIES + 1):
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
                        daily, delay = _quota_details(e) if e.code == 429 else (False, None)
                        if daily:
                            quota_error.append(
                                EmbeddingQuotaExhaustedError(
                                    "Gemini daily embedding quota exhausted, resets at "
                                    "midnight Pacific; old index kept"
                                )
                            )
                            raise quota_error[0] from e
                        if attempt == MAX_TRIES:
                            raise
                        wait = delay if delay is not None else 2.0**attempt
                        logger.warning(
                            "Gemini embed %s, retry %d/%d in %.1fs",
                            e.code,
                            attempt,
                            MAX_TRIES - 1,
                            wait,
                        )
                        await asyncio.sleep(wait)
                    except _NETWORK_ERRORS as e:
                        if attempt == MAX_TRIES:
                            raise
                        wait = 2.0**attempt
                        logger.warning(
                            "Gemini embed network error (%s), retry %d/%d in %.1fs",
                            type(e).__name__,
                            attempt,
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
