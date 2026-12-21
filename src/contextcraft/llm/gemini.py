"""Gemini LLM provider.

Uses the official google-genai library to call Google's Gemini models.
Supports streaming and non-streaming generation.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from google import genai
from google.genai import errors, types
from tenacity import retry, stop_after_attempt, wait_exponential

from contextcraft.config import settings
from contextcraft.llm.base import BaseLLM

logger = logging.getLogger(__name__)

STREAM_MAX_TRIES = 3  # tries for a 503 that arrives before any token


class GeminiLLM(BaseLLM):
    """Google Gemini LLM provider."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or settings.gemini_api_key
        if not self.api_key:
            raise ValueError(
                "CONTEXTCRAFT_GEMINI_API_KEY environment variable is missing. "
                "Get a free API key at https://aistudio.google.com/app/apikey"
            )
        self.client = genai.Client(api_key=self.api_key)
        self.model = model or settings.gemini_chat_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def generate(self, system_prompt: str, user_message: str) -> str:
        """Generate a complete response (non-streaming)."""
        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )
        return response.text or ""  # None when the reply was blocked

    async def stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
        """Yield response tokens as they arrive.

        A 503 (model overloaded) before the first token is retried, at most
        ``STREAM_MAX_TRIES`` tries in all, waiting 2 s then 4 s. Once tokens have
        been yielded the error propagates, so no text is ever sent twice.
        """
        for attempt in range(1, STREAM_MAX_TRIES + 1):
            started = False
            try:
                response = await self.client.aio.models.generate_content_stream(
                    model=self.model,
                    contents=user_message,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1,
                    ),
                )
                async for chunk in response:
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except errors.ServerError as exc:
                if started or exc.code != 503 or attempt == STREAM_MAX_TRIES:
                    raise
                wait = 2.0**attempt
                logger.warning("Gemini 503 before the first token, retry in %.0fs", wait)
                await asyncio.sleep(wait)
