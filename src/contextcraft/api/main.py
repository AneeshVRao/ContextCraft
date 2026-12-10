"""FastAPI application for ContextCraft.

Provides REST endpoints:
    GET  /health    — Health check
    GET  /repos     — List indexed repositories
    POST /index     — Trigger indexing of a repository
    POST /ask       — Ask a question (SSE streaming)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sse_starlette.sse import EventSourceResponse

from contextcraft.config import GeminiChatModel, settings
from contextcraft.db import chunks_repo
from contextcraft.db.connection import close_pool, run_migrations
from contextcraft.embeddings.base import BaseEmbedder, stale_embedding_warning
from contextcraft.embeddings.gemini import GeminiEmbedder
from contextcraft.embeddings.openai import OpenAIEmbedder
from contextcraft.llm.base import BaseLLM
from contextcraft.models import SearchResult
from contextcraft.reranker.cohere import CohereReranker, RerankerUnavailableError
from contextcraft.search.context_builder import build_context
from contextcraft.search.hybrid import down_weight_tests, hybrid_search
from contextcraft.security import sanitize_query, validate_repo_path
from contextcraft.startup import verify_startup

logger = logging.getLogger(__name__)

_background_tasks: set[asyncio.Task[Any]] = set()
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: connect to DB, verify deps, run migrations. Shutdown: close pool."""
    await verify_startup()
    await run_migrations()
    yield
    await close_pool()


app = FastAPI(
    title="ContextCraft API",
    description="Index codebases and ask questions with full context.",
    version=settings.app_version,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class IndexRequest(BaseModel):
    repo_path: str
    incremental: bool = False
    skip_embeddings: bool = False
    skip_git: bool = False


HYDROGEN_MODEL = "gemini-4-hydrogen"  # the costly opt-in model: needs the API token


class AskRequest(BaseModel):
    question: str = Field(..., max_length=500)
    repo_ids: list[str] | None = None
    all_repos: bool = False
    top_k: int = 10
    expand_deps: bool = False
    model: GeminiChatModel | None = None  # Gemini provider only
    include_tests: bool = False  # True: don't down-weight test-file chunks


class RepoResponse(BaseModel):
    id: str
    name: str
    local_path: str
    languages: list[str]
    chunk_count: int
    last_indexed_at: str | None


class HealthResponse(BaseModel):
    status: str
    version: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", version=settings.app_version)


@app.get("/repos", response_model=list[RepoResponse])
async def list_repos() -> list[RepoResponse]:
    """List all indexed repositories."""
    repos = await chunks_repo.list_repositories()
    return [
        RepoResponse(
            id=str(r.id),
            name=r.name,
            local_path=r.local_path,
            languages=[lang.value for lang in r.languages],
            chunk_count=r.chunk_count,
            last_indexed_at=(r.last_indexed_at.isoformat() if r.last_indexed_at else None),
        )
        for r in repos
    ]


def _log_index_failure(task: asyncio.Task[Any]) -> None:
    """Background indexing has no caller to raise to: log its failure."""
    if not task.cancelled() and (exc := task.exception()) is not None:
        logger.error("Background indexing failed", exc_info=exc)


@app.post("/index")
async def index_repo(
    request: IndexRequest, authorization: str | None = Header(default=None)
) -> dict[str, str]:
    """Trigger indexing of a repository (runs in background).

    Needs ``Authorization: Bearer <CONTEXTCRAFT_API_TOKEN>`` when the token is set;
    otherwise the path must be inside one of ``CONTEXTCRAFT_ALLOWED_INDEX_ROOTS``.
    """
    if settings.api_token and not secrets.compare_digest(
        authorization or "", f"Bearer {settings.api_token}"
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")
    # Check the roots before validating the path, so callers can't learn what exists outside
    # them. A path that can't even be resolved (e.g. a NUL byte) gets the same 403.
    try:
        requested: Path | None = Path(request.repo_path).expanduser().resolve()
    except (ValueError, OSError):
        requested = None
    if requested is None or (
        not settings.api_token
        and not any(
            requested.is_relative_to(Path(root).resolve()) for root in settings.allowed_index_roots
        )
    ):
        raise HTTPException(
            status_code=403,
            detail="Indexing is disabled: set CONTEXTCRAFT_API_TOKEN, or put the path "
            "inside CONTEXTCRAFT_ALLOWED_INDEX_ROOTS",
        )
    try:
        repo_path = validate_repo_path(requested)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    from contextcraft.cli.main import _index_async

    task = asyncio.create_task(
        _index_async(
            repo_path,
            incremental=request.incremental,
            skip_embeddings=request.skip_embeddings,
            skip_git=request.skip_git,
        )
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    task.add_done_callback(_log_index_failure)

    return {"status": "indexing_started", "repo_path": str(repo_path)}


def _sse(event_type: str, **payload: Any) -> dict[str, str]:
    """One SSE event whose data is the JSON the web UI parses (``AskResponseEvent``)."""
    return {"event": event_type, "data": json.dumps({"type": event_type, **payload}, default=str)}


@app.post("/ask")
@limiter.limit("10/minute")
async def ask_question(
    request: Request, body: AskRequest, authorization: str | None = Header(default=None)
) -> EventSourceResponse:
    """Ask a question about an indexed codebase (SSE streaming).

    ``gemini-4-hydrogen`` (requested, or the server default) costs more, so it needs
    ``Authorization: Bearer <CONTEXTCRAFT_API_TOKEN>`` and is refused when no token is set.
    """
    question = sanitize_query(body.question)
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty")
    if body.model and settings.llm_provider != "gemini":
        raise HTTPException(status_code=400, detail="model applies only to the Gemini LLM provider")
    # The server default counts too, in any spelling (models/…, …-preview): a hydrogen
    # default must not bypass the token.
    if settings.llm_provider == "gemini" and HYDROGEN_MODEL in (
        body.model or settings.gemini_chat_model
    ):
        if not settings.api_token:
            raise HTTPException(
                status_code=403,
                detail=f"{HYDROGEN_MODEL} is disabled: set CONTEXTCRAFT_API_TOKEN to allow it",
            )
        if not secrets.compare_digest(authorization or "", f"Bearer {settings.api_token}"):
            raise HTTPException(status_code=401, detail="Invalid or missing bearer token")

    if settings.embedding_provider == "openai" and not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")
    if settings.embedding_provider == "gemini" and not settings.gemini_api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured")

    repos = await chunks_repo.list_repositories()
    if not repos:
        raise HTTPException(status_code=404, detail="No repositories indexed")

    target_repos = []
    if body.all_repos:
        target_repos = repos
    elif body.repo_ids:
        for rid in body.repo_ids:
            found = next((r for r in repos if str(r.id) == rid or r.name == rid), None)
            if found:
                target_repos.append(found)
        if not target_repos:
            raise HTTPException(
                status_code=404, detail="None of the requested repositories were found"
            )
    else:
        target_repos = [repos[0]]

    target_repo_ids = [r.id for r in target_repos]
    primary_repo_path = target_repos[0].local_path

    embedder: BaseEmbedder = (
        GeminiEmbedder() if settings.embedding_provider == "gemini" else OpenAIEmbedder()
    )

    try:
        query_embedding = await embedder.embed_query(question)
    except Exception as exc:
        logger.error("Embedding service error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Embedding service unavailable. Check API keys and try again.",
        ) from exc

    use_reranker = settings.rerank_enabled and bool(settings.cohere_api_key)
    fetch_k = 20 if use_reranker else body.top_k

    results = await hybrid_search(
        query_embedding=query_embedding,
        query_text=question,
        repo_ids=target_repo_ids,
        top_k=fetch_k,
        include_tests=body.include_tests,
    )

    if not results:
        stale = stale_embedding_warning(target_repos)
        raise HTTPException(
            status_code=404,
            detail="No relevant code found" + (f". {stale}" if stale else ""),
        )

    rerank_warning: str | None = None
    if use_reranker:
        try:
            reranker = CohereReranker()
            results = await reranker.rerank(question, results, body.top_k)
            results = down_weight_tests(results, body.include_tests)
        except RerankerUnavailableError as exc:
            logger.warning("%s", exc)
            rerank_warning = str(exc)
            results = results[: body.top_k]

    dep_results: list[SearchResult] | None = None
    if body.expand_deps:
        try:
            from contextcraft.graph.expander import expand_with_deps

            chunk_ids = [sr.chunk.id for sr in results]
            dep_chunks = await expand_with_deps(chunk_ids, query_embedding=query_embedding)
            if dep_chunks:
                dep_results = [
                    SearchResult(chunk=dc, score=0.0, rank=len(results) + i)
                    for i, dc in enumerate(dep_chunks)
                ]
        except Exception:
            pass

    context = build_context(
        results,
        repo_path=primary_repo_path,
        repo_paths={r.id: r.local_path for r in target_repos},
        expand_deps=body.expand_deps,
        dep_chunks=dep_results,
    )
    sources = [
        {
            "id": str(sr.chunk.id),
            "file_path": sr.chunk.file_path,
            "start_line": sr.chunk.start_line,
            "end_line": sr.chunk.end_line,
            "content": sr.chunk.content,
            "chunk_type": sr.chunk.chunk_type.value,
            "name": sr.chunk.name,
            "git_blame": sr.chunk.git_blame,
            "similarity_score": sr.score,
        }
        for sr in results
    ]

    system_prompt = """You are ContextCraft, an expert code analysis assistant.
You answer questions about codebases using the provided code context.
Base your answers ONLY on the provided code context.
Reference specific file paths and line numbers when explaining code.
Be concise but thorough. Use markdown formatting."""

    user_message = f"## Code Context\n\n{context}\n\n## Question\n\n{question}"

    async def event_generator() -> AsyncIterator[dict[str, Any]]:
        llm: BaseLLM
        if settings.llm_provider == "anthropic":
            from contextcraft.llm.anthropic import AnthropicLLM

            llm = AnthropicLLM()
        elif settings.llm_provider == "ollama":
            from contextcraft.llm.ollama import OllamaLLM

            llm = OllamaLLM()
        elif settings.llm_provider == "gemini":
            from contextcraft.llm.gemini import GeminiLLM

            llm = GeminiLLM(model=body.model)
        else:
            from contextcraft.llm.openai import OpenAILLM

            llm = OpenAILLM()

        # One event: the web UI shows only the latest warning.
        warning = " ".join(w for w in (stale_embedding_warning(target_repos), rerank_warning) if w)
        if warning:
            yield _sse("warning", content=warning)

        try:
            async for token in llm.stream(system_prompt, user_message):
                yield _sse("token", content=token)
        except asyncio.CancelledError:
            logger.info("SSE client disconnected — stopping LLM stream")
            close = getattr(llm, "close", None)
            if close is not None:
                await close()
            raise
        except Exception:
            # The raw error can carry provider details (keys, quotas): log it, send a safe message.
            logger.exception("LLM stream failed")
            yield _sse(
                "error",
                content=f"The {settings.llm_provider} model failed while answering. "
                "Check the API logs and try again.",
            )
            yield _sse("done")
            return

        yield _sse("sources", sources=sources)
        yield _sse("done")

    return EventSourceResponse(event_generator())


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", settings.api_port))
    uvicorn.run(
        "contextcraft.api.main:app",
        host=settings.api_host,
        port=port,
        reload=True,
    )
