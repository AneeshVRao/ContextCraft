"""DB-backed: the BM25 leg of hybrid search must keep the top 60 by ts_rank.

Skipped when Postgres is unreachable (CI provides a pgvector service).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import uuid4

import asyncpg
import pytest

from contextcraft.config import settings
from contextcraft.db import chunks_repo
from contextcraft.db.connection import close_pool, run_migrations
from contextcraft.models import ChunkType, CodeChunk, Language, Repository
from contextcraft.search.hybrid import _search_one_repo


@pytest.fixture
async def repo() -> AsyncIterator[Repository]:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    await run_migrations()
    repo = await chunks_repo.upsert_repository(
        name=f"bm25-test-{uuid4().hex[:8]}",
        local_path=f"/tmp/bm25-test-{uuid4().hex}",
        languages=[Language.PYTHON],
        last_commit_hash=None,
    )
    try:
        yield repo
    finally:
        await chunks_repo.delete_repository(repo.id)
        await close_pool()


def _chunk(repo: Repository, i: int, content: str) -> CodeChunk:
    return CodeChunk(
        repo_id=repo.id,
        file_path=f"m{i}.py",
        chunk_type=ChunkType.FUNCTION,
        name=f"f{i}",
        content=content,
        start_line=1,
        end_line=1,
        language=Language.PYTHON,
    )


async def test_bm25_keeps_best_match_beyond_60_rows(repo: Repository) -> None:
    weak = [
        _chunk(repo, i, f"def f{i}(): return tokenizer_{i} plus filler words") for i in range(70)
    ]
    strong = _chunk(repo, 999, "tokenizer tokenizer tokenizer tokenizer tokenizer")
    await chunks_repo.insert_chunks([*weak, strong])  # strong is last in heap order

    results = await _search_one_repo([0.0] * 1536, "tokenizer", repo.id, top_k=1)
    assert [r.chunk.name for r in results] == ["f999"]


def test_bm25_cte_orders_before_limit() -> None:
    """Window output order isn't guaranteed by SQL; the CTE must ORDER BY itself."""
    import inspect

    from contextcraft.search import hybrid

    sql = inspect.getsource(hybrid._search_one_repo)
    bm25 = sql[sql.index("bm25_results AS") : sql.index("rrf AS")]
    tail = bm25[bm25.index("WHERE") :]
    assert "ORDER BY rank" in tail and tail.index("ORDER BY rank") < tail.index("LIMIT 60")
