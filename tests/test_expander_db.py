"""DB-backed: dependency expansion ranks deps by similarity to the query.

Skipped when Postgres is unreachable (CI provides a pgvector service).
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from uuid import uuid4

import asyncpg
import pytest

from contextcraft.config import settings
from contextcraft.db import chunks_repo, graph_repo
from contextcraft.db.connection import close_pool, run_migrations
from contextcraft.graph.expander import expand_with_deps
from contextcraft.graph.models import ChunkEdge
from contextcraft.models import ChunkType, CodeChunk, Language, Repository

DIM = 1536


def _vec(angle: float) -> list[float]:
    """Unit vector at *angle* from the query axis (smaller angle = more similar)."""
    v = [0.0] * DIM
    v[0], v[1] = math.cos(angle), math.sin(angle)
    return v


QUERY = _vec(0.0)


@pytest.fixture
async def repo() -> AsyncIterator[Repository]:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    await run_migrations()
    await graph_repo.run_graph_migration()
    repo = await chunks_repo.upsert_repository(
        name=f"deps-test-{uuid4().hex[:8]}", local_path=f"/tmp/deps-test-{uuid4().hex}"
    )
    try:
        yield repo
    finally:
        await chunks_repo.delete_repository(repo.id)
        await close_pool()


def _chunk(repo: Repository, name: str, angle: float) -> CodeChunk:
    return CodeChunk(
        repo_id=repo.id,
        file_path=f"{name}.py",
        chunk_type=ChunkType.FUNCTION,
        name=name,
        content=f"def {name}(): ...",
        start_line=1,
        end_line=1,
        language=Language.PYTHON,
        embedding=_vec(angle),
    )


async def test_deps_ranked_by_query_similarity_and_capped_per_source(repo: Repository) -> None:
    big, small = _chunk(repo, "big", 0.5), _chunk(repo, "small", 0.5)
    # big uses 4 helpers of falling relevance; small uses one very relevant helper.
    big_deps = [_chunk(repo, f"b{i}", a) for i, a in enumerate((0.2, 0.4, 1.2, 1.4))]
    small_dep = _chunk(repo, "s0", 0.1)
    await chunks_repo.insert_chunks([big, small, *big_deps, small_dep])
    await graph_repo.insert_edges(
        [
            ChunkEdge(source_chunk_id=src.id, target_chunk_id=dst.id, edge_type="imports")
            for src, dsts in ((big, big_deps), (small, [small_dep]))
            for dst in dsts
        ]
    )

    deps = await expand_with_deps([big.id, small.id], query_embedding=QUERY, limit=10)
    assert [d.name for d in deps] == ["s0", "b0", "b1"]

    top2 = await expand_with_deps([big.id, small.id], query_embedding=QUERY, limit=2)
    assert [d.name for d in top2] == ["s0", "b0"]
