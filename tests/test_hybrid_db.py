"""DB-backed: the BM25 leg of hybrid search must keep the top 60 by ts_rank.

Skipped when Postgres is unreachable (CI provides a pgvector service).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import asyncpg
import pytest

from contextcraft.config import settings
from contextcraft.db import chunks_repo
from contextcraft.db.connection import close_pool, run_migrations
from contextcraft.models import ChunkType, CodeChunk, Language, Repository
from contextcraft.search import hybrid
from contextcraft.search.hybrid import _search_one_repo, hybrid_search


@pytest.fixture
async def repo(database: None) -> AsyncIterator[Repository]:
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

    sql = inspect.getsource(hybrid._search_one_repo)
    bm25 = sql[sql.index("bm25_results AS") : sql.index("rrf AS")]
    tail = bm25[bm25.index("WHERE") :]
    assert "ORDER BY rank" in tail and tail.index("ORDER BY rank") < tail.index("LIMIT 60")


async def test_source_chunk_outranks_an_equally_matching_test_chunk(repo: Repository) -> None:
    vec = [1.0] + [0.0] * 1535
    content = "def tokenizer_limit(): return tokenizer"
    source = _chunk(repo, 1, content).model_copy(update={"file_path": "src/m.py", "embedding": vec})
    test = _chunk(repo, 2, content).model_copy(
        update={"file_path": "tests/test_m.py", "embedding": vec}
    )
    await chunks_repo.insert_chunks([test, source])

    penalised = await hybrid_search(vec, "tokenizer", [repo.id], top_k=2)
    assert [r.chunk.file_path for r in penalised] == ["src/m.py", "tests/test_m.py"]
    assert 0.45 < penalised[1].score / penalised[0].score < 0.55  # default factor 0.5

    unpenalised = await hybrid_search(vec, "tokenizer", [repo.id], top_k=2, include_tests=True)
    assert unpenalised[1].score / unpenalised[0].score > 0.95


def _axis(i: int, scale: float = 1.0) -> list[float]:
    vec = [0.0] * 1536
    vec[i] = scale
    return vec


def _mix(near: float) -> list[float]:
    """A vector whose cosine similarity to ``_axis(0)`` grows with *near*."""
    vec = _axis(1)
    vec[0] = near
    return vec


async def _three_kinds(repo: Repository) -> None:
    def make(i: int, path: str, content: str, vec: list[float]) -> CodeChunk:
        return _chunk(repo, i, content).model_copy(update={"file_path": path, "embedding": vec})

    await chunks_repo.insert_chunks(
        [
            make(1, "vec.py", "nothing in common", _mix(9)),
            make(2, "text.py", "tokenizer tokenizer tokenizer", _axis(2)),
            make(3, "lib/both.py", "tokenizer plus words", _mix(1)),
        ]
    )


async def test_mode_drops_one_arm(repo: Repository) -> None:
    await _three_kinds(repo)

    vector = await hybrid_search(_axis(0), "tokenizer", [repo.id], mode="vector")
    assert [r.chunk.file_path for r in vector] == ["vec.py", "lib/both.py", "text.py"]
    assert [r.score for r in vector] == pytest.approx([1 / 61, 1 / 62, 1 / 63])

    fts = await hybrid_search(_axis(0), "tokenizer", [repo.id], mode="fts")
    assert [r.chunk.file_path for r in fts] == ["text.py", "lib/both.py"]

    default = await hybrid_search(_axis(0), "tokenizer", [repo.id])
    explicit = await hybrid_search(_axis(0), "tokenizer", [repo.id], mode="hybrid")
    assert len(default) == 3
    assert [(r.chunk.id, r.score) for r in default] == [(r.chunk.id, r.score) for r in explicit]


async def test_path_prefix_keeps_only_that_folder(repo: Repository) -> None:
    await _three_kinds(repo)
    found = await hybrid_search(_axis(0), "tokenizer", [repo.id], path_prefix="lib/")
    assert [r.chunk.file_path for r in found] == ["lib/both.py"]
    assert await hybrid_search(_axis(0), "tokenizer", [repo.id], path_prefix="l_b/") == []


class ExplainingPool:
    """Runs the product's own SQL and keeps its plan."""

    def __init__(self, conn: asyncpg.Connection) -> None:
        self.conn = conn
        self.plan = ""

    async def fetch(self, sql: str, *args: Any) -> list[asyncpg.Record]:
        self.plan = "\n".join(r[0] for r in await self.conn.fetch(f"EXPLAIN {sql}", *args))
        return await self.conn.fetch(sql, *args)


@pytest.mark.parametrize(
    "planner",
    [
        {},
        {"enable_sort": "off"},
        {"enable_seqscan": "off"},
        {"enable_sort": "off", "enable_seqscan": "off"},
    ],
    ids=lambda p: "+".join(p) or "default",
)
async def test_path_prefix_search_can_never_use_the_approximate_index(
    repo: Repository, monkeypatch: pytest.MonkeyPatch, planner: dict[str, str]
) -> None:
    """HNSW picks its candidates before the folder filter, so it could miss a whole folder."""
    outside = [
        _chunk(repo, i, f"x{i}").model_copy(update={"embedding": _mix(50 + i)}) for i in range(80)
    ]
    inside = [
        _chunk(repo, 100 + i, f"y{i}").model_copy(
            update={"file_path": f"lib/m{i}.py", "embedding": _mix(1)}
        )
        for i in range(3)
    ]
    await chunks_repo.insert_chunks([*outside, *inside])
    await chunks_repo.create_hnsw_index()
    allowed = {"enable_indexscan": "on"}  # conftest.py turns it off
    conn = await asyncpg.connect(settings.database_url, server_settings=allowed | planner)
    pool = ExplainingPool(conn)

    async def get_pool() -> ExplainingPool:
        return pool

    monkeypatch.setattr(hybrid, "get_pool", get_pool)
    try:
        for mode in ("vector", "hybrid"):
            found = await hybrid_search(_axis(0), "zzz", [repo.id], mode=mode, path_prefix="lib/")
            assert "idx_chunks_embedding" not in pool.plan
            assert {r.chunk.file_path for r in found} == {f"lib/m{i}.py" for i in range(3)}

            found = await hybrid_search(
                _axis(0), "zzz", [repo.id], top_k=60, mode=mode, path_prefix=""
            )
            assert "idx_chunks_embedding" not in pool.plan
            assert len(found) == 60

            if "enable_sort" in planner:  # the same settings do send the default search there
                await hybrid_search(_axis(0), "zzz", [repo.id], mode=mode)
                assert "idx_chunks_embedding" in pool.plan
    finally:
        await conn.close()
