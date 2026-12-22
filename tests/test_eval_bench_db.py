"""eval/bench.py against a real Postgres: the product's SQL, chunk lookup and expansion.

The embedder and reranker are fakes. Skipped when Postgres is unreachable.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import bench
import pytest
from bench import Budget, retrieve
from questions import load_questions

from contextcraft.config import settings
from contextcraft.db import chunks_repo
from contextcraft.db.connection import close_pool, get_pool, run_migrations
from contextcraft.db.graph_repo import run_graph_migration
from contextcraft.models import ChunkType, CodeChunk, Language, Repository, SearchResult

QS = load_questions(Path(__file__).parent / "fixtures" / "eval_questions.json")


@pytest.fixture
async def repo(database: None, tmp_path: Path) -> AsyncIterator[Repository]:
    await run_migrations()
    await run_graph_migration()
    repo = await chunks_repo.upsert_repository(
        name=f"bench-test-{uuid4().hex[:8]}",
        local_path=str(tmp_path / uuid4().hex),
        languages=[Language.PYTHON],
        last_commit_hash=None,
    )
    try:
        yield repo
    finally:
        await chunks_repo.delete_repository(repo.id)
        await close_pool()


class FakeEmbedder:
    async def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 1535


class FakeReranker:
    async def rerank(
        self, query: str, results: list[SearchResult], top_n: int
    ) -> list[SearchResult]:
        return results[:top_n]


async def test_retrieve_on_a_real_index(
    repo: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench, "code_version", lambda: "tree-1")
    monkeypatch.setattr(bench, "CACHE", tmp_path / "cache.json")
    await chunks_repo.insert_chunks(
        [
            CodeChunk(
                repo_id=repo.id,
                file_path=path,
                chunk_type=ChunkType.FUNCTION,
                name=name,
                content=f"def {name}(): return 'banana'",
                start_line=10,
                end_line=14,
                language=Language.PYTHON,
                embedding=[1.0] + [0.0] * 1535,
            )
            for path, name in (("toylib/io.py", "load"), ("docs/example.py", "main"))
        ]
    )
    budget = Budget("any", 100)
    await retrieve(QS, repo, tmp_path, FakeEmbedder(), FakeReranker(), budget, budget)  # type: ignore[arg-type]

    lines = (tmp_path / "retrieval.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == 55
    for row in rows:
        if row["config"] != "fts":  # not every question shares a word with the code
            expected = {"toylib/io.py"} | (
                set() if row["slice"] == "library" else {"docs/example.py"}
            )
            assert {c["file"] for c in row["retrieved"]} == expected
            assert row["in_context"] == len(expected)
        assert row["latency_s"] > 0


def _embedded(repo: Repository, i: int, path: str, embedded: bool = True) -> CodeChunk:
    return CodeChunk(
        repo_id=repo.id,
        file_path=path,
        chunk_type=ChunkType.FUNCTION,
        name=f"f{i}",
        content=f"x{i}",
        start_line=1,
        end_line=1,
        language=Language.PYTHON,
        embedding=[1.0, float(i)] + [0.0] * 1534 if embedded else None,
    )


async def test_embedded_chunks_counts_what_an_exact_search_can_return(repo: Repository) -> None:
    paths = [("lib/a.py", True), ("lib/b.py", False), ("docs/c.py", True), ("l_b/d.py", True)]
    await chunks_repo.insert_chunks([_embedded(repo, i, *p) for i, p in enumerate(paths)])
    assert await bench.embedded_chunks(repo.id, "") == 3
    assert await bench.embedded_chunks(repo.id, "lib/") == 1


@pytest.fixture
async def small_neighbours(repo: Repository) -> AsyncIterator[None]:
    """One big repo among small ones: a plan shared by all repos then looks cheaper to Postgres
    than one made for the big repo, which is what happened on the real index."""
    small = [
        await chunks_repo.upsert_repository(name=f"small-{i}", local_path=f"/tmp/{uuid4().hex}")
        for i in range(12)
    ]
    chunks = [_embedded(r, 0, "a.py") for r in small]
    await chunks_repo.insert_chunks(chunks + [_embedded(repo, i, f"m{i}.py") for i in range(300)])
    await (await get_pool()).execute("ANALYZE code_chunks")
    try:
        yield
    finally:
        for r in small:
            await chunks_repo.delete_repository(r.id)


async def test_every_search_of_a_run_gets_its_own_plan(
    repo: Repository, small_neighbours: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`contextcraft ask` is a new process each time, so its search is always planned for the
    question. On a long-lived connection Postgres may switch to a shared plan after 5 searches."""
    await close_pool()
    for name, value in (
        ("database_url", settings.database_url),  # run() changes it; this restores it
        ("db_min_connections", 1),
        ("db_max_connections", 1),
    ):
        monkeypatch.setattr(settings, name, value)
    plans: dict[str, int] = {}

    async def eight_searches(*args: Any) -> Repository:
        for i in range(8):
            await bench.hybrid_search([1.0, float(i)] + [0.0] * 1534, "banana", [repo.id])
        row = await (await get_pool()).fetchrow(
            "SELECT custom_plans, generic_plans FROM pg_prepared_statements "
            "WHERE statement LIKE '%vector_results%' AND statement NOT LIKE '%pg_prepared%'"
        )
        plans.update(row)
        raise bench.BudgetReachedError("enough")

    monkeypatch.setattr(bench, "open_repo", eight_searches)
    args = argparse.Namespace(command="retrieve", questions=None, repo="x", out=tmp_path)
    with pytest.raises(SystemExit, match="enough"):
        await bench.run(args, QS)
    assert plans == {"custom_plans": 8, "generic_plans": 0}
