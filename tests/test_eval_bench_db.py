"""eval/bench.py against a real Postgres: the product's SQL, chunk lookup and expansion.

The embedder and reranker are fakes. Skipped when Postgres is unreachable.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import asyncpg
import bench
import pytest
from bench import Budget, retrieve
from questions import load_questions

from contextcraft.config import settings
from contextcraft.db import chunks_repo
from contextcraft.db.connection import close_pool, run_migrations
from contextcraft.models import ChunkType, CodeChunk, Language, Repository, SearchResult

QS = load_questions(Path(__file__).parent / "fixtures" / "eval_questions.json")


@pytest.fixture
async def repo(tmp_path: Path) -> AsyncIterator[Repository]:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    await run_migrations()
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
