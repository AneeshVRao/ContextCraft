"""DB-backed: a re-index that fails while embedding must leave the DB exactly as it was."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import asyncpg
import pytest

import contextcraft.cli.main as cli
from contextcraft.config import settings
from contextcraft.db import chunks_repo, connection


class _Embedder:
    """Fake embedder; raises a 429-style error on call number *fail_on* (1-based)."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.calls = 0
        self.fail_on = fail_on

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
        return [[0.1] * 1536 for _ in texts]


async def _snapshot(local_path: str) -> dict[str, Any]:
    pool = await connection.get_pool()
    repo = await pool.fetchrow(
        "SELECT id, language, last_commit_hash, chunk_count, last_indexed_at"
        " FROM repositories WHERE local_path = $1",
        local_path,
    )
    chunks = await pool.fetch(
        "SELECT id, file_path, name, content, embedding IS NOT NULL AS has_emb"
        " FROM code_chunks WHERE repo_id = $1 ORDER BY id",
        repo["id"],
    )
    edges = await pool.fetch(
        "SELECT e.source_chunk_id, e.target_chunk_id, e.edge_type FROM chunk_edges e"
        " JOIN code_chunks c ON c.id = e.source_chunk_id WHERE c.repo_id = $1 ORDER BY 1, 2",
        repo["id"],
    )
    return {
        "repo": dict(repo),
        "chunks": [dict(r) for r in chunks],
        "edges": [dict(r) for r in edges],
    }


async def test_failed_embedding_leaves_db_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")

    (tmp_path / "util.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "from util import helper\n\n\ndef run():\n    return helper()\n", encoding="utf-8"
    )
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test")
    monkeypatch.setattr(settings, "embedding_batch_size", 1)

    try:
        monkeypatch.setattr(cli, "_get_embedder", lambda: _Embedder())
        await cli._index_async(tmp_path, incremental=False, skip_embeddings=False, skip_git=True)
        before = await _snapshot(str(tmp_path))
        assert before["chunks"] and before["edges"]

        (tmp_path / "app.py").write_text(
            "from util import helper\n\n\ndef run():\n    return helper() + 1\n\n\n"
            "def extra():\n    return 2\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(cli, "_get_embedder", lambda: _Embedder(fail_on=2))
        with pytest.raises(RuntimeError, match="429"):
            await cli._index_async(
                tmp_path, incremental=False, skip_embeddings=False, skip_git=True
            )

        assert await _snapshot(str(tmp_path)) == before
    finally:
        repo = await chunks_repo.get_repository_by_path(str(tmp_path))
        if repo:
            await chunks_repo.delete_repository(repo.id)
        await connection.close_pool()
