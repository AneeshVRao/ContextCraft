"""DB-backed: indexing (as POST /index runs it) must not close the shared pool."""

from __future__ import annotations

from pathlib import Path

import asyncpg
import pytest

from contextcraft.cli.main import _index_async
from contextcraft.config import settings
from contextcraft.db import chunks_repo, connection


async def test_index_leaves_shared_pool_open(tmp_path: Path) -> None:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")

    (tmp_path / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    pool = await connection.get_pool()
    try:
        await _index_async(tmp_path, incremental=False, skip_embeddings=True, skip_git=True)
        assert await connection.get_pool() is pool
        assert await pool.fetchval("SELECT 1") == 1
    finally:
        repo = await chunks_repo.get_repository_by_path(str(tmp_path))
        if repo:
            await chunks_repo.delete_repository(repo.id)
        await connection.close_pool()
