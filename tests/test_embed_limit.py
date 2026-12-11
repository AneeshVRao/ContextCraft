"""DB-backed: `index --embed-limit` embeds a repo across several runs, one batch per commit."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest

import contextcraft.cli.main as cli
from contextcraft.config import settings
from contextcraft.db import chunks_repo, connection

# Five functions in three files; `same` in b.py and c.py has identical content.
FILES = {
    "a.py": "def one():\n    return 1\n\n\ndef two():\n    return 2\n",
    "b.py": "def three():\n    return 3\n\n\ndef same():\n    return 0\n",
    "c.py": "def same():\n    return 0\n",
}


@pytest.fixture
async def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Path]:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    for name, src in FILES.items():
        (tmp_path / name).write_text(src, encoding="utf-8", newline="\n")
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test")
    await cli._index_async(tmp_path, incremental=False, skip_embeddings=True, skip_git=True)
    try:
        yield tmp_path
    finally:
        found = await chunks_repo.get_repository_by_path(str(tmp_path))
        if found:
            await chunks_repo.delete_repository(found.id)
        await connection.close_pool()


async def _repo_id(path: Path):  # type: ignore[no-untyped-def]
    found = await chunks_repo.get_repository_by_path(str(path))
    assert found is not None
    return found.id


async def _vectors_by_name(path: Path) -> dict[tuple[str, str], float | None]:
    pool = await connection.get_pool()
    rows = await pool.fetch(
        "SELECT c.file_path, c.name, (c.embedding::real[])[1] AS v FROM code_chunks c"
        " JOIN repositories r ON r.id = c.repo_id WHERE r.local_path = $1",
        str(path),
    )
    return {(r["file_path"], r["name"]): r["v"] for r in rows}


async def test_get_unembedded_orders_by_first_location_and_dedupes(small: Path) -> None:
    rid = await _repo_id(small)
    got = await chunks_repo.get_unembedded(rid, 10)
    assert [content.split("\n")[0] for _, content in got] == [
        "def one():",
        "def two():",
        "def three():",
        "def same():",
    ]
    assert len({h for h, _ in got}) == 4
    assert await chunks_repo.get_unembedded(rid, 2) == got[:2]


async def test_set_embeddings_by_hash_updates_every_row_with_that_hash(small: Path) -> None:
    rid = await _repo_id(small)
    (same_hash, _) = (await chunks_repo.get_unembedded(rid, 10))[3]
    assert await chunks_repo.set_embeddings_by_hash(rid, {same_hash: [0.5] * 1536}) == 2
    vectors = await _vectors_by_name(small)
    assert vectors[("b.py", "same")] == vectors[("c.py", "same")] == 0.5
    assert vectors[("a.py", "one")] is None
    assert len(await chunks_repo.get_unembedded(rid, 10)) == 3
