"""DB-backed: --incremental drops deleted/renamed files and rebuilds edges over the whole repo."""

from __future__ import annotations

import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest

import contextcraft.cli.main as cli
from contextcraft.config import settings
from contextcraft.db import chunks_repo, connection

FILES = {
    "util.py": "def helper():\n    return 1\n",
    "app.py": "from util import helper\n\n\ndef run():\n    return helper()\n",
    "main.py": "from app import run\n\n\ndef main():\n    return run()\n",
    "gone.py": "def gone():\n    return 0\n",
}


class _Embedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 1536 for _ in texts]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _write(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
async def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Path]:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    for name, text in FILES.items():
        _write(tmp_path, name, text)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test")
    monkeypatch.setattr(cli, "_get_embedder", lambda: _Embedder())
    try:
        await cli._index_async(tmp_path, incremental=False, skip_embeddings=False, skip_git=True)
        yield tmp_path
    finally:
        found = await chunks_repo.get_repository_by_path(str(tmp_path))
        if found:
            await chunks_repo.delete_repository(found.id)
        await connection.close_pool()


async def _incremental(repo: Path) -> None:
    await cli._index_async(repo, incremental=True, skip_embeddings=False, skip_git=True)


async def _files(repo: Path) -> set[str]:
    pool = await connection.get_pool()
    rows = await pool.fetch(
        "SELECT DISTINCT c.file_path FROM code_chunks c JOIN repositories r ON r.id = c.repo_id"
        " WHERE r.local_path = $1",
        str(repo),
    )
    return {r["file_path"] for r in rows}


async def _edges(repo: Path) -> set[tuple[str, str]]:
    """``{(source name, target file:name)}`` for the repo's import edges."""
    pool = await connection.get_pool()
    rows = await pool.fetch(
        "SELECT s.name AS src, t.file_path || ':' || t.name AS dst FROM chunk_edges e"
        " JOIN code_chunks s ON s.id = e.source_chunk_id"
        " JOIN code_chunks t ON t.id = e.target_chunk_id"
        " JOIN repositories r ON r.id = s.repo_id WHERE r.local_path = $1",
        str(repo),
    )
    return {(r["src"], r["dst"]) for r in rows}


async def test_incremental_removes_deleted_and_renamed_and_rebuilds_edges(repo: Path) -> None:
    assert await _edges(repo) == {("run", "util.py:helper"), ("main", "app.py:run")}
    _git(repo, "rm", "-q", "gone.py")
    _git(repo, "mv", "util.py", "lib.py")
    _write(repo, "app.py", FILES["app.py"].replace("from util", "from lib"))
    _git(repo, "commit", "-q", "-am", "rename and delete")

    await _incremental(repo)

    assert await _files(repo) == {"lib.py", "app.py", "main.py"}
    # main.py is unchanged, but its edge into the re-indexed app.py must come back.
    assert await _edges(repo) == {("run", "lib.py:helper"), ("main", "app.py:run")}


async def test_incremental_with_only_deletions(repo: Path) -> None:
    _git(repo, "rm", "-q", "gone.py")
    _git(repo, "commit", "-q", "-m", "delete")

    await _incremental(repo)

    assert await _files(repo) == {"util.py", "app.py", "main.py"}


async def test_incremental_removes_non_ascii_path(repo: Path) -> None:
    _write(repo, "café.py", "def cafe():\n    return 2\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add cafe")
    await _incremental(repo)
    assert "café.py" in await _files(repo)

    _git(repo, "rm", "-q", "café.py")
    _git(repo, "commit", "-q", "-m", "drop cafe")
    await _incremental(repo)
    assert "café.py" not in await _files(repo)


async def test_incremental_after_model_change_re_embeds_unchanged_files_too(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changed files alone would leave the rest of the repo in the old vector space."""
    _write(repo, "app.py", FILES["app.py"].replace("helper()", "helper() + 1"))
    _git(repo, "commit", "-qam", "change app")
    texts: list[str] = []

    class _Recording:
        async def embed(self, batch: list[str]) -> list[list[float]]:
            texts.extend(batch)
            return [[0.2] * 1536 for _ in batch]

    monkeypatch.setattr(cli, "_get_embedder", lambda: _Recording())
    monkeypatch.setattr(settings, "embedding_model", "gemini-embedding-3")
    await _incremental(repo)
    assert len(texts) == 4  # helper, run, main, gone: every chunk, not just app.py's
    assert await _files(repo) == set(FILES)


async def test_incremental_with_no_new_commits_after_model_change_re_embeds_all(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No changed files must not mean "up to date" when the vectors are stale."""
    texts: list[str] = []

    class _Recording:
        async def embed(self, batch: list[str]) -> list[list[float]]:
            texts.extend(batch)
            return [[0.2] * 1536 for _ in batch]

    monkeypatch.setattr(cli, "_get_embedder", lambda: _Recording())
    monkeypatch.setattr(settings, "embedding_model", "gemini-embedding-3")
    await _incremental(repo)
    assert len(texts) == 4
