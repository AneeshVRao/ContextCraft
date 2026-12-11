"""Per-repo embedding progress: the derived counts, the warning text, and zero vectors."""

from __future__ import annotations

import importlib.util
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest
from rich.console import Console

import contextcraft.cli.main as cli
from contextcraft.config import settings
from contextcraft.db import chunks_repo, connection
from contextcraft.embeddings.base import embedding_warnings, partial_embedding_warning
from contextcraft.models import Repository
from contextcraft.search.hybrid import _search_one_repo


def _repo(embedded: int | None, total: int, path: str = "/r") -> Repository:
    return Repository(name="fastapi", local_path=path, chunk_count=total, embedded_chunks=embedded)


def test_partial_flag() -> None:
    assert _repo(3000, 5581).is_partially_embedded
    assert not _repo(5581, 5581).is_partially_embedded
    assert not _repo(None, 5581).is_partially_embedded  # unknown is not partial


def test_partial_warning_text() -> None:
    w = partial_embedding_warning([_repo(3000, 5581), _repo(10, 10)])
    assert w is not None
    assert "fastapi: 3,000/5,581 chunks embedded" in w
    assert "contextcraft index /r --embed-limit" in w
    assert partial_embedding_warning([_repo(10, 10)]) is None


def test_partial_warning_quotes_paths_with_spaces() -> None:
    w = partial_embedding_warning([_repo(1, 2, "/a b")])
    assert w is not None
    assert 'contextcraft index "/a b" --embed-limit' in w


SRC = "def alpha():\n    return 1\n\n\ndef beta():\n    return 2\n\n\ndef gamma():\n    return 3\n"


class _Embedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 1535 for _ in texts]


@pytest.fixture
async def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Path]:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    (tmp_path / "m.py").write_text(SRC, encoding="utf-8", newline="\n")
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test")
    monkeypatch.setattr(cli, "_get_embedder", lambda: _Embedder())
    await cli._index_async(tmp_path, incremental=False, skip_embeddings=False, skip_git=True)
    try:
        yield tmp_path
    finally:
        found = await chunks_repo.get_repository_by_path(str(tmp_path))
        if found:
            await chunks_repo.delete_repository(found.id)
        await connection.close_pool()


async def _set(path: Path, name: str, sql_value: str) -> None:
    pool = await connection.get_pool()
    await pool.execute(
        f"UPDATE code_chunks c SET embedding = {sql_value} FROM repositories r"
        " WHERE r.id = c.repo_id AND r.local_path = $1 AND c.name = $2",
        str(path),
        name,
    )


async def test_list_repositories_counts_embedded_chunks(repo: Path) -> None:
    await _set(repo, "beta", "NULL")
    (found,) = [r for r in await chunks_repo.list_repositories() if r.local_path == str(repo)]
    assert (found.embedded_chunks, found.chunk_count) == (2, 3)
    assert found.is_partially_embedded


async def test_zero_vector_ranks_below_every_real_vector(repo: Path) -> None:
    """Empty chunks get an all-zero vector; pgvector's cosine distance to it is NaN, which
    Postgres sorts after every number, so such a chunk never outranks a real one."""
    await _set(repo, "alpha", "array_fill(0::real, ARRAY[1536])::vector")
    # beta points away from the query, gamma along it; alpha (zero) must still come last.
    await _set(repo, "beta", "('[-1' || repeat(',0', 1535) || ']')::vector")
    found = await chunks_repo.get_repository_by_path(str(repo))
    assert found is not None
    results = await _search_one_repo([1.0] + [0.0] * 1535, "zzzunmatched", found.id, top_k=3)
    assert [r.chunk.name for r in results] == ["gamma", "beta", "alpha"]


async def test_status_shows_embedding_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    async def noop() -> None:
        return None

    async def list_repositories() -> list[Repository]:
        return [_repo(3000, 5581), _repo(None, 0, "/empty")]

    out = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", out)
    monkeypatch.setattr(cli, "run_migrations", noop)
    monkeypatch.setattr(cli, "close_pool", noop)
    monkeypatch.setattr(cli.chunks_repo, "list_repositories", list_repositories)
    await cli._status_async()
    assert "3,000 / 5,581 (53%)" in out.export_text()


async def test_eval_refuses_a_partially_embedded_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_eval", Path(__file__).parents[1] / "eval" / "run_eval.py"
    )
    assert spec is not None and spec.loader is not None
    run_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_eval)

    async def noop() -> None:
        return None

    async def list_repositories() -> list[Repository]:
        return [_repo(3000, 5581)]

    def no_embedder() -> None:
        raise AssertionError("built an embedder")

    monkeypatch.setattr(run_eval, "run_migrations", noop)
    monkeypatch.setattr(run_eval, "close_pool", noop)
    monkeypatch.setattr(run_eval.chunks_repo, "list_repositories", list_repositories)
    monkeypatch.setattr(run_eval, "_get_embedder", no_embedder)
    with pytest.raises(SystemExit) as exc:
        await run_eval.run_evaluation()
    assert exc.value.code == 1


def test_stale_and_partial_repo_gets_one_consistent_command() -> None:
    both = _repo(3000, 5581)  # no fingerprint stored: stale too
    w = embedding_warnings([both, Repository(name="other", local_path="/o")])
    assert w is not None
    # Both halves give the resumable command; a plain full index would waste a day's quota.
    assert w.count("contextcraft index /r --embed-limit 950") == 2
    assert "contextcraft index /o." in w
    assert "contextcraft index /r;" not in w
    assert ". fastapi: 3,000/5,581" in w
