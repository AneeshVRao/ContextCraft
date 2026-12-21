"""DB-backed: `index --embed-limit` embeds a repo across several runs, one batch per commit."""

from __future__ import annotations

import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import asyncpg
import click
import pytest
import typer
from google.genai import errors
from rich.console import Console
from typer.testing import CliRunner

import contextcraft.cli.main as cli
from contextcraft.config import settings
from contextcraft.db import chunks_repo, connection
from contextcraft.embeddings.base import (
    EmbeddingQuotaExhaustedError,
    embedding_fingerprint,
    partial_embedding_warning,
)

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


# --- index --embed-limit ------------------------------------------------------------------


def vector(text: str) -> list[float]:
    """Deterministic fake vector, so a test can check each row got its own text's vector."""
    return [float(len(text) % 97 + 1)] * 1536


class _Embedder:
    """Records texts; raises *error* on call number *fail_on_call* (1-based)."""

    def __init__(self, fail_on_call: int | None = None, error: Exception | None = None) -> None:
        self.texts: list[str] = []
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.error = error or EmbeddingQuotaExhaustedError("daily quota exhausted")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise self.error
        self.texts.extend(texts)
        return [vector(t) for t in texts]


@pytest.fixture
async def big(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Path]:
    """25 distinct functions in 5 files, nothing indexed yet; batches of 5."""
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    for f in range(5):
        src = "\n\n".join(f"def f{f}_{i}():\n    return {'x' * (f * 5 + i)!r}\n" for i in range(5))
        (tmp_path / f"m{f}.py").write_text(src, encoding="utf-8", newline="\n")
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test")
    monkeypatch.setattr(settings, "embedding_batch_size", 5)
    try:
        yield tmp_path
    finally:
        found = await chunks_repo.get_repository_by_path(str(tmp_path))
        if found:
            await chunks_repo.delete_repository(found.id)
        await connection.close_pool()


async def _index(
    path: Path, monkeypatch: pytest.MonkeyPatch, emb: _Embedder | None = None, **kw: Any
) -> _Embedder:
    emb = emb or _Embedder()
    monkeypatch.setattr(cli, "_get_embedder", lambda: emb)
    await cli._index_async(
        path,
        incremental=kw.pop("incremental", False),
        skip_embeddings=False,
        skip_git=True,
        **kw,
    )
    return emb


async def _progress(path: Path) -> tuple[int, int]:
    (repo,) = [r for r in await chunks_repo.list_repositories() if r.local_path == str(path)]
    assert repo.embedded_chunks is not None
    return repo.embedded_chunks, repo.chunk_count


async def _rows(path: Path) -> list[tuple[str, float | None]]:
    pool = await connection.get_pool()
    rows = await pool.fetch(
        "SELECT c.content, (c.embedding::real[])[1] AS v FROM code_chunks c"
        " JOIN repositories r ON r.id = c.repo_id WHERE r.local_path = $1",
        str(path),
    )
    return [(r["content"], r["v"]) for r in rows]


async def test_embed_limit_quota_stop_on_day_2_of_3(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _index(big, monkeypatch, embed_limit=10)  # day 1
    assert await _progress(big) == (10, 25)
    with pytest.raises(EmbeddingQuotaExhaustedError):  # day 2: the second batch hits the quota
        await _index(big, monkeypatch, _Embedder(fail_on_call=2), embed_limit=10)
    assert await _progress(big) == (15, 25)  # batch 1 kept, batch 2 left nothing
    await _index(big, monkeypatch, embed_limit=100)  # day 3
    assert await _progress(big) == (25, 25)
    assert all(v == vector(content)[0] for content, v in await _rows(big))
    # Only this test's repo: the DB may hold other, partly embedded repos.
    mine = [r for r in await chunks_repo.list_repositories() if r.local_path == str(big)]
    assert len(mine) == 1
    assert partial_embedding_warning(mine) is None


async def test_embed_limit_other_error_mid_batch_keeps_earlier_batches(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _index(big, monkeypatch, embed_limit=10)
    with pytest.raises(RuntimeError, match="network"):
        await _index(
            big,
            monkeypatch,
            _Embedder(fail_on_call=2, error=RuntimeError("network")),
            embed_limit=10,
        )
    assert await _progress(big) == (15, 25)


async def test_embed_limit_is_exact_and_a_run_with_nothing_missing_makes_no_calls(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len((await _index(big, monkeypatch, embed_limit=7)).texts) == 7
    assert await _progress(big) == (7, 25)
    await _index(big, monkeypatch, embed_limit=100)
    assert (await _index(big, monkeypatch, embed_limit=100)).calls == 0


async def test_embed_limit_after_fingerprint_change_never_mixes_models(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "embedding_model", "model-a")
    await _index(big, monkeypatch)
    monkeypatch.setattr(settings, "embedding_model", "model-b")
    await _index(big, monkeypatch, embed_limit=3)
    assert await _progress(big) == (3, 25)
    found = await chunks_repo.get_repository_by_path(str(big))
    assert found is not None
    assert found.embedding_fingerprint == embedding_fingerprint()
    assert "model-b" in embedding_fingerprint()


async def test_embed_limit_counts_duplicate_content_once(
    small: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    emb = await _index(small, monkeypatch, embed_limit=10)
    assert len(emb.texts) == 4  # `same` appears twice but is embedded once
    assert await _progress(small) == (5, 5)


async def test_incremental_without_changes_still_embeds_missing(
    small: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = ["git", "-C", str(small), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    await cli._index_async(small, incremental=False, skip_embeddings=True, skip_git=True)
    await _index(small, monkeypatch, incremental=True, embed_limit=2)  # no file changed
    assert await _progress(small) == (2, 5)


async def test_without_embed_limit_a_quota_stop_writes_nothing(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(EmbeddingQuotaExhaustedError):
        await _index(big, monkeypatch, _Embedder(fail_on_call=2))
    assert await chunks_repo.get_repository_by_path(str(big)) is None


def test_embed_limit_rejects_bad_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_db() -> None:
        raise AssertionError("touched the database")

    monkeypatch.setattr(cli, "run_migrations", no_db)
    runner = CliRunner()
    for args in (
        ["--embed-limit", "0"],
        ["--embed-limit", "5", "--skip-embeddings"],
        ["--embed-limit", "5", "--re-embed"],  # would reset every vector each day
    ):
        result = runner.invoke(cli.app, ["index", str(tmp_path), *args])
        assert result.exit_code != 0, args
        # unstyle: on CI (GITHUB_ACTIONS) Typer forces color, and Rich puts ANSI codes
        # inside "--embed-limit"; compare the text a user reads.
        assert "embed-limit" in click.unstyle(result.output), args


async def test_embed_limit_without_a_key_stops_before_writing(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "")
    with pytest.raises(typer.Exit):
        await _index(big, monkeypatch, embed_limit=5)
    assert await chunks_repo.get_repository_by_path(str(big)) is None


def test_quota_stop_with_embed_limit_says_progress_is_saved(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    emb = _Embedder(
        fail_on_call=2,
        error=EmbeddingQuotaExhaustedError(
            "Gemini daily embedding quota exhausted, resets at midnight Pacific; old index kept"
        ),
    )
    monkeypatch.setattr(cli, "_get_embedder", lambda: emb)
    out = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", out)
    result = CliRunner().invoke(cli.app, ["index", str(big), "--skip-git", "--embed-limit", "10"])
    text = out.export_text()
    assert result.exit_code == 1
    assert "old index kept" not in text
    assert "Embedded 5/25 chunks; progress saved" in text
    assert "quota resets (midnight Pacific)" in text


async def test_other_error_with_embed_limit_does_not_blame_the_quota(
    big: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", out)
    emb = _Embedder(fail_on_call=1, error=RuntimeError("network"))
    with pytest.raises(RuntimeError):
        await _index(big, monkeypatch, emb, embed_limit=10)
    text = out.export_text()
    assert "Embedded 0/25 chunks; progress saved" in text
    assert "quota" not in text


def _token_429() -> errors.ClientError:
    """The 429 of 2026-12-21, whose text is a multi-line message plus the whole JSON body."""
    message = "You exceeded your current quota [see docs].\n* Quota exceeded for metric: x"
    return errors.ClientError(
        429,
        {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED", "details": []}},
    )


@pytest.mark.parametrize("limit", [["--embed-limit", "10"], []])
def test_an_escaping_error_is_one_line_without_a_traceback(
    big: Path, monkeypatch: pytest.MonkeyPatch, limit: list[str]
) -> None:
    out = Console(record=True, width=80)
    monkeypatch.setattr(cli, "console", out)
    emb = _Embedder(fail_on_call=1, error=_token_429())
    monkeypatch.setattr(cli, "_get_embedder", lambda: emb)
    result = CliRunner().invoke(cli.app, ["index", str(big), "--skip-git", *limit])
    text = out.export_text()
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # not the ClientError: no traceback
    lines = [line.strip() for line in text.splitlines()]
    assert "✗ 429 RESOURCE_EXHAUSTED: You exceeded your current quota [see docs]." in lines
    assert "Quota exceeded for metric" not in text and "Traceback" not in text
    assert ("Embedded 0/25 chunks; progress saved" in text) is bool(limit)


def test_an_error_before_embedding_is_one_line_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def down() -> None:
        raise OSError("Connect call failed")

    out = Console(record=True, width=80)
    monkeypatch.setattr(cli, "console", out)
    monkeypatch.setattr(cli, "run_migrations", down)
    result = CliRunner().invoke(cli.app, ["index", str(tmp_path)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "✗ OSError: Connect call failed" in out.export_text()
