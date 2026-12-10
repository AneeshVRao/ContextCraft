"""DB-backed: re-indexing keeps and reuses stored embeddings instead of wiping or re-buying them."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest

import contextcraft.cli.main as cli
from contextcraft.config import settings
from contextcraft.db import chunks_repo, connection

UTIL = "def helper():\n    return 1\n"
APP = "from util import helper\n\n\ndef run():\n    return helper()\n"
APP_CHANGED = "from util import helper\n\n\ndef run():\n    return helper() + 1\n"


class _Embedder:
    """Fake embedder that records every text it is asked to embed."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [[0.1] * 1536 for _ in texts]


@pytest.fixture
async def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Path]:
    try:
        conn = await asyncpg.connect(settings.database_url, timeout=3)
        await conn.close()
    except (OSError, asyncpg.PostgresError, TimeoutError):
        pytest.skip("Postgres not reachable")
    (tmp_path / "util.py").write_text(UTIL, encoding="utf-8", newline="\n")
    (tmp_path / "app.py").write_text(APP, encoding="utf-8", newline="\n")
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test")
    try:
        yield tmp_path
    finally:
        found = await chunks_repo.get_repository_by_path(str(tmp_path))
        if found:
            await chunks_repo.delete_repository(found.id)
        await connection.close_pool()


async def _index(path: Path, monkeypatch: pytest.MonkeyPatch, **kw: bool) -> _Embedder:
    emb = _Embedder()
    monkeypatch.setattr(cli, "_get_embedder", lambda: emb)
    await cli._index_async(
        path,
        incremental=kw.get("incremental", False),
        skip_embeddings=kw.get("skip_embeddings", False),
        skip_git=True,
        **({"re_embed": True} if kw.get("re_embed") else {}),
    )
    return emb


async def _has_embedding(path: Path) -> dict[str, bool]:
    """``{chunk name: has an embedding}`` for the repo at *path*."""
    pool = await connection.get_pool()
    rows = await pool.fetch(
        "SELECT c.name, c.embedding IS NOT NULL AS has_emb FROM code_chunks c"
        " JOIN repositories r ON r.id = c.repo_id WHERE r.local_path = $1",
        str(path),
    )
    return {r["name"]: r["has_emb"] for r in rows}


async def test_skip_embeddings_keeps_stored_vectors(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _index(repo, monkeypatch)
    (repo / "app.py").write_text(APP_CHANGED, encoding="utf-8", newline="\n")
    await _index(repo, monkeypatch, skip_embeddings=True)
    assert await _has_embedding(repo) == {"helper": True, "run": False}


async def test_no_key_keeps_stored_vectors(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await _index(repo, monkeypatch)
    (repo / "app.py").write_text(APP_CHANGED, encoding="utf-8", newline="\n")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    await _index(repo, monkeypatch)
    assert await _has_embedding(repo) == {"helper": True, "run": False}


async def test_no_change_reindex_makes_zero_embed_calls(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await _index(repo, monkeypatch)
    assert sorted(first.texts) == sorted([UTIL.strip(), APP.split("\n\n\n")[1].strip()])
    second = await _index(repo, monkeypatch)
    assert second.texts == []
    assert await _has_embedding(repo) == {"helper": True, "run": True}


async def test_reindex_embeds_only_changed_chunks(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _index(repo, monkeypatch)
    (repo / "app.py").write_text(APP_CHANGED, encoding="utf-8", newline="\n")
    second = await _index(repo, monkeypatch)
    assert second.texts == ["def run():\n    return helper() + 1"]
    assert await _has_embedding(repo) == {"helper": True, "run": True}


async def test_duplicate_content_embedded_once(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (repo / "copy.py").write_text(UTIL, encoding="utf-8", newline="\n")
    first = await _index(repo, monkeypatch)
    assert first.texts.count(UTIL.strip()) == 1
    pool = await connection.get_pool()
    assert (
        await pool.fetchval(
            "SELECT COUNT(*) FROM code_chunks c JOIN repositories r ON r.id = c.repo_id"
            " WHERE r.local_path = $1 AND c.name = 'helper' AND c.embedding IS NOT NULL",
            str(repo),
        )
        == 2
    )


async def test_re_embed_ignores_stored_vectors(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After an embedding model change, --re-embed must replace every vector."""
    await _index(repo, monkeypatch)
    second = await _index(repo, monkeypatch, re_embed=True)
    assert len(second.texts) == 2


async def test_missing_embeddings_warning_names_full_index(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    out = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", out)
    await _index(repo, monkeypatch, skip_embeddings=True)
    assert "next full index" in out.export_text()


async def _stored_fingerprint(path: Path) -> str | None:
    found = await chunks_repo.get_repository_by_path(str(path))
    assert found is not None
    return found.embedding_fingerprint


async def test_index_stores_the_embedding_fingerprint(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextcraft.embeddings.base import embedding_fingerprint

    await _index(repo, monkeypatch)
    assert await _stored_fingerprint(repo) == embedding_fingerprint()


async def test_model_change_re_embeds_everything_on_a_plain_index(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    await _index(repo, monkeypatch)
    monkeypatch.setattr(settings, "embedding_model", "gemini-embedding-3")
    out = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", out)
    second = await _index(repo, monkeypatch)
    assert len(second.texts) == 2
    assert "re-embedding all chunks" in out.export_text()
    assert (await _stored_fingerprint(repo) or "").find("gemini-embedding-3") >= 0


async def test_legacy_index_without_fingerprint_is_re_embedded(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index made before fingerprints existed holds vectors of unknown origin."""
    await _index(repo, monkeypatch)
    pool = await connection.get_pool()
    await pool.execute(
        "UPDATE repositories SET embedding_fingerprint = NULL WHERE local_path = $1", str(repo)
    )
    second = await _index(repo, monkeypatch)
    assert len(second.texts) == 2


async def test_skip_embeddings_after_model_change_keeps_vectors_and_old_fingerprint(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _index(repo, monkeypatch)
    before = await _stored_fingerprint(repo)
    monkeypatch.setattr(settings, "embedding_model", "gemini-embedding-3")
    await _index(repo, monkeypatch, skip_embeddings=True)
    assert await _has_embedding(repo) == {"helper": True, "run": True}
    assert await _stored_fingerprint(repo) == before


async def test_null_fingerprint_index_says_no_embeddings_were_recorded(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    await _index(repo, monkeypatch, skip_embeddings=True)  # never embedded: NULL fingerprint
    out = Console(record=True, width=200)
    monkeypatch.setattr(cli, "console", out)
    await _index(repo, monkeypatch)
    text = out.export_text()
    assert "No embeddings recorded for the current model" in text
    assert "changed since the last index" not in text


async def test_upsert_without_a_fingerprint_keeps_the_stored_one(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _index(repo, monkeypatch)
    before = await _stored_fingerprint(repo)
    await chunks_repo.upsert_repository(name="x", local_path=str(repo))
    assert before is not None and await _stored_fingerprint(repo) == before


async def test_hnsw_index_is_built_only_when_this_run_embeds(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Gemini key with the OpenAI provider embeds nothing, so no vector index either."""
    built: list[bool] = []

    async def create_hnsw_index() -> None:
        built.append(True)

    monkeypatch.setattr(chunks_repo, "create_hnsw_index", create_hnsw_index)
    monkeypatch.setattr(settings, "embedding_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "")
    await _index(repo, monkeypatch)
    assert built == []
