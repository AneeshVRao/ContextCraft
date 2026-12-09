"""POST /index needs a bearer token, or (without one) a path inside an allowed root."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

import contextcraft.cli.main as cli
from contextcraft.api import main as api


@pytest.fixture
def indexed(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []

    async def fake_index(repo_path: Path, **_: Any) -> None:
        calls.append(repo_path)

    monkeypatch.setattr(cli, "_index_async", fake_index)
    monkeypatch.setattr(api.settings, "api_token", "")
    monkeypatch.setattr(api.settings, "allowed_index_roots", [])
    return calls


async def _post(path: Path, headers: dict[str, str] | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/index", json={"repo_path": str(path)}, headers=headers)
    await asyncio.gather(*api._background_tasks)
    return resp


async def test_rejected_without_token_or_roots(indexed: list[Path], tmp_path: Path) -> None:
    assert (await _post(tmp_path)).status_code == 403
    assert indexed == []


async def test_allowed_root(
    indexed: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inside, outside = tmp_path / "root" / "repo", tmp_path / "other"
    inside.mkdir(parents=True)
    outside.mkdir()
    monkeypatch.setattr(api.settings, "allowed_index_roots", [str(tmp_path / "root")])
    assert (await _post(outside)).status_code == 403
    assert (await _post(inside)).status_code == 200
    assert indexed == [inside.resolve()]


async def test_bearer_token(
    indexed: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api.settings, "api_token", "s3cret")
    assert (await _post(tmp_path)).status_code == 401
    assert (await _post(tmp_path, {"Authorization": "Bearer nope"})).status_code == 401
    assert (await _post(tmp_path, {"Authorization": "Bearer s3cret"})).status_code == 200
    assert len(indexed) == 1


def test_settings_parse_comma_separated_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextcraft.config import Settings

    monkeypatch.setenv("CONTEXTCRAFT_ALLOWED_INDEX_ROOTS", "/a, /b")
    assert Settings().allowed_index_roots == ["/a", "/b"]
