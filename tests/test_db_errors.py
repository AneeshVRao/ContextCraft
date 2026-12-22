"""Errors about the database connection must not show the password."""

from __future__ import annotations

import traceback

import pytest

from contextcraft import startup
from contextcraft.db import connection


@pytest.mark.parametrize(
    "password",
    ["s3cret/pw", "s3cret#pw", "pw?s3cret", "s3cret[pw", "/s3cret", "7788/s3cret", "7788#s3cret"],
)
async def test_an_address_that_cannot_be_read_is_reported_without_it(
    monkeypatch: pytest.MonkeyPatch, password: str
) -> None:
    """Such a password cuts the address in the wrong place. The parser quotes a piece, or takes
    it for the name of the database, which the server would then quote."""

    async def connect_anyway(**kw: object) -> None:
        raise OSError(f"connected to the wrong place: {kw['dsn']}")

    async def no_sleep(seconds: float) -> None:
        return None

    if password.startswith(("/", "7788")):
        monkeypatch.setattr(connection.asyncpg, "create_pool", connect_anyway)
        monkeypatch.setattr(connection.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(connection, "_pool", None)
    url = f"postgresql://user:{password}@localhost:5432/db"
    monkeypatch.setattr(connection.settings, "database_url", url)
    with pytest.raises(RuntimeError, match=r"CONTEXTCRAFT_DATABASE_URL.*%2F") as error:
        await connection.get_pool()
    assert "s3cret" not in "".join(traceback.format_exception(error.value))


async def test_an_at_sign_in_the_database_name_is_fine(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[object] = []

    async def create_pool(**kw: object) -> str:
        asked.append(kw["dsn"])
        return "pool"

    url = "postgresql://user:p%2Fw@localhost/my@db"
    monkeypatch.setattr(connection.asyncpg, "create_pool", create_pool)
    monkeypatch.setattr(connection, "_pool", None)
    monkeypatch.setattr(connection.settings, "database_url", url)
    assert (await connection.get_pool(), asked) == ("pool", [url])


async def test_the_api_startup_check_does_not_show_the_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def get_pool() -> None:
        raise RuntimeError("Could not connect to database after 5 attempts: refused")

    monkeypatch.setattr(startup, "get_pool", get_pool)
    monkeypatch.setattr(startup.settings, "database_url", "postgresql://user:s3cret@db.example/x")
    with pytest.raises(RuntimeError, match=r"PostgreSQL.*refused") as error:
        await startup.verify_startup()
    assert "s3cret" not in str(error.value)
