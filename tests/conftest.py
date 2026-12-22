"""Sends every test to its own database, so a bad test can't damage the real index.

The test database sits on the server that CONTEXTCRAFT_DATABASE_URL names and is created
when missing. DB-backed tests request the ``database`` fixture.
"""

from __future__ import annotations

import asyncio
import os
from urllib.parse import urlsplit

import asyncpg
import pytest

from contextcraft.config import settings

TEST_DB = "contextcraft_test"


def with_database(url: str, name: str) -> str:
    """*url* with its database replaced by *name*."""
    return urlsplit(url)._replace(path=f"/{name}").geturl()


# On import, so it is done before any test module loads. The environment variable covers
# new Settings() objects and subprocesses, and wins over .env.
settings.database_url = with_database(settings.database_url, TEST_DB)
# Tests expect the default search to find every chunk, which the approximate vector index doesn't
# promise. Postgres does use it on a tiny table if autovacuum last saw that table empty.
settings.database_url += f"{'&' if '?' in settings.database_url else '?'}enable_indexscan=off"
os.environ["CONTEXTCRAFT_DATABASE_URL"] = settings.database_url

_unreachable: str | None = None


async def prepare_database(url: str) -> None:
    """Create the test database if it is missing; stop the run if *url* leads anywhere else."""
    try:
        conn = await asyncpg.connect(url, timeout=3)
    except asyncpg.InvalidCatalogNameError:
        admin = await asyncpg.connect(with_database(url, "postgres"), timeout=3)
        try:
            await admin.execute(f"CREATE DATABASE {TEST_DB}")
        except asyncpg.DuplicateDatabaseError:
            pass  # another test run created it first
        finally:
            await admin.close()
        conn = await asyncpg.connect(url, timeout=3)
    try:
        name = await conn.fetchval("SELECT current_database()")
    finally:
        await conn.close()
    if name != TEST_DB:
        pytest.exit(f"refusing to run: tests need {TEST_DB}, but got {name}", returncode=1)


def pytest_sessionstart() -> None:
    global _unreachable
    try:
        asyncio.run(prepare_database(settings.database_url))
    except (OSError, asyncpg.PostgresError, TimeoutError) as exc:
        _unreachable = f"Postgres not usable: {type(exc).__name__}: {exc}"


@pytest.fixture
def database() -> None:
    """Skip without Postgres. On CI fail instead, or a broken setup would look green."""
    if _unreachable:
        (pytest.fail if os.environ.get("CI") else pytest.skip)(_unreachable)
