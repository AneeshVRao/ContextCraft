"""Tests must run on their own database, never on the one that holds the real index."""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from contextcraft.config import Settings, settings
from contextcraft.db import connection
from tests.conftest import TEST_DB, prepare_database, with_database


def test_settings_point_at_the_test_database() -> None:
    # A fresh Settings() too: it must not fall back to the developer's .env.
    for url in (settings.database_url, Settings().database_url):
        assert urlsplit(url).path == f"/{TEST_DB}"


def test_with_database_changes_only_the_name() -> None:
    url = "postgresql://u:p%40ss@db.example:6543/main?sslmode=require"
    assert with_database(url, "x") == "postgresql://u:p%40ss@db.example:6543/x?sslmode=require"


async def test_the_pool_connects_to_the_test_database(database: None) -> None:
    pool = await connection.get_pool()
    try:
        assert await pool.fetchval("SELECT current_database()") == TEST_DB
    finally:
        await connection.close_pool()


async def test_refuses_any_other_database(database: None) -> None:
    other = with_database(settings.database_url, "postgres")
    with pytest.raises(pytest.exit.Exception, match="refusing to run"):
        await prepare_database(other)
