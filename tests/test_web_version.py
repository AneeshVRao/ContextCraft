"""The web UI footer must show the API's version (GET /health), not a hardcoded one."""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).parent.parent / "web" / "src" / "app"


def test_footer_has_no_hardcoded_version() -> None:
    page = (WEB / "page.tsx").read_text(encoding="utf-8")
    assert not re.search(r"v\d+\.\d+\.\d+", page)
    assert '"/api/health"' in page


def test_health_proxy_route_forwards_to_api() -> None:
    route = WEB / "api" / "health" / "route.ts"
    assert route.is_file()
    assert "/health`" in route.read_text(encoding="utf-8")


def test_page_handles_warning_events() -> None:
    """The API sends ``{type: "warning"}`` when reranking is skipped; the UI must show it."""
    page = (WEB / "page.tsx").read_text(encoding="utf-8")
    assert 'data.type === "warning"' in page
    assert "setWarning(" in page
    assert 'role="status"' in page
