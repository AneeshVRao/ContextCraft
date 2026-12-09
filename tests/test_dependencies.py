"""Provider SDKs must be upper-bounded so a new major can't break CI unannounced."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_DEPS: list[str] = tomllib.loads(
    (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
)["project"]["dependencies"]


def _name(dep: str) -> str:
    return re.split(r"[\[<>=!~; ]", dep, maxsplit=1)[0].lower()


def test_provider_sdks_have_upper_bound() -> None:
    for sdk in ("anthropic", "openai", "cohere", "google-genai"):
        spec = next(d for d in _DEPS if _name(d) == sdk)
        assert "<" in spec, f"{sdk} has no upper bound: {spec}"


def test_no_unused_or_stale_deps() -> None:
    names = {_name(d) for d in _DEPS}
    assert not names & {"structlog", "gitpython", "tiktoken", "pgvector"}
    assert not any(d.startswith("typer[") for d in _DEPS)
