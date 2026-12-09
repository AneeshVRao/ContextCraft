"""Settings must load the list values the way .env.example writes them."""

from __future__ import annotations

from pathlib import Path

import pytest

from contextcraft.config import Settings

ENV_EXAMPLE = Path(__file__).parent.parent / ".env.example"


def test_allowed_origins_comma_separated_as_in_env_example(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = next(
        ln
        for ln in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if ln.startswith("CONTEXTCRAFT_ALLOWED_ORIGINS=")
    )
    value = line.split("=", 1)[1]
    assert "," in value
    monkeypatch.setenv("CONTEXTCRAFT_ALLOWED_ORIGINS", value)
    assert Settings().allowed_origins == [v.strip() for v in value.split(",")]


def _bare_settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    """Settings from code defaults plus ``env`` only: no .env file, no stray env vars."""
    for name in (
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "GEMINI_CHAT_MODEL",
        "RERANK_MODEL",
    ):
        monkeypatch.delenv(f"CONTEXTCRAFT_{name}", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(f"CONTEXTCRAFT_{name}", value)
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_default_embedding_model_is_gemini_embedding_2(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _bare_settings(monkeypatch).embedding_model == "gemini-embedding-2"


def test_openai_without_a_model_gets_an_openai_default(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _bare_settings(monkeypatch, EMBEDDING_PROVIDER="openai")
    assert s.embedding_model == "text-embedding-3-small"


def test_openai_keeps_an_explicit_openai_model(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _bare_settings(
        monkeypatch, EMBEDDING_PROVIDER="openai", EMBEDDING_MODEL="text-embedding-3-large"
    )
    assert s.embedding_model == "text-embedding-3-large"


def test_openai_with_a_gemini_model_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Gemini embedding model"):
        _bare_settings(
            monkeypatch, EMBEDDING_PROVIDER="openai", EMBEDDING_MODEL="gemini-embedding-2"
        )


def test_default_gemini_chat_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _bare_settings(monkeypatch).gemini_chat_model == "gemini-3.5-flash-lite"


def test_default_rerank_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _bare_settings(monkeypatch).rerank_model == "rerank-v5.0-pro"


@pytest.mark.parametrize("model", ["text-embedding-004", "embedding-001", "gemini-embedding-001"])
def test_openai_refuses_old_gemini_embedding_names(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    with pytest.raises(ValueError, match="Gemini embedding model"):
        _bare_settings(monkeypatch, EMBEDDING_PROVIDER="openai", EMBEDDING_MODEL=model)
