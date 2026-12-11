"""Abstract base class for embedding providers.

All embedders implement the same async interface so the rest of the
codebase can swap providers via a single config change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING

from contextcraft.config import settings

if TYPE_CHECKING:
    from contextcraft.models import Repository

# Bump when the text sent for embedding changes (e.g. the Gemini task prefixes in
# embeddings/gemini.py): every stored vector then gets re-embedded on the next index.
EMBEDDING_FORMAT_VERSION = 1


def embedding_fingerprint() -> str:
    """Name the vector space new embeddings land in; stored per repo to detect stale vectors."""
    return f"{settings.embedding_provider}:{settings.embedding_model}:v{EMBEDDING_FORMAT_VERSION}"


def stale_embedding_warning(repos: Iterable[Repository]) -> str | None:
    """Name the repos whose stored vectors no longer match the current embedder, if any."""
    current = embedding_fingerprint()
    stale = [r for r in repos if r.embedding_fingerprint != current]
    if not stale:
        return None
    changed = [r.name for r in stale if r.embedding_fingerprint is not None]
    # NULL: never embedded (only --skip-embeddings) or indexed before fingerprints existed.
    unknown = [r.name for r in stale if r.embedding_fingerprint is None]
    reasons = [
        f"{', '.join(names)}: {reason}"
        for names, reason in (
            (changed, "indexed with a different embedding model or format"),
            (unknown, "has no vectors from the current embedding model"),
        )
        if names
    ]
    return (
        "; ".join(reasons)
        + ", so vector search is unreliable. Re-embed with: "
        + "; ".join(_index_command(r) for r in stale)
        + "."
    )


def partial_embedding_warning(repos: Iterable[Repository]) -> str | None:
    """Name the repos an ``index --embed-limit`` run has embedded only in part, if any."""
    return (
        "; ".join(
            f"{r.name}: {r.embedded_chunks:,}/{r.chunk_count:,} chunks embedded, so vector search"
            f" sees only those. Continue with: {_index_command(r)}."
            for r in repos
            if r.is_partially_embedded
        )
        or None
    )


def embedding_warnings(repos: Iterable[Repository]) -> str | None:
    """The stale and partial warnings for *repos*, joined into one message, if any."""
    repos = list(repos)
    found = [w for w in (stale_embedding_warning(repos), partial_embedding_warning(repos)) if w]
    return " ".join(found) or None


def _index_command(repo: Repository) -> str:
    """The command that (re-)embeds *repo*: resumable once it is partly embedded, since a
    plain full index of a large repo would hit the daily quota and keep nothing."""
    path = repo.local_path
    quoted = f'"{path}"' if any(c.isspace() for c in path) else path
    limit = " --embed-limit 950" if repo.is_partially_embedded else ""
    return f"contextcraft index {quoted}{limit}"


class EmbeddingQuotaExhaustedError(RuntimeError):
    """The provider's daily embedding quota is used up; retrying today is pointless."""


class BaseEmbedder(ABC):
    """Interface that every embedding provider must implement."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts and return their vector representations.

        Parameters
        ----------
        texts:
            Strings to embed.  The implementation handles batching and
            rate-limit retries internally.

        Returns
        -------
        list[list[float]]
            One embedding vector per input text, in the same order.
        """
        ...

    @abstractmethod
    async def embed_single(self, text: str) -> list[float]:
        """Embed a single text string.  Convenience wrapper."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a search question. Providers with a separate query form override this."""
        return await self.embed_single(text)
