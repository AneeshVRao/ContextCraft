"""Import resolver — maps code chunk imports to chunk IDs in the database.

Resolves static, absolute imports within the indexed repository only. Module
names come from each file's path relative to its source root (``src/`` or the
repo root), so any package name works.

Handles:
- Direct imports: ``from pkg.config import settings`` → confidence=1.0
- ``__init__.py`` re-exports: ``from pkg import settings`` → confidence=0.5

Skips:
- Star imports (``from x import *``)
- Conditional imports (``try: ... except ImportError: ...``)
- Dynamic imports (``importlib.import_module(...)``)
- Third-party packages (not in chunk_registry)
"""

from __future__ import annotations

import logging
import re
from uuid import UUID

from contextcraft.graph.models import ChunkEdge
from contextcraft.models import CodeChunk

logger = logging.getLogger(__name__)


def _module_names(path: str) -> set[str]:
    """Dotted module names a repo-relative ``.py`` path can be imported as.

    The source root is the innermost ``src/`` directory if there is one,
    otherwise the repo root. Both spellings are returned so flat and
    ``src/`` layouts resolve:

    ``src/pkg/db/connection.py`` → ``{"src.pkg.db.connection", "pkg.db.connection"}``
    ``pkg/reranker/__init__.py`` → ``{"pkg.reranker"}``
    """
    if not path.endswith(".py"):
        return set()
    parts = path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    names = {".".join(parts)}
    dirs = parts[:-1]
    if "src" in dirs:
        root = len(dirs) - 1 - dirs[::-1].index("src")
        names.add(".".join(parts[root + 1 :]))
    return names - {""}


def _module_map(chunk_registry: dict[str, list[UUID]]) -> dict[str, str]:
    """Map each importable dotted module name to its registry file path."""
    return {name: path for path in chunk_registry for name in _module_names(path)}


def build_chunk_registry(
    chunks: list[CodeChunk],
) -> dict[str, list[UUID]]:
    """Build a mapping from repo-relative file paths to chunk IDs.

    A single file may contain multiple chunks (functions, classes).
    The registry maps ``"src/pkg/db/connection.py"`` → ``[uuid1, uuid2, ...]``.
    """
    registry: dict[str, list[UUID]] = {}
    for chunk in chunks:
        # Normalise backslashes to forward slashes
        path = chunk.file_path.replace("\\", "/")
        registry.setdefault(path, []).append(chunk.id)
    return registry


# Absolute ``from <module> import <names>`` (relative imports are skipped)
_FROM_IMPORT_RE = re.compile(r"^from\s+(\w+(?:\.\w+)*)\s+import\s+(.+)$", re.MULTILINE)


def resolve_imports(
    chunk: CodeChunk,
    chunk_registry: dict[str, list[UUID]],
    modules: dict[str, str] | None = None,
) -> list[ChunkEdge]:
    """Resolve static, absolute imports within the indexed repository.

    Parameters
    ----------
    chunk:
        The source chunk whose imports we are resolving.
    chunk_registry:
        Mapping from repo-relative file paths to lists of chunk UUIDs.
    modules:
        Precomputed ``_module_map(chunk_registry)``; built if omitted.

    Returns
    -------
    list[ChunkEdge]
        Edges from this chunk to every resolvable target chunk. Imports that
        land on a package ``__init__.py`` (re-exports) get confidence 0.5.
    """
    if modules is None:
        modules = _module_map(chunk_registry)
    edges: list[ChunkEdge] = []
    seen: set[tuple[UUID, str]] = set()  # (target_id, edge_type) dedup

    for imp in chunk.imports:
        # Skip star imports
        if "import *" in imp:
            logger.debug("Skipping star import: %s", imp)
            continue

        match = _FROM_IMPORT_RE.match(imp)
        if not match:
            continue

        target_path = modules.get(match.group(1))
        if target_path is None:
            logger.debug("Unresolved import in %s: %s", chunk.file_path, imp)
            continue

        confidence = 0.5 if target_path.endswith("__init__.py") else 1.0
        for target_id in chunk_registry[target_path]:
            key = (target_id, "imports")
            if key not in seen:
                seen.add(key)
                edges.append(
                    ChunkEdge(
                        source_chunk_id=chunk.id,
                        target_chunk_id=target_id,
                        edge_type="imports",
                        confidence=confidence,
                    )
                )

    return edges


def resolve_inheritance(
    chunk: CodeChunk,
    chunk_registry: dict[str, list[UUID]],
    all_chunks: list[CodeChunk],
) -> list[ChunkEdge]:
    """Detect class inheritance edges.

    Scans the chunk's content for ``class Foo(Bar):`` patterns where
    ``Bar`` is a class defined in another file that was imported.

    Parameters
    ----------
    chunk:
        The source chunk to analyse.
    chunk_registry:
        File path → chunk ID mapping.
    all_chunks:
        All chunks in the repo (used to look up class names).

    Returns
    -------
    list[ChunkEdge]
        Inheritance edges with ``edge_type='inherits'``.
    """
    edges: list[ChunkEdge] = []

    # Build a name → chunk_id mapping for classes
    class_name_map: dict[str, list[UUID]] = {}
    for c in all_chunks:
        if c.chunk_type.value == "class":
            class_name_map.setdefault(c.name, []).append(c.id)

    # Find class definitions in this chunk that inherit from known classes
    class_pattern = re.compile(r"class\s+\w+\((\w+(?:,\s*\w+)*)\):")
    for match in class_pattern.finditer(chunk.content):
        bases = [b.strip() for b in match.group(1).split(",")]
        for base_name in bases:
            # Skip stdlib bases
            if base_name in (
                "BaseModel",
                "BaseSettings",
                "ABC",
                "Protocol",
                "Exception",
                "Enum",
                "str",
                "int",
                "object",
            ):
                continue
            if base_name in class_name_map:
                for target_id in class_name_map[base_name]:
                    # Don't create self-edges
                    if target_id != chunk.id:
                        edges.append(
                            ChunkEdge(
                                source_chunk_id=chunk.id,
                                target_chunk_id=target_id,
                                edge_type="inherits",
                                confidence=1.0,
                            )
                        )

    return edges


def resolve_all(
    chunks: list[CodeChunk],
    chunk_registry: dict[str, list[UUID]],
) -> list[ChunkEdge]:
    """Resolve all import and inheritance edges for a list of chunks.

    This is the main entry point — call once after indexing.
    """
    all_edges: list[ChunkEdge] = []
    modules = _module_map(chunk_registry)
    for chunk in chunks:
        all_edges.extend(resolve_imports(chunk, chunk_registry, modules))
        all_edges.extend(resolve_inheritance(chunk, chunk_registry, chunks))

    logger.info(
        "Resolved %d edges (%d imports, %d inherits)",
        len(all_edges),
        sum(1 for e in all_edges if e.edge_type == "imports"),
        sum(1 for e in all_edges if e.edge_type == "inherits"),
    )
    return all_edges
