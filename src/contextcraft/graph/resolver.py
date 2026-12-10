"""Import resolver — maps code chunk imports to chunk IDs in the database.

Resolves static, absolute imports within the indexed repository only. Module
names come from each file's path relative to its source root (``src/`` or the
repo root), so any package name works.

Handles:
- ``from pkg.util import foo`` → foo's chunk, from the chunks that use ``foo``
- ``import pkg.util`` / ``from pkg import util`` → the defs used as ``util.x``,
  else util's module-level chunk (or nothing if it has none)
- ``__init__.py`` re-exports, followed one hop → confidence=0.5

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
from contextcraft.models import ChunkType, CodeChunk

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


def _module_map(chunk_registry: dict[str, list[CodeChunk]]) -> dict[str, str]:
    """Map each importable dotted module name to its registry file path."""
    return {name: path for path in chunk_registry for name in _module_names(path)}


def build_chunk_registry(
    chunks: list[CodeChunk],
) -> dict[str, list[CodeChunk]]:
    """Build a mapping from repo-relative file paths to the chunks in that file.

    The registry maps ``"src/pkg/db/connection.py"`` → ``[chunk1, chunk2, ...]``.
    """
    registry: dict[str, list[CodeChunk]] = {}
    for chunk in chunks:
        # Normalise backslashes to forward slashes
        path = chunk.file_path.replace("\\", "/")
        registry.setdefault(path, []).append(chunk)
    return registry


_FROM_RE = re.compile(r"from\s+(\.*\w+(?:\.\w+)*|\.+)\s+import\s+(.+)")
_IMPORT_RE = re.compile(r"import\s+(.+)")


def _parse_import(stmt: str) -> list[tuple[str, str | None, str]]:
    """Split one import statement into ``(module, name, local_token)`` bindings.

    ``name`` is ``None`` for ``import x``. ``local_token`` is what the code
    uses to refer to it (the alias, or the dotted module for ``import a.b``).
    Relative modules keep their leading dots (see ``_absolute``); star imports
    yield nothing.
    """
    flat = " ".join(stmt.replace("(", " ").replace(")", " ").replace("\\", " ").split())
    bindings: list[tuple[str, str | None, str]] = []
    if m := _FROM_RE.fullmatch(flat):
        for part in m.group(2).split(","):
            bits = part.split()
            if bits and bits[0] != "*":
                bindings.append((m.group(1), bits[0], bits[-1]))
    elif m := _IMPORT_RE.fullmatch(flat):
        for part in m.group(1).split(","):
            bits = part.split()
            if bits:
                bindings.append((bits[0], None, bits[-1]))
    return bindings


def _absolute(module: str, package: str) -> str:
    """Resolve a relative *module* (``.base``, ``..core``) against dotted *package*."""
    rest = module.lstrip(".")
    up = len(module) - len(rest) - 1  # "." is the package itself
    if up < 0:
        return module
    parts = package.split(".")
    if up >= len(parts):
        return module  # climbs above the top package: leave it unresolvable
    return ".".join(parts[: len(parts) - up] + ([rest] if rest else []))


def _uses(token: str, code: str) -> bool:
    return re.search(rf"(?<![\w.]){re.escape(token)}(?!\w)", code) is not None


def _assigns(code: str, name: str) -> bool:
    """Whether *code* assigns *name* at line start (``name =``, ``name: T =``, ``name +=``)."""
    return re.search(rf"^{re.escape(name)}\s*(:|[-+*/|&]?=)", code, re.MULTILINE) is not None


def _defs(chunks: list[CodeChunk], name: str) -> list[CodeChunk]:
    """Top-level function/class chunks called *name*."""
    return [
        c
        for c in chunks
        if c.name == name and c.parent_name is None and c.chunk_type != ChunkType.MODULE
    ]


def _module_targets(chunks: list[CodeChunk], token: str, code: str) -> list[CodeChunk]:
    """Defs referenced as ``token.<name>`` in *code*, else the file's module chunk."""
    used = [
        c
        for c in chunks
        if c.parent_name is None
        and c.chunk_type != ChunkType.MODULE
        and _uses(f"{token}.{c.name}", code)
    ]
    return used or [c for c in chunks if c.chunk_type == ChunkType.MODULE]


def _resolve_binding(
    module: str,
    name: str | None,
    token: str,
    code: str,
    registry: dict[str, list[CodeChunk]],
    modules: dict[str, str],
    follow_reexport: bool = True,
) -> list[tuple[CodeChunk, float]]:
    """Target chunks (with confidence) for one import binding used in *code*."""
    path = modules.get(module)
    if name is None:
        return [(c, 1.0) for c in _module_targets(registry[path], token, code)] if path else []
    if f"{module}.{name}" in modules:  # ``from pkg import submodule``
        sub = registry[modules[f"{module}.{name}"]]
        return [(c, 1.0) for c in _module_targets(sub, token, code)]
    if path is None:
        return []
    file_chunks = registry[path]
    if defs := _defs(file_chunks, name):
        return [(c, 1.0) for c in defs]
    if follow_reexport and path.endswith("__init__.py"):
        reexports = {imp for c in file_chunks for imp in c.imports}
        for stmt in reexports:
            for mod2, name2, token2 in _parse_import(stmt):
                if token2 == name and name2 is not None:
                    mod2 = _absolute(mod2, module)  # ``module`` is the __init__'s package
                    found = _resolve_binding(mod2, name2, name, code, registry, modules, False)
                    return [(c, 0.5) for c, _ in found]
    blocks = [c for c in file_chunks if c.chunk_type == ChunkType.MODULE]
    assigning = [c for c in blocks if _assigns(c.content, name)]
    if path.endswith("__init__.py"):  # a package's __init__ is not the definition
        return [(c, 1.0) for c in assigning]
    return [(c, 1.0) for c in assigning or blocks]


def resolve_imports(
    chunk: CodeChunk,
    chunk_registry: dict[str, list[CodeChunk]],
    modules: dict[str, str] | None = None,
) -> list[ChunkEdge]:
    """Resolve static, absolute imports within the indexed repository.

    An edge goes from *chunk* only for imported names its code actually uses
    (the import statements themselves don't count), and only to the chunk
    that defines that name: the function/class for ``from x import foo``;
    for a module (``import x`` / ``from pkg import x``) the defs used as
    ``x.<name>``, else the file's module-level chunk, else nothing.

    Parameters
    ----------
    chunk:
        The source chunk whose imports we are resolving.
    chunk_registry:
        Mapping from repo-relative file paths to the chunks in that file.
    modules:
        Precomputed ``_module_map(chunk_registry)``; built if omitted.

    Returns
    -------
    list[ChunkEdge]
        Edges from this chunk to every resolvable target chunk. Names reached
        through a package ``__init__.py`` re-export get confidence 0.5.
    """
    if modules is None:
        modules = _module_map(chunk_registry)
    code = chunk.content
    for stmt in chunk.imports:
        code = code.replace(stmt, "")

    edges: list[ChunkEdge] = []
    seen: set[UUID] = {chunk.id}  # dedup; no self-edges
    for stmt in chunk.imports:
        for module, name, token in _parse_import(stmt):
            if not _uses(token, code):
                continue
            targets = _resolve_binding(module, name, token, code, chunk_registry, modules)
            for target, confidence in targets:
                if target.id not in seen:
                    seen.add(target.id)
                    edges.append(
                        ChunkEdge(
                            source_chunk_id=chunk.id,
                            target_chunk_id=target.id,
                            edge_type="imports",
                            confidence=confidence,
                        )
                    )
    return edges


def resolve_inheritance(
    chunk: CodeChunk,
    chunk_registry: dict[str, list[CodeChunk]],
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
        # A class chunk with a parent is a field group (named by its first field), not a class.
        if c.chunk_type.value == "class" and c.parent_name is None:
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
    chunk_registry: dict[str, list[CodeChunk]],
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
