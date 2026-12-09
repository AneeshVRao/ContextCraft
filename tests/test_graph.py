"""Tests for the cross-file dependency graph resolver.

Uses ContextCraft's own codebase as the test corpus, validated against
the hand-traced ground truth in tests/fixtures/import_ground_truth.txt.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from uuid import uuid4

import pytest

from contextcraft.graph.models import ChunkEdge
from contextcraft.graph.resolver import (
    _module_names,
    build_chunk_registry,
    resolve_all,
    resolve_imports,
    resolve_inheritance,
)
from contextcraft.models import ChunkType, CodeChunk, Language

FIXTURES = Path(__file__).parent / "fixtures"


def _make_chunk(
    file_path: str,
    name: str = "test",
    content: str = "",
    imports: list[str] | None = None,
    chunk_type: ChunkType = ChunkType.FUNCTION,
) -> CodeChunk:
    """Helper to create a CodeChunk for testing."""
    return CodeChunk(
        file_path=file_path,
        chunk_type=chunk_type,
        name=name,
        content=content,
        start_line=1,
        end_line=10,
        language=Language.PYTHON,
        imports=imports or [],
    )


@pytest.mark.unit
class TestModuleNames(unittest.TestCase):
    """Module names come from the path relative to the source root."""

    def test_src_layout(self) -> None:
        assert _module_names("src/contextcraft/db/connection.py") == {
            "src.contextcraft.db.connection",
            "contextcraft.db.connection",
        }

    def test_flat_layout(self) -> None:
        assert _module_names("pkg/config.py") == {"pkg.config"}

    def test_package_init(self) -> None:
        assert _module_names("src/pkg/reranker/__init__.py") == {
            "src.pkg.reranker",
            "pkg.reranker",
        }

    def test_non_python(self) -> None:
        assert _module_names("web/page.tsx") == set()


@pytest.mark.unit
class TestBuildChunkRegistry(unittest.TestCase):
    """Test chunk registry construction."""

    def test_groups_by_file(self) -> None:
        c1 = _make_chunk("config.py", name="func1")
        c2 = _make_chunk("config.py", name="func2")
        c3 = _make_chunk("models.py", name="class1")
        registry = build_chunk_registry([c1, c2, c3])
        assert len(registry["config.py"]) == 2
        assert len(registry["models.py"]) == 1

    def test_normalises_backslashes(self) -> None:
        c = _make_chunk("db\\connection.py")
        registry = build_chunk_registry([c])
        assert "db/connection.py" in registry


@pytest.mark.unit
class TestResolveImports(unittest.TestCase):
    """Test import edge resolution."""

    def setUp(self) -> None:
        self.config_chunk = _make_chunk("src/contextcraft/config.py", name="settings")
        self.models_chunk = _make_chunk("src/contextcraft/models.py", name="CodeChunk")
        self.registry = build_chunk_registry([self.config_chunk, self.models_chunk])

    def test_direct_import_resolves(self) -> None:
        """from contextcraft.config import settings → config.py"""
        source = _make_chunk(
            "db/connection.py",
            content="def connect(): return settings.database_url",
            imports=["from contextcraft.config import settings"],
        )
        edges = resolve_imports(source, self.registry)
        assert len(edges) == 1
        assert edges[0].target_chunk_id == self.config_chunk.id
        assert edges[0].edge_type == "imports"
        assert edges[0].confidence == 1.0

    def test_multi_import_resolves(self) -> None:
        """Multiple imports from different modules."""
        source = _make_chunk(
            "cli/main.py",
            content="def main(): settings; CodeChunk",
            imports=[
                "from contextcraft.config import settings",
                "from contextcraft.models import CodeChunk",
            ],
        )
        edges = resolve_imports(source, self.registry)
        assert len(edges) == 2
        target_ids = {e.target_chunk_id for e in edges}
        assert self.config_chunk.id in target_ids
        assert self.models_chunk.id in target_ids

    def test_star_import_skipped(self) -> None:
        """Star imports should be skipped."""
        source = _make_chunk(
            "test.py",
            imports=["from contextcraft.models import *"],
        )
        edges = resolve_imports(source, self.registry)
        assert len(edges) == 0

    def test_third_party_skipped(self) -> None:
        """Imports of modules outside the repo should be skipped."""
        source = _make_chunk(
            "test.py",
            imports=["from pydantic import BaseModel"],
        )
        edges = resolve_imports(source, self.registry)
        assert len(edges) == 0

    def test_unresolved_import_no_error(self) -> None:
        """Import to a file not in registry should produce no edges, not crash."""
        source = _make_chunk(
            "test.py",
            imports=["from contextcraft.nonexistent import foo"],
        )
        edges = resolve_imports(source, self.registry)
        assert len(edges) == 0

    def test_no_duplicate_edges(self) -> None:
        """Same target should not produce duplicate edges."""
        source = _make_chunk(
            "test.py",
            content="def f(): settings",
            imports=[
                "from contextcraft.config import settings",
                "from contextcraft.config import settings",
            ],
        )
        edges = resolve_imports(source, self.registry)
        assert len(edges) == 1


@pytest.mark.unit
class TestResolveInheritance(unittest.TestCase):
    """Test inheritance edge resolution."""

    def test_detects_inheritance(self) -> None:
        base_chunk = _make_chunk(
            "llm/base.py",
            name="BaseLLM",
            chunk_type=ChunkType.CLASS,
            content="class BaseLLM(ABC):\n    pass",
        )
        child_chunk = _make_chunk(
            "llm/openai.py",
            name="OpenAILLM",
            chunk_type=ChunkType.CLASS,
            content="class OpenAILLM(BaseLLM):\n    pass",
            imports=["from contextcraft.llm.base import BaseLLM"],
        )
        registry = build_chunk_registry([base_chunk, child_chunk])
        edges = resolve_inheritance(child_chunk, registry, [base_chunk, child_chunk])
        assert len(edges) == 1
        assert edges[0].target_chunk_id == base_chunk.id
        assert edges[0].edge_type == "inherits"
        assert edges[0].confidence == 1.0

    def test_skips_pydantic_base(self) -> None:
        """Should not create edges for BaseModel, BaseSettings, etc."""
        chunk = _make_chunk(
            "models.py",
            name="CodeChunk",
            chunk_type=ChunkType.CLASS,
            content="class CodeChunk(BaseModel):\n    pass",
        )
        edges = resolve_inheritance(chunk, {}, [chunk])
        assert len(edges) == 0

    def test_no_self_edges(self) -> None:
        """A class should not create an edge to itself."""
        chunk = _make_chunk(
            "base.py",
            name="BaseLLM",
            chunk_type=ChunkType.CLASS,
            content="class BaseLLM(ABC):\n    pass",
        )
        edges = resolve_inheritance(chunk, {}, [chunk])
        assert len(edges) == 0


@pytest.mark.unit
class TestResolveAll(unittest.TestCase):
    """Integration test for resolve_all."""

    def test_produces_both_import_and_inherit_edges(self) -> None:
        base = _make_chunk(
            "src/contextcraft/embeddings/base.py",
            name="BaseEmbedder",
            chunk_type=ChunkType.CLASS,
            content="class BaseEmbedder(ABC):\n    pass",
        )
        child = _make_chunk(
            "embeddings/openai.py",
            name="OpenAIEmbedder",
            chunk_type=ChunkType.CLASS,
            content="class OpenAIEmbedder(BaseEmbedder):\n    pass",
            imports=["from contextcraft.embeddings.base import BaseEmbedder"],
        )
        registry = build_chunk_registry([base, child])
        edges = resolve_all([base, child], registry)

        import_edges = [e for e in edges if e.edge_type == "imports"]
        inherit_edges = [e for e in edges if e.edge_type == "inherits"]

        assert len(import_edges) == 1
        assert len(inherit_edges) == 1
        assert import_edges[0].source_chunk_id == child.id
        assert inherit_edges[0].source_chunk_id == child.id


@pytest.mark.unit
class TestChunkEdgeModel(unittest.TestCase):
    """Test ChunkEdge Pydantic model."""

    def test_defaults(self) -> None:
        edge = ChunkEdge(
            source_chunk_id=uuid4(),
            target_chunk_id=uuid4(),
            edge_type="imports",
        )
        assert edge.confidence == 1.0

    def test_custom_confidence(self) -> None:
        edge = ChunkEdge(
            source_chunk_id=uuid4(),
            target_chunk_id=uuid4(),
            edge_type="imports",
            confidence=0.5,
        )
        assert edge.confidence == 0.5


REPO_ROOT = Path(__file__).parent.parent


@pytest.mark.unit
class TestRealSourceLayout(unittest.TestCase):
    """Index this repo's real src/ layout, as `contextcraft index .` does."""

    def test_src_layout_produces_import_edges(self) -> None:
        from contextcraft.parser.ast_parser import parse_file

        chunks = [
            c
            for p in sorted((REPO_ROOT / "src" / "contextcraft").rglob("*.py"))
            for c in parse_file(p, repo_root=REPO_ROOT)
        ]
        assert any(c.file_path.replace("\\", "/").startswith("src/") for c in chunks)
        edges = resolve_all(chunks, build_chunk_registry(chunks))
        by_id = {c.id: c.file_path.replace("\\", "/") for c in chunks}
        pairs = {
            (by_id[e.source_chunk_id], by_id[e.target_chunk_id])
            for e in edges
            if e.edge_type == "imports"
        }
        assert ("src/contextcraft/api/main.py", "src/contextcraft/search/hybrid.py") in pairs

    def test_any_package_name_resolves(self) -> None:
        target = _make_chunk("mypkg/util.py", name="helper")
        source = _make_chunk(
            "mypkg/app.py", content="def run(): helper()", imports=["from mypkg.util import helper"]
        )
        edges = resolve_imports(source, build_chunk_registry([target, source]))
        assert [e.target_chunk_id for e in edges] == [target.id]


def _edges(chunks: list[CodeChunk]) -> set[tuple[str, str, float]]:
    """(source name, target name, confidence) for every import edge."""
    names = {c.id: c.name for c in chunks}
    return {
        (names[e.source_chunk_id], names[e.target_chunk_id], e.confidence)
        for e in resolve_all(chunks, build_chunk_registry(chunks))
        if e.edge_type == "imports"
    }


@pytest.mark.unit
class TestPreciseImportEdges(unittest.TestCase):
    """Edges go from the chunks that use a name to the chunk that defines it."""

    def test_from_import_links_only_named_def_from_users(self) -> None:
        imp = ["from pkg.util import foo"]
        chunks = [
            _make_chunk("src/pkg/util.py", name="foo", content="def foo(): ..."),
            _make_chunk("src/pkg/util.py", name="bar", content="def bar(): ..."),
            _make_chunk("src/pkg/app.py", name="uses", content="def uses(): foo()", imports=imp),
            _make_chunk("src/pkg/app.py", name="idle", content="def idle(): food()", imports=imp),
        ]
        assert _edges(chunks) == {("uses", "foo", 1.0)}

    def test_parenthesised_and_aliased_names(self) -> None:
        imp = ["from pkg.util import (\n    foo as f,\n    bar,\n)"]
        chunks = [
            _make_chunk("src/pkg/util.py", name="foo", content="def foo(): ..."),
            _make_chunk("src/pkg/util.py", name="bar", content="def bar(): ..."),
            _make_chunk("src/pkg/app.py", name="a", content="def a(): f(); bar()", imports=imp),
        ]
        assert _edges(chunks) == {("a", "foo", 1.0), ("a", "bar", 1.0)}

    def test_module_import_uses_attribute_or_module_chunk(self) -> None:
        chunks = [
            _make_chunk("src/pkg/util.py", name="foo", content="def foo(): ..."),
            _make_chunk("src/pkg/util.py", name="bar", content="def bar(): ..."),
            _make_chunk("src/pkg/consts.py", name="consts", chunk_type=ChunkType.MODULE),
            _make_chunk(
                "src/pkg/app.py",
                name="a",
                content="def a(): util.foo(); pkg.consts.X",
                imports=["from pkg import util", "import pkg.consts"],
            ),
        ]
        assert _edges(chunks) == {("a", "foo", 1.0), ("a", "consts", 1.0)}

    def test_unresolvable_name_without_module_chunk_links_nothing(self) -> None:
        chunks = [
            _make_chunk("src/pkg/config.py", name="Settings", content="class Settings: ..."),
            _make_chunk(
                "src/pkg/app.py",
                name="a",
                content="def a(): settings.x",
                imports=["from pkg.config import settings"],
            ),
        ]
        assert _edges(chunks) == set()

    def test_name_links_only_the_module_block_assigning_it(self) -> None:
        mod = ChunkType.MODULE
        log_block = _make_chunk(
            "src/pkg/config.py", name="config", chunk_type=mod, content="logger = get()"
        )
        settings_block = _make_chunk(
            "src/pkg/config.py",
            name="config",
            chunk_type=mod,
            content="settings = Settings()\nTIMEOUT: float = 3.0",
        )
        user = _make_chunk(
            "src/pkg/app.py",
            name="a",
            content="def a(): settings.x",
            imports=["from pkg.config import settings"],
        )
        chunks = [log_block, settings_block, user]
        edges = resolve_all(chunks, build_chunk_registry(chunks))
        assert [e.target_chunk_id for e in edges] == [settings_block.id]

    def test_init_reexport_followed_at_half_confidence(self) -> None:
        chunks = [
            _make_chunk(
                "src/pkg/rr/__init__.py",
                name="__init__",
                chunk_type=ChunkType.MODULE,
                content="from pkg.rr.cohere import Cohere",
                imports=["from pkg.rr.cohere import Cohere"],
            ),
            _make_chunk("src/pkg/rr/cohere.py", name="Cohere", chunk_type=ChunkType.CLASS),
            _make_chunk(
                "src/pkg/app.py",
                name="a",
                content="def a(): Cohere()",
                imports=["from pkg.rr import Cohere"],
            ),
        ]
        assert ("a", "Cohere", 0.5) in _edges(chunks)

    def test_relative_reexport_resolves_to_definition(self) -> None:
        reexport = "from .base import Base"
        chunks = [
            _make_chunk(
                "src/pkg/sub/__init__.py",
                name="__init__",
                chunk_type=ChunkType.MODULE,
                content='__all__ = ["Base"]',
                imports=[reexport],
            ),
            _make_chunk("src/pkg/sub/base.py", name="Base", chunk_type=ChunkType.CLASS),
            _make_chunk(
                "src/pkg/use.py",
                name="f",
                content="def f(): return Base()",
                imports=["from pkg.sub import Base"],
            ),
        ]
        assert _edges(chunks) == {("f", "Base", 0.5)}

    def test_parent_relative_reexport(self) -> None:
        chunks = [
            _make_chunk(
                "src/pkg/sub/__init__.py",
                name="__init__",
                chunk_type=ChunkType.MODULE,
                content='__all__ = ["X"]',
                imports=["from ..core import X"],
            ),
            _make_chunk("src/pkg/core.py", name="X", chunk_type=ChunkType.CLASS),
            _make_chunk(
                "src/pkg/use.py",
                name="f",
                content="def f(): return X()",
                imports=["from pkg.sub import X"],
            ),
        ]
        assert _edges(chunks) == {("f", "X", 0.5)}

    def test_real_layout_links_function_to_function(self) -> None:
        from contextcraft.parser.ast_parser import parse_file

        chunks = [
            c
            for p in sorted((REPO_ROOT / "src" / "contextcraft").rglob("*.py"))
            for c in parse_file(p, repo_root=REPO_ROOT)
        ]
        targets = {t for s, t, _ in _edges(chunks) if s == "ask_question"}
        assert "hybrid_search" in targets
        assert "_search_one_repo" not in targets


@pytest.mark.unit
class TestLazyImportEdges(unittest.TestCase):
    def test_real_layout_lazy_import_forms_edge(self) -> None:
        from contextcraft.parser.ast_parser import parse_file

        chunks = [
            c
            for p in sorted((REPO_ROOT / "src" / "contextcraft").rglob("*.py"))
            for c in parse_file(p, repo_root=REPO_ROOT)
        ]
        # cli.main._ask_async imports expand_with_deps inside its body.
        targets = {t for s, t, _ in _edges(chunks) if s == "_ask_async"}
        assert "expand_with_deps" in targets


@pytest.mark.unit
class TestModuleLevelEdges(unittest.TestCase):
    def test_import_of_module_level_name_resolves(self) -> None:
        from contextcraft.parser.ast_parser import parse_file

        chunks = [
            c
            for p in sorted((REPO_ROOT / "src" / "contextcraft").rglob("*.py"))
            for c in parse_file(p, repo_root=REPO_ROOT)
        ]
        by_id = {c.id: c for c in chunks}
        pairs = {
            (by_id[e.source_chunk_id].name, by_id[e.target_chunk_id].file_path)
            for e in resolve_all(chunks, build_chunk_registry(chunks))
            if by_id[e.target_chunk_id].chunk_type == ChunkType.MODULE
        }
        # api.main.ask_question uses `settings` from `from contextcraft.config import settings`.
        assert ("ask_question", "src/contextcraft/config.py") in pairs
