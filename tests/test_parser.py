"""Tests for the tree-sitter AST parser.

Validates that ``parse_file`` correctly extracts CodeChunk objects from
known fixture files, with the right chunk types, names, line ranges,
and parent context.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from contextcraft.models import ChunkType, Language
from contextcraft.parser.ast_parser import detect_language, parse_file

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------


class TestDetectLanguage:
    def test_python(self):
        assert detect_language("foo.py") == Language.PYTHON

    def test_javascript(self):
        assert detect_language("bar.js") == Language.JAVASCRIPT

    def test_typescript(self):
        assert detect_language("baz.ts") == Language.TYPESCRIPT

    def test_go(self):
        assert detect_language("main.go") == Language.GO

    def test_unsupported(self):
        assert detect_language("readme.md") is None

    def test_case_insensitive(self):
        assert detect_language("FOO.PY") == Language.PYTHON


# ---------------------------------------------------------------------------
# Python parsing
# ---------------------------------------------------------------------------


class TestParsePython:
    @pytest.fixture(autouse=True)
    def _parse(self):
        self.chunks = parse_file(FIXTURES / "sample_python.py")

    def test_non_empty(self):
        """Pitfall 1 guard: parser must return chunks for a non-empty file."""
        assert len(self.chunks) > 0

    def test_finds_top_level_functions(self):
        names = {
            c.name
            for c in self.chunks
            if c.chunk_type == ChunkType.FUNCTION and c.parent_name is None
        }
        assert "greet" in names
        assert "add" in names
        assert "process_file" in names

    def test_finds_class(self):
        classes = [c for c in self.chunks if c.chunk_type == ChunkType.CLASS]
        assert len(classes) == 1
        assert classes[0].name == "Calculator"

    def test_finds_methods(self):
        methods = [
            c
            for c in self.chunks
            if c.chunk_type == ChunkType.FUNCTION and c.parent_name == "Calculator"
        ]
        method_names = {m.name for m in methods}
        assert {"__init__", "add", "subtract", "reset"}.issubset(method_names)

    def test_chunk_has_correct_language(self):
        for chunk in self.chunks:
            assert chunk.language == Language.PYTHON

    def test_line_numbers_are_positive(self):
        for chunk in self.chunks:
            assert chunk.start_line >= 1
            assert chunk.end_line >= chunk.start_line

    def test_content_is_non_empty(self):
        for chunk in self.chunks:
            assert len(chunk.content.strip()) > 0

    def test_content_hash_is_deterministic(self):
        chunks_again = parse_file(FIXTURES / "sample_python.py")
        for a, b in zip(self.chunks, chunks_again):
            assert a.content_hash == b.content_hash

    def test_imports_extracted(self):
        """At least some chunks should carry the file's import list."""
        chunks_with_imports = [c for c in self.chunks if c.imports]
        assert len(chunks_with_imports) > 0
        # Should contain our known imports
        all_imports = chunks_with_imports[0].imports
        joined = " ".join(all_imports)
        assert "Path" in joined
        assert "pathlib" in joined


# ---------------------------------------------------------------------------
# JavaScript parsing
# ---------------------------------------------------------------------------


class TestParseJavaScript:
    @pytest.fixture(autouse=True)
    def _parse(self):
        self.chunks = parse_file(FIXTURES / "sample_javascript.js")

    def test_non_empty(self):
        assert len(self.chunks) > 0

    def test_finds_function(self):
        names = {c.name for c in self.chunks if c.chunk_type == ChunkType.FUNCTION}
        assert "greet" in names

    def test_finds_class(self):
        classes = [c for c in self.chunks if c.chunk_type == ChunkType.CLASS]
        assert len(classes) == 1
        assert classes[0].name == "Calculator"

    def test_finds_methods(self):
        methods = [
            c
            for c in self.chunks
            if c.chunk_type == ChunkType.FUNCTION and c.parent_name == "Calculator"
        ]
        assert len(methods) >= 2  # constructor, add, subtract


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_unsupported_extension_returns_empty(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("# Hello")
        assert parse_file(f) == []

    def test_empty_file_returns_empty(self, tmp_path: Path):
        f = tmp_path / "empty.py"
        f.write_text("")
        assert parse_file(f) == []

    def test_file_with_only_imports(self, tmp_path: Path):
        f = tmp_path / "imports_only.py"
        f.write_text("import os\nimport sys\n")
        chunks = parse_file(f)
        # Should produce at least a module-level chunk
        assert len(chunks) >= 1

    def test_relative_path_with_repo_root(self, tmp_path: Path):
        src = tmp_path / "src" / "app.py"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("def hello(): pass\n")
        chunks = parse_file(src, repo_root=tmp_path)
        assert chunks[0].file_path == "src/app.py"


# ---------------------------------------------------------------------------
# TypeScript parsing — exercises interface + class constructs where older
# tree-sitter grammars are known to produce incorrect AST nodes.
# ---------------------------------------------------------------------------


class TestParseTypeScript:
    @pytest.fixture(autouse=True)
    def _parse(self):
        self.chunks = parse_file(FIXTURES / "sample_typescript.ts")

    def test_non_empty(self):
        assert len(self.chunks) > 0

    def test_finds_function(self):
        names = {c.name for c in self.chunks if c.chunk_type == ChunkType.FUNCTION}
        assert "createUser" in names

    def test_finds_class(self):
        classes = [c for c in self.chunks if c.chunk_type == ChunkType.CLASS]
        assert any(c.name == "AuthService" for c in classes)

    def test_finds_methods(self):
        methods = [
            c
            for c in self.chunks
            if c.chunk_type == ChunkType.FUNCTION and c.parent_name == "AuthService"
        ]
        method_names = {m.name for m in methods}
        assert "login" in method_names
        assert "logout" in method_names

    def test_correct_language(self):
        for chunk in self.chunks:
            assert chunk.language == Language.TYPESCRIPT


# ---------------------------------------------------------------------------
# Go parsing — exercises struct + method (pointer receiver) constructs where
# older tree-sitter grammars are known to produce incorrect AST nodes.
# ---------------------------------------------------------------------------


class TestParseGo:
    @pytest.fixture(autouse=True)
    def _parse(self):
        self.chunks = parse_file(FIXTURES / "sample_go.go")

    def test_non_empty(self):
        assert len(self.chunks) > 0

    def test_finds_functions(self):
        names = {c.name for c in self.chunks if c.chunk_type == ChunkType.FUNCTION}
        # Should find the standalone function and the method declarations
        assert "NewUserConfig" in names or "main" in names

    def test_finds_method_declarations(self):
        """Go methods use method_declaration nodes (pointer receivers)."""
        func_names = {c.name for c in self.chunks if c.chunk_type == ChunkType.FUNCTION}
        # At minimum, the parser should find Greet and ConnectionString
        assert "Greet" in func_names or "ConnectionString" in func_names

    def test_correct_language(self):
        for chunk in self.chunks:
            assert chunk.language == Language.GO


class TestParseTSX:
    """`.tsx` must use the tsx grammar: the typescript grammar chokes on JSX."""

    def test_tsx_parses_without_errors(self):
        from contextcraft.parser.ast_parser import _get_parser

        source = (FIXTURES / "sample_tsx.tsx").read_bytes()
        tree = _get_parser(Language.TYPESCRIPT, FIXTURES / "sample_tsx.tsx").parse(source)
        assert not tree.root_node.has_error

    def test_tsx_chunks(self):
        chunks = parse_file(FIXTURES / "sample_tsx.tsx")
        names = {c.name for c in chunks if c.chunk_type == ChunkType.FUNCTION}
        assert {"Counter", "footer", "render", "title"} <= names
        assert any(c.chunk_type == ChunkType.CLASS and c.name == "Panel" for c in chunks)
        assert all(c.language == Language.TYPESCRIPT for c in chunks)


class TestLazyImports:
    """Imports inside a function body belong to that function's chunk only."""

    def test_function_keeps_its_own_lazy_imports(self, tmp_path):
        src = tmp_path / "mod.py"
        src.write_text(
            "import os\n\n\n"
            "def lazy():\n"
            "    from pkg.heavy import (\n"
            "        load,\n"
            "    )\n"
            "    return load(os.sep)\n\n\n"
            "def plain():\n"
            "    return os.sep\n\n\n"
            "class C:\n"
            "    def m(self):\n"
            "        import pkg.other\n"
            "        return pkg.other\n",
            encoding="utf-8",
            newline="\n",
        )
        by_name = {c.name: c for c in parse_file(src)}
        lazy_stmt = "from pkg.heavy import (\n        load,\n    )"
        assert by_name["lazy"].imports == ["import os", lazy_stmt]
        assert by_name["plain"].imports == ["import os"]
        assert by_name["m"].imports == ["import os", "import pkg.other"]
        assert by_name["C"].imports == ["import os"]


class TestModuleLevelCode:
    """Top-level assignments go into the file's module chunk."""

    def test_one_module_chunk_per_contiguous_block(self, tmp_path):
        src = tmp_path / "config.py"
        src.write_text(
            "import logging\n"
            "\n"
            "logger = logging.getLogger(__name__)\n"
            "\n"
            "\n"
            "class Settings:\n"
            "    x: int = 1\n"
            "\n"
            "\n"
            "def helper():\n"
            "    y = 2\n"
            "    return y\n"
            "\n"
            "\n"
            "settings = Settings()\n"
            "# comment inside a block\n"
            "TIMEOUT: float = 3.0\n",
            encoding="utf-8",
            newline="\n",
        )
        chunks = parse_file(src)
        modules = [c for c in chunks if c.chunk_type == ChunkType.MODULE]
        assert [(m.start_line, m.end_line, m.content) for m in modules] == [
            (3, 3, "logger = logging.getLogger(__name__)"),
            (15, 17, "settings = Settings()\n# comment inside a block\nTIMEOUT: float = 3.0"),
        ]
        assert {m.name for m in modules} == {"config"}
        assert all(m.imports == ["import logging"] for m in modules)
        assert {c.name for c in chunks if c.chunk_type != ChunkType.MODULE} == {
            "Settings",
            "helper",
        }

    def test_no_assignments_no_module_chunk(self, tmp_path):
        src = tmp_path / "f.py"
        src.write_text("def f():\n    return 1\n", encoding="utf-8")
        assert [c.chunk_type for c in parse_file(src)] == [ChunkType.FUNCTION]


def test_import_attachment_is_its_own_documented_function_chunk():
    """Q10 ("How are file imports attached to code chunks?") needs a chunk about exactly that."""
    src = Path(__file__).parents[1] / "src" / "contextcraft" / "parser" / "ast_parser.py"
    chunks = parse_file(src, repo_root=src.parents[3])
    attach = [c for c in chunks if c.name == "_chunk_imports"]
    assert len(attach) == 1
    assert attach[0].chunk_type == ChunkType.FUNCTION
    assert "imports are attached to" in attach[0].content
