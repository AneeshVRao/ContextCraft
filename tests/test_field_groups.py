"""Field-heavy Python classes (like ``Settings``) are split into one chunk per field group."""

from __future__ import annotations

from pathlib import Path

from contextcraft.graph.resolver import build_chunk_registry, resolve_all, resolve_inheritance
from contextcraft.models import ChunkType, CodeChunk
from contextcraft.parser.ast_parser import parse_file

CONFIG = Path(__file__).parents[1] / "src" / "contextcraft" / "config.py"

SETTINGS = '''\
class Settings(Base):
    """Config."""

    name: str = "x"
    version: str = "1"

    # --- Database ---
    db_url: str = "pg"
    db_pool: int = 2
    # inline note stays with its group
    db_timeout: int = 3

    # --- Indexing ---
    max_chunk_tokens: int = 800
    ignore: list[str] = []

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    def check(self) -> None:
        pass
'''


def _parse(tmp_path: Path, name: str, text: str) -> list[CodeChunk]:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="\n")
    return parse_file(path, repo_root=tmp_path)


def _classes(chunks: list[CodeChunk]) -> list[CodeChunk]:
    return [c for c in chunks if c.chunk_type == ChunkType.CLASS]


def test_field_groups_split_at_comments_after_a_blank_line(tmp_path: Path) -> None:
    chunks = _parse(tmp_path, "config.py", SETTINGS)
    classes = _classes(chunks)
    assert [(c.name, c.parent_name, c.start_line, c.end_line) for c in classes] == [
        ("Settings", None, 1, 5),
        ("db_url", "Settings", 7, 11),
        ("max_chunk_tokens", "Settings", 13, 15),
        ("api_host", "Settings", 17, 19),
    ]
    assert "# inline note stays with its group" in classes[1].content
    assert classes[2].content.startswith("    # --- Indexing ---")
    # Methods are still their own chunks.
    assert [(c.name, c.parent_name) for c in chunks if c.chunk_type == ChunkType.FUNCTION] == [
        ("check", "Settings")
    ]


def test_small_or_method_heavy_classes_stay_whole(tmp_path: Path) -> None:
    few = "class A:\n    x: int = 1\n\n    # --- B ---\n    y: int = 2\n    z: int = 3\n"
    fields = "".join(f"    f{i}: int = {i}\n\n    # --- g{i} ---\n" for i in range(9))
    methods = "".join(f"    def m{i}(self) -> None:\n        pass\n\n" for i in range(10))
    for text in (few, f"class B:\n{fields}{methods}"):
        classes = _classes(_parse(tmp_path, "m.py", text))
        assert len(classes) == 1 and classes[0].parent_name is None


def test_config_settings_has_a_small_chunk_for_max_chunk_tokens() -> None:
    chunks = parse_file(CONFIG, repo_root=CONFIG.parents[2])
    holder = [c for c in chunks if "max_chunk_tokens: int = 800" in c.content]
    assert len(holder) == 1
    chunk = holder[0]
    assert chunk.end_line - chunk.start_line < 20
    assert "database_url" not in chunk.content
    headers = [c for c in _classes(chunks) if c.name == "Settings" and c.parent_name is None]
    assert len(headers) == 1 and headers[0].content.startswith("class Settings(BaseSettings):")


def test_imports_and_inheritance_target_only_the_class_header(tmp_path: Path) -> None:
    chunks = _parse(tmp_path, "config.py", SETTINGS) + _parse(
        tmp_path,
        "app.py",
        "from config import Settings\n\n\ndef make():\n    return Settings()\n\n\n"
        "class Child(Settings):\n    pass\n",
    )
    by_id = {c.id: c for c in chunks}
    edges = resolve_all(chunks, build_chunk_registry(chunks))
    targets = {
        (by_id[e.source_chunk_id].name, e.edge_type, by_id[e.target_chunk_id].name)
        for e in edges
        if by_id[e.target_chunk_id].file_path == "config.py"
    }
    assert targets == {
        ("make", "imports", "Settings"),
        ("Child", "imports", "Settings"),
        ("Child", "inherits", "Settings"),
    }
    header = next(c for c in chunks if c.name == "Settings" and c.parent_name is None)
    assert all(
        e.target_chunk_id == header.id
        for e in edges
        if by_id[e.target_chunk_id].file_path == "config.py"
    )


def test_same_line_comment_at_the_end_of_a_group_is_kept(tmp_path: Path) -> None:
    text = SETTINGS.replace("db_timeout: int = 3", "db_timeout: int = 3  # seconds, keep low")
    groups = [c for c in _classes(_parse(tmp_path, "config.py", text)) if c.parent_name]
    assert groups[0].content.rstrip().endswith("db_timeout: int = 3  # seconds, keep low")


def test_field_group_chunks_keep_their_first_line_indentation(tmp_path: Path) -> None:
    classes = _classes(_parse(tmp_path, "config.py", SETTINGS))
    assert classes[0].content.startswith("class Settings(Base):")
    for group in classes[1:]:
        assert group.content.startswith("    ")
        assert all(line.startswith("    ") for line in group.content.splitlines())


def test_field_group_names_are_not_inheritance_targets(tmp_path: Path) -> None:
    chunks = _parse(tmp_path, "config.py", SETTINGS)
    child = _parse(
        tmp_path, "child.py", "class A(api_host):\n    pass\n\n\nclass B(Settings):\n    pass\n"
    )
    everything = chunks + child
    registry = build_chunk_registry(everything)
    header = next(c for c in chunks if c.name == "Settings")
    targets = {
        e.target_chunk_id for c in child for e in resolve_inheritance(c, registry, everything)
    }
    assert targets == {header.id}
