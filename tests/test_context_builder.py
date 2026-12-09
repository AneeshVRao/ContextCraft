"""Surrounding lines must come from each chunk's own repository."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from contextcraft.models import ChunkType, CodeChunk, Language, SearchResult
from contextcraft.search.context_builder import build_context


def _repo_with_file(root: Path, body: str) -> Path:
    root.mkdir()
    (root / "a.py").write_text(f"def f():\n    return {body}\n", encoding="utf-8")
    return root


def test_each_chunk_reads_its_own_repo(tmp_path: Path) -> None:
    repo_a = _repo_with_file(tmp_path / "a", "'from A'")
    repo_b = _repo_with_file(tmp_path / "b", "'from B'")
    id_a, id_b = uuid4(), uuid4()
    results = [
        SearchResult(
            chunk=CodeChunk(
                repo_id=rid,
                file_path="a.py",
                chunk_type=ChunkType.FUNCTION,
                name="f",
                content="stale",
                start_line=1,
                end_line=2,
                language=Language.PYTHON,
            ),
            score=1.0,
            rank=i,
        )
        for i, rid in enumerate((id_a, id_b))
    ]
    context = build_context(results, repo_paths={id_a: str(repo_a), id_b: str(repo_b)})
    assert "'from A'" in context
    assert "'from B'" in context
