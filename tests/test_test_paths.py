"""Which paths count as test files (down-weighted in hybrid search)."""

from __future__ import annotations

import pytest

from contextcraft.models import ChunkType, CodeChunk, Language, is_test_path


@pytest.mark.parametrize(
    "path",
    [
        "tests/a.py",
        "pkg/test/a.py",
        "test_x.py",
        "src/test_x.py",
        "src/x_test.py",
        "pkg/x_test.go",
        "web/a.test.ts",
        "web/a.spec.tsx",
        "web/__tests__/a.js",
        "conftest.py",
        "tests\\a.py",
        "Tests/A.py",
        "src/Test_X.py",
        "web/A.Test.ts",
        "pkg/testdata/x.go",
        "web/a.test.mjs",
        "web/a.spec.cjs",
        "web/a.spec.mts",
    ],
)
def test_test_paths(path: str) -> None:
    assert is_test_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "src/contest.py",
        "src/testing.py",
        "latest_tool.py",
        "web/attest.ts",
        "src/a.py",
        "src/Contest.py",
        "web/latest.mjs",
        "testdata_helper.py",
    ],
)
def test_source_paths(path: str) -> None:
    assert not is_test_path(path)


def test_chunk_is_tagged_from_its_path() -> None:
    def chunk(path: str) -> CodeChunk:
        return CodeChunk(
            file_path=path,
            chunk_type=ChunkType.FUNCTION,
            name="f",
            content="def f(): ...",
            start_line=1,
            end_line=1,
            language=Language.PYTHON,
        )

    assert chunk("tests/test_a.py").is_test
    assert not chunk("src/a.py").is_test
