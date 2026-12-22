"""scripts/check_sdist.py refuses a package with files that must not be published."""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "check_sdist.py"
GOOD = ["src/contextcraft/cli.py", "tests/test_a.py", "LICENSE", "README.md", ".env.example"]


def _check(tmp_path: Path, names: list[str]) -> subprocess.CompletedProcess[str]:
    empty = tmp_path / "empty"
    empty.write_text("", encoding="utf-8")
    sdist = tmp_path / "x-1.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as tar:
        for name in names:
            tar.add(empty, f"x-1.0/{name}")
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(sdist)], capture_output=True, text=True, check=False
    )


def test_a_normal_package_passes(tmp_path: Path) -> None:
    result = _check(tmp_path, GOOD)
    assert (result.returncode, result.stderr) == (0, "")


@pytest.mark.parametrize(
    "name",
    [
        "notes.md",
        ".env",
        "src/.env",
        "src/contextcraft/.env.local",
        "tests/.env/keys",
        "src/.env.example",
    ],
)
def test_an_unexpected_or_env_file_is_refused(tmp_path: Path, name: str) -> None:
    result = _check(tmp_path, [*GOOD, name])
    assert result.returncode == 1
    assert name.split("/")[0] in result.stderr or name in result.stderr
