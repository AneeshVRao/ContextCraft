"""scripts/release.py: tag routing, version checks and release notes for release.yml."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release", ROOT / "scripts" / "release.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release = _load()
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
CONFIG = (ROOT / "src" / "contextcraft" / "config.py").read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_parse_tag_accepts_final_and_rc() -> None:
    assert release.parse_tag("v0.5.0") == ("0.5.0", False)
    assert release.parse_tag("v0.4.2rc1") == ("0.4.2rc1", True)
    assert release.parse_tag("v10.20.30rc12") == ("10.20.30rc12", True)


@pytest.mark.parametrize("tag", ["v1.0", "v0.5.0a1", "v0.5.0.post1", "0.5.0", "v0.5.0-rc1"])
def test_parse_tag_rejects_other_forms(tag: str) -> None:
    with pytest.raises(ValueError, match=r"vX\.Y\.Z"):
        release.parse_tag(tag)


def test_check_version_names_the_mismatched_file() -> None:
    current = release.parse_tag("v" + _project_version())[0]
    release.check_version(current, PYPROJECT, CONFIG)  # the checkout agrees with itself
    _, config = release.with_version(PYPROJECT, CONFIG, "9.9.9")
    with pytest.raises(ValueError, match=r"config\.py"):
        release.check_version(current, PYPROJECT, config)
    with pytest.raises(ValueError, match=r"pyproject\.toml"):
        release.check_version("9.9.9", PYPROJECT, config)


def test_with_version_changes_only_the_version_lines() -> None:
    pyproject, config = release.with_version(PYPROJECT, CONFIG, "0.4.2rc1")
    changed = [
        (a, b)
        for old, new in ((PYPROJECT, pyproject), (CONFIG, config))
        for a, b in zip(old.splitlines(), new.splitlines(), strict=True)
        if a != b
    ]
    assert changed == [
        (f'version = "{_project_version()}"', 'version = "0.4.2rc1"'),
        (f'    app_version: str = "{_project_version()}"', '    app_version: str = "0.4.2rc1"'),
    ]


def test_notes_returns_the_section_body() -> None:
    body = release.notes(CHANGELOG, "0.4.1")
    assert body.startswith("### Fixed")
    assert "## [" not in body
    assert "Source distribution contents" in body


def test_notes_for_unreleased() -> None:
    assert release.notes("## [Unreleased]\n\n### Added\n- x\n\n## [0.1.0]\n- y\n", None) == (
        "### Added\n- x"
    )


def test_notes_missing_section_fails() -> None:
    with pytest.raises(ValueError, match=r"\[9.9.9\]"):
        release.notes(CHANGELOG, "9.9.9")
    with pytest.raises(ValueError, match="Unreleased"):
        release.notes("## [Unreleased]\n\n## [0.1.0]\n- y\n", None)


def test_prepare_rc_writes_version_and_notes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "src" / "contextcraft").mkdir(parents=True)
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copy(ROOT / "src/contextcraft/config.py", tmp_path / "src/contextcraft/config.py")
    (tmp_path / "CHANGELOG.md").write_text(
        "## [Unreleased]\n\n### Added\n- x\n\n## [0.1.0]\n", encoding="utf-8", newline="\n"
    )
    assert release.main(["prepare", "v9.9.9rc1"], root=tmp_path) == 0
    assert capsys.readouterr().out.split() == ["version=9.9.9rc1", "prerelease=true"]
    assert 'version = "9.9.9rc1"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == "### Added\n- x\n"


def test_prepare_final_refuses_a_version_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("pyproject.toml", "CHANGELOG.md"):
        shutil.copy(ROOT / name, tmp_path / name)
    (tmp_path / "src" / "contextcraft").mkdir(parents=True)
    shutil.copy(ROOT / "src/contextcraft/config.py", tmp_path / "src/contextcraft/config.py")
    assert release.main(["prepare", "v9.9.9"], root=tmp_path) == 1
    assert "pyproject.toml" in capsys.readouterr().err
    assert not (tmp_path / "notes.md").exists()


def _project_version() -> str:
    line = next(x for x in PYPROJECT.splitlines() if x.startswith("version = "))
    return line.split('"')[1]


def test_prepare_rc_fails_if_a_version_line_was_not_rewritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """If a version line changes format, the rc must not quietly build the old version."""
    (tmp_path / "src" / "contextcraft").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        PYPROJECT.replace('version = "', 'version="', 1), encoding="utf-8", newline="\n"
    )
    shutil.copy(ROOT / "src/contextcraft/config.py", tmp_path / "src/contextcraft/config.py")
    shutil.copy(ROOT / "CHANGELOG.md", tmp_path / "CHANGELOG.md")
    assert release.main(["prepare", "v9.9.9rc1"], root=tmp_path) == 1
    assert "pyproject.toml" in capsys.readouterr().err
