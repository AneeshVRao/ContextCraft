"""Release helper for .github/workflows/release.yml.

    python scripts/release.py prepare TAG >> "$GITHUB_OUTPUT"

checks the tag (``vX.Y.Z`` → PyPI, ``vX.Y.ZrcN`` → TestPyPI), checks that a final tag
matches the version in pyproject.toml and config.py (an rc tag's version is written into
both instead, in the runner only), writes notes.md from that version's CHANGELOG section
(``[Unreleased]`` for an rc), and prints ``version=`` and ``prerelease=`` lines.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("src/contextcraft/config.py")
_PYPROJECT_VERSION = re.compile(r'^version = "[^"]*"$', re.MULTILINE)
_CONFIG_VERSION = re.compile(r'^    app_version: str = "[^"]*"$', re.MULTILINE)


def parse_tag(tag: str) -> tuple[str, bool]:
    """``"v0.5.0"`` → ``("0.5.0", False)``; ``"v0.4.2rc1"`` → ``("0.4.2rc1", True)``."""
    match = re.fullmatch(r"v(\d+\.\d+\.\d+)(rc\d+)?", tag)
    if not match:
        raise ValueError(f"tag {tag!r} is neither vX.Y.Z (PyPI) nor vX.Y.ZrcN (TestPyPI)")
    return match[1] + (match[2] or ""), match[2] is not None


def check_version(version: str, pyproject: str, config: str) -> None:
    """Fail unless pyproject.toml and config.py both carry *version*."""
    for name, text, pattern, line in (
        ("pyproject.toml", pyproject, _PYPROJECT_VERSION, f'version = "{version}"'),
        ("config.py", config, _CONFIG_VERSION, f'    app_version: str = "{version}"'),
    ):
        found = pattern.search(text)
        if not found or found[0] != line:
            raise ValueError(f"tag says {version}, {name} has {found[0] if found else 'none'}")


def with_version(pyproject: str, config: str, version: str) -> tuple[str, str]:
    """Return both files with their version lines set to *version*."""
    return (
        _PYPROJECT_VERSION.sub(f'version = "{version}"', pyproject, count=1),
        _CONFIG_VERSION.sub(f'    app_version: str = "{version}"', config, count=1),
    )


def notes(changelog: str, version: str | None) -> str:
    """The CHANGELOG section of *version* (``[Unreleased]`` when None), without its heading."""
    name = version or "Unreleased"
    match = re.search(
        rf"^## \[{re.escape(name)}\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.MULTILINE | re.DOTALL
    )
    body = match[1].strip() if match else ""
    if not body:
        raise ValueError(f"CHANGELOG.md has no entries under ## [{name}]")
    return body


def main(argv: list[str], root: Path = REPO_ROOT) -> int:
    if len(argv) != 2 or argv[0] != "prepare":
        print("usage: release.py prepare TAG", file=sys.stderr)
        return 2
    pyproject_path, config_path = root / "pyproject.toml", root / CONFIG
    try:
        version, prerelease = parse_tag(argv[1])
        pyproject = pyproject_path.read_text(encoding="utf-8")
        config = config_path.read_text(encoding="utf-8")
        if prerelease:
            pyproject, config = with_version(pyproject, config, version)
        # For an rc this proves the rewrite took: a version line in another format would
        # otherwise build and upload the old version under the rc's name.
        check_version(version, pyproject, config)
        body = notes(
            (root / "CHANGELOG.md").read_text(encoding="utf-8"), None if prerelease else version
        )
    except ValueError as exc:
        print(f"release: {exc}", file=sys.stderr)
        return 1
    if prerelease:
        pyproject_path.write_text(pyproject, encoding="utf-8", newline="\n")
        config_path.write_text(config, encoding="utf-8", newline="\n")
    (root / "notes.md").write_text(body + "\n", encoding="utf-8", newline="\n")
    print(f"version={version}\nprerelease={str(prerelease).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
