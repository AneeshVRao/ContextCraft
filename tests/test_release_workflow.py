"""release.yml: tag-triggered publishing must test first, route rc tags to TestPyPI, and
publish final tags only from a commit on main."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_PATH = Path(__file__).parents[1] / ".github" / "workflows" / "release.yml"


def _workflow() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(_PATH.read_text(encoding="utf-8"))
    return data


def _jobs() -> dict[str, Any]:
    jobs: dict[str, Any] = _workflow()["jobs"]
    return jobs


def _runs(job: str) -> str:
    return "\n".join(s.get("run", "") for s in _jobs()[job]["steps"])


def test_runs_on_version_tags_only() -> None:
    assert _workflow()[True] == {"push": {"tags": ["v*"]}}  # PyYAML reads `on:` as True
    assert _workflow()["permissions"] == {"contents": "read"}


def test_tests_run_before_build() -> None:
    assert _jobs()["test"]["uses"] == "./.github/workflows/ci.yml"
    assert _jobs()["build"]["needs"] == "test"


def test_final_tags_must_be_on_main() -> None:
    build = _jobs()["build"]
    assert build["steps"][0]["with"]["fetch-depth"] == 0  # history, to test ancestry
    runs = _runs("build")
    assert 'python scripts/release.py prepare "$GITHUB_REF_NAME"' in runs
    assert 'git merge-base --is-ancestor "$GITHUB_SHA" origin/main' in runs
    main_check = next(s for s in build["steps"] if "merge-base" in s.get("run", ""))
    assert main_check["if"] == "steps.prepare.outputs.prerelease == 'false'"
    assert _jobs()["publish"]["needs"] == "build"


def test_build_checks_the_distribution() -> None:
    runs = _runs("build")
    for command in ("python -m build", "twine check dist/*", "scripts/check_sdist.py"):
        assert command in runs


def test_publish_routes_by_prerelease() -> None:
    publish = _jobs()["publish"]
    assert publish["environment"] == (
        "${{ needs.build.outputs.prerelease == 'true' && 'testpypi' || 'pypi' }}"
    )
    uploads = [s for s in publish["steps"] if "gh-action-pypi-publish" in s.get("uses", "")]
    # Pinned to a commit: this job holds the OIDC token that can publish.
    assert {s["uses"] for s in uploads} == {
        "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
    }
    by_if = {s["if"]: s.get("with", {}) for s in uploads}
    assert by_if == {
        "needs.build.outputs.prerelease == 'true'": {
            "repository-url": "https://test.pypi.org/legacy/"
        },
        "needs.build.outputs.prerelease == 'false'": {},
    }


def test_only_publish_has_id_token() -> None:
    with_token = [n for n, j in _jobs().items() if j.get("permissions", {}).get("id-token")]
    assert with_token == ["publish"]
    assert _jobs()["publish"]["permissions"] == {"id-token": "write"}


def test_release_notes_come_from_the_changelog_script() -> None:
    release = _jobs()["release"]
    assert release["needs"] == ["build", "publish"]
    assert release["permissions"] == {"contents": "write"}
    runs = _runs("release")
    assert "gh release create" in runs
    assert "--notes-file notes.md" in runs
    assert "--prerelease" in runs
