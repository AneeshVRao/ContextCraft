"""CI must test every Python version pyproject claims (3.11 and 3.12)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_CI = (Path(__file__).parent.parent / ".github" / "workflows" / "ci.yml").read_text(
    encoding="utf-8"
)


def test_every_job_runs_the_python_matrix() -> None:
    jobs = re.split(r"\n  (?=\w[\w-]*:\n)", _CI.split("\njobs:\n", 1)[1])
    assert len(jobs) == 4  # lint, typecheck, test, package
    for job in jobs:
        assert 'python-version: ["3.11", "3.12"]' in job, job.split(":", 1)[0]
        assert "python-version: ${{ matrix.python-version }}" in job


def _workflow() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(_CI)
    return data


def test_ci_is_reusable() -> None:
    triggers = _workflow()[True]  # PyYAML reads the `on:` key as True
    assert "workflow_call" in triggers  # release.yml runs the same checks before publishing
    assert triggers["push"]["branches"] == ["main", "next"]
    assert triggers["pull_request"]["branches"] == ["main", "next"]


def test_tests_report_coverage() -> None:
    steps = _workflow()["jobs"]["test"]["steps"]
    runs = [s.get("run", "") for s in steps]
    pytest_at = next(i for i, r in enumerate(runs) if r.startswith("pytest"))
    assert "--cov=contextcraft --cov-report=term-missing" in runs[pytest_at]
    summary = steps[pytest_at + 1]
    assert summary.get("if") == "always()"
    assert "coverage report --format=total" in summary["run"]
    assert "$GITHUB_STEP_SUMMARY" in summary["run"]
