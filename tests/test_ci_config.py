"""CI must test every Python version pyproject claims (3.11 and 3.12)."""

from __future__ import annotations

import re
from pathlib import Path

_CI = (Path(__file__).parent.parent / ".github" / "workflows" / "ci.yml").read_text(
    encoding="utf-8"
)


def test_every_job_runs_the_python_matrix() -> None:
    jobs = re.split(r"\n  (?=\w[\w-]*:\n)", _CI.split("\njobs:\n", 1)[1])
    assert len(jobs) == 4  # lint, typecheck, test, package
    for job in jobs:
        assert 'python-version: ["3.11", "3.12"]' in job, job.split(":", 1)[0]
        assert "python-version: ${{ matrix.python-version }}" in job
