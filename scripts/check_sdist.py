"""Fail if an sdist holds a .env file or anything outside the allowlist (after `python -m build`).

Usage: python scripts/check_sdist.py dist/contextcraft_py-X.Y.Z.tar.gz
Keep ALLOWED in step with [tool.hatch.build.targets.sdist] only-include in pyproject.toml.
"""

from __future__ import annotations

import sys
import tarfile

# only-include, plus what hatchling always adds (pyproject, .gitignore, readme, license, PKG-INFO)
ALLOWED = {
    "src",
    "tests",
    "CHANGELOG.md",
    "BENCHMARK.md",
    ".env.example",
    "LICENSE",
    "README.md",
    "pyproject.toml",
    ".gitignore",
    "PKG-INFO",
}

for path in sys.argv[1:]:
    with tarfile.open(path) as sdist:
        names = sdist.getnames()
    top = {name.split("/")[1] for name in names if name.count("/") >= 1}
    # .env.example is the only one meant to be published, and only at the top.
    env = [n for n in names if "/.env" in n.lower() and n.split("/", 1)[1] != ".env.example"]
    extra, missing = top - ALLOWED, {"src", "LICENSE", "README.md"} - top
    if extra or missing:
        sys.exit(f"{path}: unexpected {sorted(extra)}, missing {sorted(missing)}")
    if env:
        sys.exit(f"{path}: must not be published: {env}")
    print(f"{path}: OK ({len(top)} top-level entries)")
