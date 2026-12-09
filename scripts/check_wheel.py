"""Check that a built wheel contains the package data the app needs at run time.

  python scripts/check_wheel.py dist
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

REQUIRED = [
    "msm/__init__.py",
    "msm/cli.py",
    "msm/analysis/models/drum_mlp.json",  # learned drum classifier
    "msm/server/static/index.html",  # web UI
    "msm/server/static/app.js",
    "msm/server/static/style.css",
    "msm/server/static/player.js",  # MIDI player (also copied into the project page)
    "msm/server/static/editor.js",  # score editor
    "msm/server/static/compose.js",  # AI composition
    "msm/compose/composer.py",  # AI composition
]
FORBIDDEN_PARTS = ("tests/", "bench/", "pages/", "scripts/", ".github/")


def check(dist: Path) -> list[str]:
    wheels = sorted(dist.glob("*.whl"))
    if len(wheels) != 1:
        return [f"expected one wheel in {dist}, found {len(wheels)}"]
    names = set(zipfile.ZipFile(wheels[0]).namelist())
    problems = [f"missing: {n}" for n in REQUIRED if n not in names]
    problems += [f"should not be packaged: {n}" for n in sorted(names) if n.startswith(FORBIDDEN_PARTS)]
    entry_points = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
    if not entry_points or "msm = msm.cli:main" not in zipfile.ZipFile(wheels[0]).read(entry_points[0]).decode():
        problems.append("console script 'msm' is not declared")
    return problems


def main(argv: list[str]) -> int:
    dist = Path(argv[0] if argv else "dist")
    problems = check(dist)
    for p in problems:
        print(f"error: {p}")
    if not problems:
        print(f"ok: {next(dist.glob('*.whl')).name}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
