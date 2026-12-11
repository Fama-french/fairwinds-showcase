"""Which source files reviewers may read (CEO decision, 2026-12-11).

Readable: the demo, the tests, the specs, the engine's models and ranking (src/routefinder/search/), and the
project's process files. Everything else (price model, data collectors and sources, fares and schedule logic,
business docs and decisions) is locked: Fairwinds is meant to become a company, and that is its know-how.
Locked files are never exported. Only folder totals are shown (file names can give the know-how away too), and
the commit history shows each commit's date, size and areas, with its message only if it touches nothing locked.
"""

from __future__ import annotations

import re

OPEN = re.compile(
    r"^(README\.md|HISTORY\.md|LOCKED\.md|pyproject\.toml|AGENTS\.md|CLAUDE\.md|CONTEXT\.md"
    r"|demo/|tests/|specs/|_templates/|_tools/"
    r"|src/routefinder/(__init__\.py|CONTEXT\.md|models\.py|search/))"
)
# inside the open folders, still locked: the one-page data-flow map and the evaluation harness (it names
# private reference data and how prices are checked)
EXCEPT = re.compile(r"^CONTEXT\.md$|eval_trips|eval_prices|test_eval_")
MANIFEST = "_locked.json"

AREAS = [  # (path prefix, area name), first match wins: for the commit history
    ("price-engine/", "price model"), ("tools/price", "price model"), ("tools/live", "price model"),
    ("tools/cloud", "price model"), ("tools/", "data collectors"), ("scripts/", "data collectors"),
    ("src/routefinder/search/", "engine ranking"), ("src/routefinder/", "engine data layer"),
    ("demo/", "demo"), ("tests/", "tests"), ("specs/", "specs"),
    ("ceo/", "decisions & docs"), ("_shared/", "decisions & docs"), ("docs/", "decisions & docs"),
    ("data/", "data tables"),
]


def is_open(path: str) -> bool:
    return bool(OPEN.match(path)) and not EXCEPT.search(path)


def group(path: str) -> str:
    """The folder a locked file is counted under (src/routefinder/<module>, else its top-level folder)."""
    parts = path.split("/")
    if parts[0] == "src" and len(parts) > 3:
        return "/".join(parts[:3])
    if parts[0] == "src":
        return "src/routefinder"
    return parts[0] if len(parts) > 1 else "overview"


def area(path: str) -> str:
    return next((name for prefix, name in AREAS if path.startswith(prefix)), "project files")
