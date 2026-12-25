"""Lists have to look the same on the documentation site as on GitHub.

Python-Markdown, which renders the site, starts a list only after a blank line and nests
only what is indented by four spaces. GitHub is more lenient, so such a list looks right
there and turns into running text, or loses its levels, on the site.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RENDERED = [
    *(ROOT / name for name in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md")),
    *sorted((ROOT / "docs").rglob("*.md")),
]
_ITEM = re.compile(r"(?:[-*+]|\d+\.) ")


def list_problems(markdown: str) -> list[str]:
    problems = []
    fenced = False
    block: list[str] = []  # the lines since the last blank line
    for number, line in enumerate(markdown.splitlines(), start=1):
        text = line.lstrip()
        indent = len(line) - len(text)
        if not fenced and text:
            if _ITEM.match(text) and block and not _ITEM.match(block[0].lstrip()):
                problems.append(f"line {number}: a list needs a blank line before it")
                block = []
            if indent % 4 and (_ITEM.match(text) or not block):
                problems.append(f"line {number}: indent it by 4 spaces per level")
        if text.startswith("```"):
            fenced = not fenced
        if not text or text.startswith("#"):
            block = []
        else:
            block.append(line)
    return problems


@pytest.mark.parametrize(
    ("markdown", "problem"),
    [
        ("Before:\n- a\n- b", "line 2: a list needs a blank line before it"),
        ("- a\n  - b", "line 2: indent it by 4 spaces per level"),
        ("1. a\n\n   ```\n   - code\n   ```", "line 3: indent it by 4 spaces per level"),
        ("Before:\n\n- a\n  more\n    - b\n      more\n- c\n\n    more", None),
        ("### Fixed\n- a", None),
        ("```\nx:\n- a\n```", None),
    ],
)
def test_the_check_itself(markdown, problem):
    assert list_problems(markdown) == ([problem] if problem else [])


@pytest.mark.parametrize("path", RENDERED, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_lists_render_on_the_documentation_site(path):
    assert list_problems(path.read_text(encoding="utf-8")) == []
