"""Documentation must not drift from the code: commands, routes, settings, modules and warnings.

Its links have to work on GitHub too, where nothing builds the pages first.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from llm_judge.cli import build_parser
from llm_judge.config import Settings

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (ROOT / "docs/project/api-reference.md").read_text(encoding="utf-8")


def _commands() -> list[str]:
    parser = build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    seen: set[int] = set()
    names = []
    for name, sub in action.choices.items():
        if id(sub) not in seen:  # skip aliases
            seen.add(id(sub))
            names.append(name)
    return names


@pytest.mark.parametrize("command", _commands())
def test_every_cli_command_is_documented(command):
    assert f"`llm-judge {command}`" in REFERENCE


def test_every_rest_route_is_documented():
    pytest.importorskip("fastapi")
    from llm_judge.api import create_app

    spec = create_app(Settings(_env_file=None, provider="mock", db_path=":memory:")).openapi()
    for path, operations in spec["paths"].items():
        for method in operations:
            row = re.compile(rf"\|\s*{method.upper()}\s*\|\s*`{re.escape(path)}`\s*\|")
            assert row.search(REFERENCE), f"{method.upper()} {path} is not in api-reference.md"


@pytest.mark.parametrize(
    "name",
    [
        "README.md",
        "CHANGELOG.md",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "SECURITY.md",
        "docs/project/api-reference.md",
        "docs/project/architecture.md",
        "docs/project/benchmarks.md",
        "docs/project/deployment.md",
        "docs/project/roadmap.md",
    ],
)
def test_project_documents_exist(name):
    assert (ROOT / name).stat().st_size > 200


PACKAGE = ROOT / "src/llm_judge"


def _modules(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.glob("*.py") if path.name != "__init__.py")


def test_every_module_is_on_the_architecture_page():
    page = (ROOT / "docs/project/architecture.md").read_text(encoding="utf-8")
    tree = page.split("```text\nsrc/llm_judge/", 1)[1].split("```", 1)[0]
    missing = [name for name in _modules(PACKAGE) if f"`{name}`" not in page]
    assert not missing, f"modules without a layer: {missing}"
    names = _modules(PACKAGE) + _modules(PACKAGE / "providers")
    assert not [name for name in names if f"─ {name} " not in tree]


def test_every_warning_is_explained():
    source = "".join(path.read_text(encoding="utf-8") for path in PACKAGE.rglob("*.py"))
    codes = set(re.findall(r'EvaluationWarning\(\s*code="([a-z_]+)"', source))
    assert "position_inconsistent" in codes  # the pattern still finds them
    page = (ROOT / "docs/guide/safeguards.md").read_text(encoding="utf-8")
    missing = sorted(code for code in codes if f"| `{code}` |" not in page)
    assert not missing, f"warnings without a row in safeguards.md: {missing}"


def _shown(default: object) -> str | None:
    """How the configuration page writes a default, or None when it describes it in words."""
    if default in (None, ""):
        return None
    if isinstance(default, bool):
        return str(default).lower()
    return f"{default:g}" if isinstance(default, float) and default >= 10 else str(default)


@pytest.mark.parametrize("field", Settings.model_fields.values(), ids=lambda f: str(f.alias))
def test_every_setting_is_documented_with_its_default(field):
    name = str(field.validation_alias or field.alias)
    page = (ROOT / "docs/guide/configuration.md").read_text(encoding="utf-8")
    row = re.search(rf"^\| `{name}` \| (.+?) \| ", page, re.MULTILINE)
    assert row, f"{name} is not in configuration.md"
    shown = _shown(field.default)
    if shown is None:
        assert row[1].startswith(("—", "*(")), f"{name} has no default, but the page says {row[1]}"
    else:
        assert row[1].startswith(f"`{shown}`"), f"{name}: {shown} in the code, {row[1]} on the page"
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(rf"^#? ?{name}=", example, re.MULTILINE), f"{name} is not in .env.example"


DOCUMENTS = [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]
_LINK = re.compile(r"\]\(([^)\s]+)\)")


def _anchors(path: Path) -> set[str]:
    """The anchors that GitHub gives the headings of a Markdown file."""
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    headings = re.findall(r"^#+ (.+?)\s*$", text, re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_links_between_documents_work(path):
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    broken = []
    for target in _LINK.findall(text):
        if re.match(r"[a-z]+:", target):
            continue
        name, _, anchor = target.partition("#")
        file = (path.parent / name).resolve() if name else path
        if not file.exists() or (anchor and anchor not in _anchors(file)):
            broken.append(target)
    assert not broken, f"broken links in {path.name}: {broken}"
