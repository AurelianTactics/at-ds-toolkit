"""The grants handover: the page for the tech team and the SQL script it sends.

The pipeline index lists the page, the jobs, register and proving-job pages
point to it, and every link of the page leads to a file. The page's list of
what the role must never be given is the script's. The script is read as
text, never run: each name is set once at the top, every name it uses is set
there, it grants nothing on all or future objects, and it creates nothing but
the role.
"""

import re
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).parent.parent
PIPELINE_DIR = REPO_DIR / "docs" / "pipeline"
GRANTS_PAGE = PIPELINE_DIR / "grants.md"
SCRIPT = REPO_DIR / "scripts" / "snowflake_role_grants.sql"

MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")
SET_LINE = re.compile(r"^SET\s+(\w+)\s*=\s*(.+?);", re.MULTILINE)
NAME_LITERAL = re.compile(r"'([A-Z0-9_.]+)'")
VARIABLE = re.compile(r"\$(\w+)")
NEVER_HEADING = "-- Never grant this role:"
NEVER_ITEM = "--   - "


def relative_links(page: Path) -> list[str]:
    """The page's links to other files, as written, without any ``#`` part, leaving out links to the web and within the page."""
    links = MARKDOWN_LINK.findall(page.read_text(encoding="utf-8"))
    return [link.split("#")[0] for link in links if not link.startswith(("http:", "https:", "mailto:", "#"))]


def script_statements() -> str:
    """The script with its comments taken out: only the statements a worksheet runs."""
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    return "\n".join(line.split("--")[0] for line in lines)


def never_list_of_the_script() -> list[str]:
    """The items of the script's closing list of what the role must never be given, as written after the dash."""
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    start = lines.index(NEVER_HEADING) + 1
    return [line.removeprefix(NEVER_ITEM) for line in lines[start:] if line.startswith(NEVER_ITEM)]


def test_the_pipeline_index_lists_the_page():
    assert "grants.md" in relative_links(PIPELINE_DIR / "index.md"), "the pipeline index does not list the page"


def test_the_pages_links_lead_to_files():
    broken = [link for link in relative_links(GRANTS_PAGE) if not (GRANTS_PAGE.parent / link).exists()]

    assert broken == [], "the page links to files that do not exist"


@pytest.mark.parametrize("page", ["jobs.md", "register.md", "proving-job.md"])
def test_the_page_points_to_the_grants_page(page):
    assert "grants.md" in relative_links(PIPELINE_DIR / page), f"{page} does not point to the grants page"


def test_the_page_lists_what_the_role_must_never_be_given_as_the_script_does():
    page_lines = GRANTS_PAGE.read_text(encoding="utf-8").splitlines()
    never_list = never_list_of_the_script()

    assert len(never_list) == 7, "the script's list of what the role must never be given was not found"
    assert [item for item in never_list if f"- {item}" not in page_lines] == [], (
        "the page leaves out an item of the script's list of what the role must never be given"
    )


def test_the_script_sets_each_name_once():
    names = [NAME_LITERAL.findall(value) for _, value in SET_LINE.findall(SCRIPT.read_text(encoding="utf-8"))]
    parts = [part for literals in names for literal in literals for part in literal.split(".") if part]

    assert len(parts) >= 7, "the script's names were not found"
    assert sorted({part for part in parts if parts.count(part) > 1}) == [], "a name is set more than once"


def test_every_name_the_script_uses_is_set_at_the_top():
    statements = script_statements()
    set_variables = [variable for variable, _ in SET_LINE.findall(statements)]
    used = set(VARIABLE.findall(statements))

    assert sorted(used - set(set_variables)) == [], "the script uses a name it does not set"
    assert len(set_variables) == len(set(set_variables)), "the script sets a name twice"


def test_the_script_grants_nothing_on_all_or_future_objects():
    statements = script_statements().upper()

    assert re.search(r"\bON\s+(ALL|FUTURE)\b", statements) is None


def test_the_script_creates_nothing_but_the_role():
    creates = re.findall(r"^\s*CREATE\s+(?!ROLE\b)\w+", script_statements(), re.IGNORECASE | re.MULTILINE)

    assert creates == []
