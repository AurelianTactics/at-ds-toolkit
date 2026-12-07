"""The EDA docs cover every public EDA function, and their links lead somewhere.

The docs pages are read as text and never rendered; no link is opened over
the network. They are compared with the public functions of the pandas
package, whose ``__all__`` matches the polars package's (a parity test).

A set of pages is a directory beside the EDA index, such as ``functions``
(the function catalogue): an ``index`` page that lists every public function,
and one topic page per topic module. On a topic page, an entry starts at a
second-level heading that is the function's name in backticks and nothing
else, such as ``## `screen_pii```, and runs to the next second-level heading.
"""

import re
from pathlib import Path

import pytest

from at_ds_toolkit.eda import pandas_eda

DOCS_DIR = Path(__file__).parent.parent / "docs"
EDA_DOCS_DIR = DOCS_DIR / "eda"

# The topic modules, in the notebooks' order.
TOPIC_MODULES = [
    "pii",
    "overview",
    "missing",
    "summaries",
    "correlations",
    "distributions",
    "dates",
    "target",
    "text",
]

# The sets of pages that hold one entry per public function.
PAGE_SETS = ["functions"]

ENTRY_HEADING = re.compile(r"^## `(\w+)`$")
INDEX_LINE = re.compile(r"^- \[`(\w+)`\]\(([^)\s]+)\)")
MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")

# The pages whose links are checked: the documentation index and every EDA docs page.
LINKED_PAGES = [DOCS_DIR / "index.md", *sorted(EDA_DOCS_DIR.rglob("*.md"))]


def topic_module(function_name: str) -> str:
    """The topic module the public function is defined in, such as ``"pii"``."""
    return getattr(pandas_eda, function_name).__module__.rsplit(".", 1)[-1]


def page_lines(page: Path) -> list[str]:
    """The page's lines, without the lines of its fenced code blocks."""
    lines = []
    in_code_block = False
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code_block = not in_code_block
        elif not in_code_block:
            lines.append(line)
    return lines


def entry_names(page: Path) -> list[str]:
    """The function names of the page's entry headings, in page order, repeats kept."""
    return [match.group(1) for line in page_lines(page) if (match := ENTRY_HEADING.match(line))]


def index_links(index_page: Path) -> list[tuple[str, str]]:
    """The (function name, link) of each function line of an index page, in page order, repeats kept.

    A function line is a list item that starts with the function's name in
    backticks as a link, such as ``- [`screen_pii`](pii.md#screen_pii): ...``.
    """
    return [
        (match.group(1), match.group(2))
        for line in page_lines(index_page)
        if (match := INDEX_LINE.match(line))
    ]


def relative_links(page: Path) -> list[str]:
    """The page's links to other files, as written, without any ``#`` part.

    Links to the web (``http:``, ``https:``, ``mailto:``) and links within the
    page (``#...``) are left out.
    """
    links = [
        match.group(1)
        for line in page_lines(page)
        for match in MARKDOWN_LINK.finditer(line)
    ]
    return [
        link.split("#")[0]
        for link in links
        if not link.startswith(("http:", "https:", "mailto:", "#"))
    ]


@pytest.mark.parametrize("page_set", PAGE_SETS)
@pytest.mark.parametrize("function_name", pandas_eda.__all__)
def test_public_function_has_one_entry_on_its_topic_page(page_set, function_name):
    topic_page = EDA_DOCS_DIR / page_set / f"{topic_module(function_name)}.md"

    assert entry_names(topic_page).count(function_name) == 1


@pytest.mark.parametrize("page_set", PAGE_SETS)
@pytest.mark.parametrize("topic", TOPIC_MODULES)
def test_every_entry_on_a_topic_page_is_a_public_function_of_that_topic_module(page_set, topic):
    names = entry_names(EDA_DOCS_DIR / page_set / f"{topic}.md")

    stray = [name for name in names if name not in pandas_eda.__all__ or topic_module(name) != topic]

    assert stray == []


@pytest.mark.parametrize("page_set", PAGE_SETS)
def test_index_lists_every_public_function_once(page_set):
    listed = [name for name, _ in index_links(EDA_DOCS_DIR / page_set / "index.md")]

    assert sorted(listed) == sorted(pandas_eda.__all__)


@pytest.mark.parametrize("page_set", PAGE_SETS)
def test_index_links_each_function_to_its_entry_on_its_topic_page(page_set):
    index_page = EDA_DOCS_DIR / page_set / "index.md"

    wrong = [
        (name, link)
        for name, link in index_links(index_page)
        if link != f"{topic_module(name)}.md#{name}"
        or not (index_page.parent / f"{topic_module(name)}.md").is_file()
    ]

    assert wrong == []


@pytest.mark.parametrize(
    "page", LINKED_PAGES, ids=[page.relative_to(DOCS_DIR).as_posix() for page in LINKED_PAGES]
)
def test_relative_links_point_at_files_that_exist(page):
    broken = [link for link in relative_links(page) if not (page.parent / link).exists()]

    assert broken == []
