"""The EDA docs cover every public EDA function, and their links lead somewhere.

The docs pages are read as text and never rendered; no link is opened over
the network. They are compared with the public functions of the pandas
package, whose ``__all__`` matches the polars package's (a parity test).

A set of pages is a directory beside the EDA index, such as ``functions``
(the function catalogue): an ``index`` page that lists every public function,
and one topic page per topic module. On a topic page, an entry starts at a
second-level heading that is the function's name in backticks and nothing
else, such as ``## `screen_pii```, and runs to the next second-level heading.

Both the function catalogue and the reading guide (``guide``) need an
entry for every public function, on the page of its topic module, whether or
not that page exists. The guide's entries also have four
parts, each starting at a line that begins with its bold label, then a link
to the function's catalogue entry; anything after that link is the owner's
notes and is not checked.
"""

import re
from pathlib import Path

import pytest

from at_ds_toolkit.eda import pandas_eda

DOCS_DIR = Path(__file__).parent.parent / "docs"
EDA_DOCS_DIR = DOCS_DIR / "eda"

# The sets of pages that hold one entry per public function: the function
# catalogue and the reading guide.
PAGE_SETS = ["functions", "guide"]
GUIDE_DIR = EDA_DOCS_DIR / "guide"

# The labels of the four parts of a guide entry, in order.
GUIDE_PARTS = ["**What it is**", "**What to look for**", "**Traps**", "**Read more**"]
NO_FURTHER_READING = "No further reading."

# The start of the link from a guide entry to its catalogue entry. The line
# that holds it closes the entry's four parts; what follows is the owner's notes.
CATALOGUE_LINK = "](../functions/"

ENTRY_HEADING = re.compile(r"^## `(\w+)`$")
INDEX_LINE = re.compile(r"^- \[`(\w+)`\]\(([^)\s]+)\)")
MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")

# Every page of each set but its index, whatever its name, so that a page
# with no topic module of that name is checked too.
TOPIC_PAGES = [
    page
    for page_set in PAGE_SETS
    for page in sorted((EDA_DOCS_DIR / page_set).glob("*.md"))
    if page.name != "index.md"
]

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


def entries(page: Path) -> list[tuple[str, list[str]]]:
    """The (function name, lines) of each entry on the page, in page order, repeats kept.

    An entry's lines run from the line after its heading to the next
    second-level heading, or to the end of the page.
    """
    found = []
    entry_lines = None  # The lines of the entry being read; None outside an entry.
    for line in page_lines(page):
        if match := ENTRY_HEADING.match(line):
            entry_lines = []
            found.append((match.group(1), entry_lines))
        elif line.startswith("## "):
            entry_lines = None
        elif entry_lines is not None:
            entry_lines.append(line)
    return found


def entry_names(page: Path) -> list[str]:
    """The function names of the page's entry headings, in page order, repeats kept."""
    return [name for name, _ in entries(page)]


def guide_entry_lines(function_name: str) -> list[str]:
    """The lines of the function's guide entry, up to the line that links to its catalogue entry.

    The lines are empty when the guide page of the function's topic module has
    no entry for it.
    """
    guide_page = GUIDE_DIR / f"{topic_module(function_name)}.md"
    all_lines = dict(entries(guide_page)).get(function_name, []) if guide_page.is_file() else []
    lines = []
    for line in all_lines:
        if CATALOGUE_LINK in line:
            break
        lines.append(line)
    return lines


def part_labels(entry_lines: list[str]) -> list[str]:
    """The part labels that start lines of a guide entry, in entry order."""
    return [label for line in entry_lines for label in GUIDE_PARTS if line.startswith(label)]


def read_more_lines(entry_lines: list[str]) -> list[str]:
    """The lines of a guide entry from its "Read more" label to the end; empty without the label."""
    for i, line in enumerate(entry_lines):
        if line.startswith("**Read more**"):
            return entry_lines[i:]
    return []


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

    assert topic_page.is_file(), f"{function_name}: no topic page {topic_page.name}"
    assert entry_names(topic_page).count(function_name) == 1, f"{function_name}: not one entry"


@pytest.mark.parametrize(
    "page", TOPIC_PAGES, ids=[page.relative_to(EDA_DOCS_DIR).as_posix() for page in TOPIC_PAGES]
)
def test_every_entry_on_a_topic_page_is_a_public_function_of_that_topic_module(page):
    stray = [
        name
        for name in entry_names(page)
        if name not in pandas_eda.__all__ or topic_module(name) != page.stem
    ]

    assert stray == [], f"{page.name}: entries for functions not in topic module {page.stem}"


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

    assert wrong == [], f"{page_set}/index.md: links that do not lead to the function's entry"


@pytest.mark.parametrize("function_name", pandas_eda.__all__)
def test_guide_entry_has_the_four_parts_in_order(function_name):
    labels = part_labels(guide_entry_lines(function_name))

    assert labels == GUIDE_PARTS, f"{function_name}: the guide entry's parts are {labels}"


@pytest.mark.parametrize("function_name", pandas_eda.__all__)
def test_guide_entry_read_more_holds_a_link_or_no_further_reading(function_name):
    read_more = "\n".join(read_more_lines(guide_entry_lines(function_name)))

    assert MARKDOWN_LINK.search(read_more) or NO_FURTHER_READING in read_more, (
        f"{function_name}: the guide entry's Read more has no link and no {NO_FURTHER_READING!r}"
    )


@pytest.mark.parametrize(
    "page", LINKED_PAGES, ids=[page.relative_to(DOCS_DIR).as_posix() for page in LINKED_PAGES]
)
def test_relative_links_point_at_files_that_exist(page):
    broken = [link for link in relative_links(page) if not (page.parent / link).exists()]

    assert broken == [], f"{page.name}: links to files that do not exist"
