"""The page for the toolkit as a copy in another repo, and the instructions file for GitHub Copilot.

The pipeline index lists the page, and every link of the page leads to a
file. The page and the files are read as text; no link is opened over the
network, and Copilot is never run.
"""

import re
from pathlib import Path

REPO_DIR = Path(__file__).parent.parent
PIPELINE_INDEX = REPO_DIR / "docs" / "pipeline" / "index.md"
COPY_PAGE = REPO_DIR / "docs" / "pipeline" / "copy-in-another-repo.md"

MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")


def relative_links(page: Path) -> list[str]:
    """The page's links to other files, as written, without any ``#`` part, leaving out links to the web and within the page."""
    links = MARKDOWN_LINK.findall(page.read_text(encoding="utf-8"))
    return [link.split("#")[0] for link in links if not link.startswith(("http:", "https:", "mailto:", "#"))]


def test_the_pipeline_index_lists_the_page():
    assert "copy-in-another-repo.md" in relative_links(PIPELINE_INDEX), "the pipeline index does not list the page"


def test_the_pages_links_lead_to_files():
    broken = [link for link in relative_links(COPY_PAGE) if not (COPY_PAGE.parent / link).exists()]

    assert broken == [], "the page links to files that do not exist"
