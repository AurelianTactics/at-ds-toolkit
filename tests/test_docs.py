"""The docs of each area cover every public function of its package, and their links lead somewhere.

The docs pages are read as text and never rendered; no link is opened over
the network. An area is a directory of docs beside the documentation index,
such as ``eda``, with the package whose public functions it covers: the EDA
docs are compared with the pandas EDA package, whose ``__all__`` matches the
polars package's (a parity test), and the modelling docs with the modelling
package.

A set of pages is a directory beside an area's index, such as ``functions``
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

Each catalogue entry's signature, the call of the function in the entry's
first ``python`` code block, gives the function's arguments as the code
does: the same names, in the same order, with the same defaults. The EDA
signatures are compared with both packages; a polars function's
``max_rows``, which the catalogue explains in prose, is left out.

The guardrails page lists the guardrail commands, the CI workflow runs all of
them, and the pre-commit hook runs all of them but the test suite. The page
also lists every command the hook runs, ``clear --check`` among them. The
workflow and the hook are read as text, never run.

The pipeline's settings page has an entry for every setting the check of
an experiment's settings accepts, or that resolving a base file uses up
(``base``, ``drop_features``, ``add_features``), and none for another: under
its experiment settings heading, an entry starts at a third-level heading
that is the setting's name in backticks, a split setting with its section,
such as ``### `split.seed```, and a treatment step's own setting with its
section and step, such as ``### `treatment_settings.one_hot.top_n```. The
same holds for the pull settings, the features settings, the project
settings and the register settings, each under its own heading.

No page names a command the notebook script no longer has, such as
``run --check``. No page, and no module of the package, names a frame or a
setting the notebooks no longer have, ``no_text_df`` or ``date_column``.

No text file git tracks holds a merge-conflict marker line, which a merge
can leave in a page unnoticed: ``<<<<<<<`` or ``>>>>>>>`` and a space at the
start of a line, or ``=======`` alone on one.

The experiment page's section on the Wilson interval works one example by
hand, in a table with a row per number: its first cell the number's symbol,
such as ``k``, and its last cell the number. The table's rows, positive-class
rows and decile are handed to the lift table, and the target rate, lift,
ends of the Wilson interval and lift interval it gives must be the table's,
to the decimals the table shows, so the docs and the code cannot disagree.
The section links to the Wilson score interval in Wikipedia, and the
description of the lift interval's columns links to the section.
"""

import ast
import inspect
import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from at_ds_toolkit import modelling, pipeline
from at_ds_toolkit.eda import pandas_eda, polars_eda
from at_ds_toolkit.pipeline import settings as pipeline_settings
from at_ds_toolkit.pipeline.evaluation import wilson_interval

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Each area's docs directory (under docs) and the package its docs cover.
AREAS = {"eda": pandas_eda, "modelling": modelling}

# Each area's packages whose signatures its catalogue gives: both EDA packages.
SIGNATURE_PACKAGES = {"eda": [pandas_eda, polars_eda], "modelling": [modelling]}

# The argument some polars functions alone take; the catalogue explains it in
# prose, not in the signature.
POLARS_ONLY_ARGUMENT = "max_rows"

# Stands for "no default" in a signature's (argument, default) pairs.
NO_DEFAULT = "(no default)"

# Every public function, as (area, function name), area by area.
PUBLIC_FUNCTIONS = [(area, name) for area, package in AREAS.items() for name in package.__all__]
PUBLIC_FUNCTION_IDS = [f"{area}/{name}" for area, name in PUBLIC_FUNCTIONS]

# The sets of pages that hold one entry per public function: the function
# catalogue and the reading guide.
PAGE_SETS = ["functions", "guide"]

# The labels of the four parts of a guide entry, in order.
GUIDE_PARTS = ["**What it is**", "**What to look for**", "**Traps**", "**Read more**"]
NO_FURTHER_READING = "No further reading."

# The start of the link from a guide entry to its catalogue entry. The line
# that holds it closes the entry's four parts; what follows is the owner's notes.
CATALOGUE_LINK = "](../functions/"

ENTRY_HEADING = re.compile(r"^## `(\w+)`$")
INDEX_LINE = re.compile(r"^- \[`(\w+)`\]\(([^)\s]+)\)")
MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")

# Every page of each area's sets but its index, as (area, page), whatever its
# name, so that a page with no topic module of that name is checked too.
TOPIC_PAGES = [
    (area, page)
    for area in AREAS
    for page_set in PAGE_SETS
    for page in sorted((DOCS_DIR / area / page_set).glob("*.md"))
    if page.name != "index.md"
]

# The guardrails page lists the guardrail commands in a code block under the
# first heading; the CI workflow runs all of them, and the pre-commit hook all
# of them but the test suite. It lists the commands the hook runs in a code
# block under the second heading.
GUARDRAILS_PAGE = DOCS_DIR / "guardrails.md"
GUARDRAIL_COMMANDS_HEADING = "## The guardrail commands"
PRE_COMMIT_HOOK_HEADING = "## The pre-commit hook"
PRE_COMMIT_HOOK = DOCS_DIR.parent / ".githooks" / "pre-commit"
CI_WORKFLOW = DOCS_DIR.parent / ".github" / "workflows" / "ci.yml"

# The pages whose links are checked: the documentation index, the guardrails
# page, the coverage page, every page of each area and every page of the
# training pipeline's docs, which have no function catalogue.
LINKED_PAGES = [
    DOCS_DIR / "index.md",
    GUARDRAILS_PAGE,
    DOCS_DIR / "coverage.md",
    *[page for area in AREAS for page in sorted((DOCS_DIR / area).rglob("*.md"))],
    *sorted((DOCS_DIR / "pipeline").rglob("*.md")),
]

# The pipeline's settings page lists the experiment settings under this heading,
# one entry per setting, each starting at a heading such as ### `split.seed`.
PIPELINE_SETTINGS_PAGE = DOCS_DIR / "pipeline" / "settings.md"
EXPERIMENT_SETTINGS_HEADING = "## Experiment settings"

# The pull, features, project and register settings, each under its own heading of the settings page, with the
# settings its check accepts.
STAGE_SETTINGS = {
    "## Pull settings": pipeline_settings.PULL_SETTINGS,
    "## Features settings": pipeline_settings.FEATURES_SETTINGS,
    "## Project settings": pipeline_settings.PROJECT_SETTINGS,
    "## Register settings": pipeline_settings.REGISTER_SETTINGS,
}
SETTING_HEADING = re.compile(r"^### `([\w.]+)`$")


# The notebook script's commands that are gone, and the pages that might still
# name them: every Markdown page of the repo root and of the docs, and the
# script itself, whose docstring lists its commands.
GONE_COMMANDS = ["run --check"]
PAGES_THAT_NAME_COMMANDS = [
    *sorted(DOCS_DIR.parent.glob("*.md")),
    *sorted(DOCS_DIR.rglob("*.md")),
    DOCS_DIR.parent / "scripts" / "nb.py",
]

# Names that are gone from the notebooks, and the pages and modules that might
# still name them: every Markdown page of the repo root and of the docs, and
# every module of the package, whose docstrings describe the notebooks.
# no_text_df became data_df, and the date_column setting date_columns.
GONE_NAMES = ["no_text_df", "`date_column`"]
PAGES_THAT_NAME_FRAMES = [
    *sorted(DOCS_DIR.parent.glob("*.md")),
    *sorted(DOCS_DIR.rglob("*.md")),
    *sorted((DOCS_DIR.parent / "src").rglob("*.py")),
]

REPO_DIR = DOCS_DIR.parent

# The lines git writes around a merge conflict: the start of ours and of theirs, and the line between the two.
CONFLICT_MARKER_STARTS = ("<" * 7 + " ", ">" * 7 + " ")
CONFLICT_MARKER_MIDDLE = "=" * 7

# The experiment page's section on the Wilson interval, the anchor that links to it, the row of the lift table's
# columns that must link to it, and the Wikipedia section it must link to.
EXPERIMENT_PAGE = DOCS_DIR / "pipeline" / "experiment.md"
WILSON_SECTION_HEADING = "### The Wilson interval behind the lift interval"
WILSON_SECTION_ANCHOR = "#the-wilson-interval-behind-the-lift-interval"
LIFT_INTERVAL_COLUMNS_ROW = "| `lift_low`, `lift_high` |"
WILSON_SCORE_INTERVAL_LINK = (
    "https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval"
)


def tracked_text_files() -> list[Path]:
    """Every file git tracks in the repo, as ``git ls-files`` lists them, but those that hold a NUL byte (binary)."""
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_DIR, capture_output=True, check=True).stdout
    paths = [REPO_DIR / name for name in listed.decode("utf-8").split("\0") if name]
    return [path for path in paths if path.is_file() and b"\0" not in path.read_bytes()]


def conflict_marker_lines(text: str) -> list[int]:
    """The numbers, from 1, of the lines of text that are merge-conflict markers, as git writes them."""
    return [
        number
        for number, line in enumerate(text.splitlines(), start=1)
        if line.startswith(CONFLICT_MARKER_STARTS) or line == CONFLICT_MARKER_MIDDLE
    ]


def topic_module(area: str, function_name: str) -> str:
    """The topic module of the area's package the public function is defined in, such as ``"pii"``."""
    return getattr(AREAS[area], function_name).__module__.rsplit(".", 1)[-1]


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


def guide_entry_lines(area: str, function_name: str) -> list[str]:
    """The lines of the function's guide entry, up to the line that links to its catalogue entry.

    The lines are empty when the area's guide page of the function's topic
    module has no entry for it.
    """
    guide_page = DOCS_DIR / area / "guide" / f"{topic_module(area, function_name)}.md"
    all_lines = dict(entries(guide_page)).get(function_name, []) if guide_page.is_file() else []
    lines = []
    for line in all_lines:
        if CATALOGUE_LINK in line:
            break
        lines.append(line)
    return lines


def catalogue_code(area: str, function_name: str) -> str:
    """The code of the first ``python`` code block of the function's catalogue entry; empty when there is none."""
    page = DOCS_DIR / area / "functions" / f"{topic_module(area, function_name)}.md"
    entry = None  # The name of the entry being read; None outside an entry.
    code = None  # The lines of the code block being read; None outside a code block.
    in_signature = False  # Whether the code block being read is the entry's signature.
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith("```") and code is None:
            code = []
            in_signature = line == "```python" and entry == function_name
        elif line.startswith("```") and in_signature:
            return "\n".join(code)
        elif line.startswith("```"):
            code = None
        elif code is not None:
            code.append(line)
        elif line.startswith("## "):
            match = ENTRY_HEADING.match(line)
            entry = match.group(1) if match else None
    return ""


def catalogue_signature(area: str, function_name: str) -> list[tuple[str, object]] | None:
    """The (argument, default) pairs of the function's catalogue signature, in order; None when it has none.

    The signature is the call of the function in the entry's first ``python``
    code block, which may assign the result, as in ``model_df =
    quick_models_data(...)``, and may run over several lines. An argument
    written with no default has ``NO_DEFAULT``.
    """
    calls = [
        node
        for node in ast.walk(ast.parse(catalogue_code(area, function_name)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function_name
    ]
    if not calls:
        return None
    positional = [(argument.id, NO_DEFAULT) for argument in calls[0].args]
    with_default = [(keyword.arg, ast.literal_eval(keyword.value)) for keyword in calls[0].keywords]
    return positional + with_default


def code_signature(package, function_name: str) -> list[tuple[str, object]]:
    """The (argument, default) pairs of the package's function, in order, without the polars-only ``max_rows``.

    An argument with no default has ``NO_DEFAULT``.
    """
    parameters = inspect.signature(getattr(package, function_name)).parameters.values()
    return [
        (parameter.name, NO_DEFAULT if parameter.default is inspect.Parameter.empty else parameter.default)
        for parameter in parameters
        if not (package is polars_eda and parameter.name == POLARS_ONLY_ARGUMENT)
    ]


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
    return [(match.group(1), match.group(2)) for line in page_lines(index_page) if (match := INDEX_LINE.match(line))]


def relative_links(page: Path) -> list[str]:
    """The page's links to other files, as written, without any ``#`` part.

    Links to the web (``http:``, ``https:``, ``mailto:``) and links within the
    page (``#...``) are left out.
    """
    links = [match.group(1) for line in page_lines(page) for match in MARKDOWN_LINK.finditer(line)]
    return [link.split("#")[0] for link in links if not link.startswith(("http:", "https:", "mailto:", "#"))]


def section_commands(heading: str) -> list[str]:
    """The ``uv run`` commands in the code blocks of the guardrails page's section under the heading, in page order."""
    commands = []
    in_section = False
    in_code_block = False
    for line in GUARDRAILS_PAGE.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code_block = not in_code_block
        elif in_code_block and in_section and line.startswith("uv run "):
            commands.append(line.strip())
        elif not in_code_block and line.startswith("## "):
            in_section = line == heading
    return commands


def settings_page_entries(heading: str) -> list[str]:
    """The setting names of the entry headings in the pipeline settings page's section under the heading, in page order."""
    names = []
    in_section = False
    for line in page_lines(PIPELINE_SETTINGS_PAGE):
        if line.startswith("## "):
            in_section = line == heading
        elif in_section and (match := SETTING_HEADING.match(line)):
            names.append(match.group(1))
    return names


def accepted_experiment_settings() -> list[str]:
    """Every setting an experiment settings file may give: those the check accepts, then those resolving a base uses up.

    A split, tune or scorecard setting is named with its section, as in ``split.seed``, a split setting whichever split
    method takes it, and a treatment step's own setting with its step, as in ``treatment_settings.woe.n_buckets``.
    """
    split_settings = (
        pipeline_settings.RANDOM_SPLIT_SETTINGS
        | pipeline_settings.DATE_SPLIT_SETTINGS
        | pipeline_settings.SAMPLE_SPLIT_SETTINGS
    )
    split = [f"split.{name}" for name in split_settings]
    steps = [
        f"treatment_settings.{step}.{name}"
        for step, names in pipeline_settings.TREATMENT_STEP_SETTINGS.items()
        for name in names
    ]
    tune = [f"tune.{name}" for name in pipeline_settings.TUNE_SETTINGS]
    scorecard = [f"scorecard.{name}" for name in pipeline_settings.SCORECARD_SETTINGS]
    return [
        *pipeline_settings.EXPERIMENT_SETTINGS,
        *split,
        *steps,
        *tune,
        *scorecard,
        "base",
        *pipeline_settings.FEATURE_CHANGES,
    ]


def required_settings() -> dict[str, bool]:
    """Each setting of the settings page, named as its entry is, with whether its check requires it.

    ``base``, ``drop_features`` and ``add_features`` are never required, and every project and register setting is.
    """
    return (
        pipeline_settings.EXPERIMENT_SETTINGS
        | required_split_settings()
        | required_treatment_step_settings()
        | with_section("tune", pipeline_settings.TUNE_SETTINGS)
        | with_section("scorecard", pipeline_settings.SCORECARD_SETTINGS)
        | dict.fromkeys(["base", *pipeline_settings.FEATURE_CHANGES], False)
        | pipeline_settings.PULL_SETTINGS
        | pipeline_settings.FEATURES_SETTINGS
        | dict.fromkeys([*pipeline_settings.PROJECT_SETTINGS, *pipeline_settings.REGISTER_SETTINGS], True)
    )


def with_section(section: str, settings: dict[str, bool]) -> dict[str, bool]:
    """A section's settings, each named with the section first, as ``tune.metric``, with whether its check requires it.

    A section's setting is required only when the section is given.
    """
    return {f"{section}.{name}": must for name, must in settings.items()}


def required_split_settings() -> dict[str, bool]:
    """Each split setting, named as ``split.seed``, with whether either split method's check requires it."""
    required = {}
    for method_settings in [
        pipeline_settings.RANDOM_SPLIT_SETTINGS,
        pipeline_settings.DATE_SPLIT_SETTINGS,
        pipeline_settings.SAMPLE_SPLIT_SETTINGS,
    ]:
        for name, must in with_section("split", method_settings).items():
            required[name] = required.get(name, False) or must
    return required


def required_treatment_step_settings() -> dict[str, bool]:
    """Each treatment step's setting, named as ``treatment_settings.woe.top_n``, with whether its check requires it."""
    required = {}
    for step, settings in pipeline_settings.TREATMENT_STEP_SETTINGS.items():
        required |= with_section(f"treatment_settings.{step}", settings)
    return required


def settings_page_first_paragraphs() -> dict[str, str]:
    """The first paragraph of each entry of the pipeline settings page, by the entry's setting name."""
    paragraphs = {}
    name = None
    for line in page_lines(PIPELINE_SETTINGS_PAGE):
        if match := SETTING_HEADING.match(line):
            name = match.group(1)
        elif line.startswith("#"):
            name = None
        elif name is not None and line.strip():
            paragraphs[name] = line
            name = None
    return paragraphs


def guardrail_commands() -> list[str]:
    """The commands in the code block of the guardrails page's section that lists them, in page order."""
    return section_commands(GUARDRAIL_COMMANDS_HEADING)


def hook_commands() -> list[str]:
    """The commands the pre-commit hook runs, in order: its lines that start with ``uv run``, up to any ``||``."""
    return [
        line.split("||")[0].strip()
        for line in PRE_COMMIT_HOOK.read_text(encoding="utf-8").splitlines()
        if line.startswith("uv run ")
    ]


def workflow_commands() -> list[str]:
    """The commands the CI workflow's steps run with ``uv run``, in order: its ``run: uv run ...`` lines."""
    return [
        line.strip().removeprefix("run:").strip()
        for line in CI_WORKFLOW.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("run: uv run ")
    ]


def wilson_section_lines() -> list[str]:
    """The experiment page's lines under the Wilson interval's heading, to the next heading of its level or above."""
    lines = []
    in_section = False
    for line in page_lines(EXPERIMENT_PAGE):
        if line.startswith(("# ", "## ", "### ")):
            in_section = line == WILSON_SECTION_HEADING
        elif in_section:
            lines.append(line)
    return lines


def wilson_worked_example() -> dict[str, str]:
    """The numbers of the Wilson section's worked example as written: each table row's last cell by its first cell.

    The first cell is a symbol, such as ``k``, its backticks taken off.
    """
    rows = [line.strip().strip("|").split("|") for line in wilson_section_lines() if line.startswith("|")]
    return {cells[0].strip().strip("`"): cells[-1].strip() for cells in rows}


def worked_example_rows(n_rows: int, n_positive: int, n: int, k: int) -> pd.DataFrame:
    """Scored test rows, n_rows of them with n_positive positive: distinct predictions, the n highest with k positive."""
    target = [1] * k + [0] * (n - k) + [1] * (n_positive - k) + [0] * (n_rows - n - (n_positive - k))
    return pd.DataFrame(
        {"row_set": "test", "target": target, "prediction": [1 - place / n_rows for place in range(n_rows)]}
    )


def half_the_last_decimal(written: str) -> float:
    """Half of one in the last decimal place of a number as written: 0.00005 for ``1.0779``, 0.5 for ``3``."""
    decimals = len(written.split(".")[1]) if "." in written else 0
    return 0.5 * 10**-decimals


@pytest.mark.parametrize("page_set", PAGE_SETS)
@pytest.mark.parametrize(("area", "function_name"), PUBLIC_FUNCTIONS, ids=PUBLIC_FUNCTION_IDS)
def test_public_function_has_one_entry_on_its_topic_page(page_set, area, function_name):
    topic_page = DOCS_DIR / area / page_set / f"{topic_module(area, function_name)}.md"

    assert topic_page.is_file(), f"{function_name}: no topic page {topic_page.name}"
    assert entry_names(topic_page).count(function_name) == 1, f"{function_name}: not one entry"


@pytest.mark.parametrize(
    ("area", "page"),
    TOPIC_PAGES,
    ids=[page.relative_to(DOCS_DIR).as_posix() for _, page in TOPIC_PAGES],
)
def test_every_entry_on_a_topic_page_is_a_public_function_of_that_topic_module(area, page):
    stray = [
        name for name in entry_names(page) if name not in AREAS[area].__all__ or topic_module(area, name) != page.stem
    ]

    assert stray == [], f"{page.name}: entries for functions not in topic module {page.stem}"


@pytest.mark.parametrize("page_set", PAGE_SETS)
@pytest.mark.parametrize("area", AREAS)
def test_index_lists_every_public_function_once(area, page_set):
    listed = [name for name, _ in index_links(DOCS_DIR / area / page_set / "index.md")]

    assert sorted(listed) == sorted(AREAS[area].__all__)


@pytest.mark.parametrize("page_set", PAGE_SETS)
@pytest.mark.parametrize("area", AREAS)
def test_index_links_each_function_to_its_entry_on_its_topic_page(area, page_set):
    index_page = DOCS_DIR / area / page_set / "index.md"

    wrong = [
        (name, link)
        for name, link in index_links(index_page)
        if name not in AREAS[area].__all__
        or link != f"{topic_module(area, name)}.md#{name}"
        or not (index_page.parent / f"{topic_module(area, name)}.md").is_file()
    ]

    assert wrong == [], f"{page_set}/index.md: links that do not lead to the function's entry"


@pytest.mark.parametrize(("area", "function_name"), PUBLIC_FUNCTIONS, ids=PUBLIC_FUNCTION_IDS)
def test_catalogue_signature_matches_the_code(area, function_name):
    in_catalogue = catalogue_signature(area, function_name)

    assert in_catalogue is not None, f"{function_name}: the catalogue entry has no signature"
    for package in SIGNATURE_PACKAGES[area]:
        in_code = code_signature(package, function_name)
        assert in_catalogue == in_code, (
            f"{function_name}: the catalogue's signature {in_catalogue} differs from {package.__name__}'s {in_code}"
        )


@pytest.mark.parametrize(("area", "function_name"), PUBLIC_FUNCTIONS, ids=PUBLIC_FUNCTION_IDS)
def test_guide_entry_has_the_four_parts_in_order(area, function_name):
    labels = part_labels(guide_entry_lines(area, function_name))

    assert labels == GUIDE_PARTS, f"{function_name}: the guide entry's parts are {labels}"


@pytest.mark.parametrize(("area", "function_name"), PUBLIC_FUNCTIONS, ids=PUBLIC_FUNCTION_IDS)
def test_guide_entry_read_more_holds_a_link_or_no_further_reading(area, function_name):
    read_more = "\n".join(read_more_lines(guide_entry_lines(area, function_name)))

    assert MARKDOWN_LINK.search(read_more) or NO_FURTHER_READING in read_more, (
        f"{function_name}: the guide entry's Read more has no link and no {NO_FURTHER_READING!r}"
    )


@pytest.mark.parametrize("page", LINKED_PAGES, ids=[page.relative_to(DOCS_DIR).as_posix() for page in LINKED_PAGES])
def test_relative_links_point_at_files_that_exist(page):
    broken = [link for link in relative_links(page) if not (page.parent / link).exists()]

    assert broken == [], f"{page.name}: links to files that do not exist"


def test_no_tracked_text_file_holds_a_merge_conflict_marker():
    held = {
        path: lines
        for path in tracked_text_files()
        if (lines := conflict_marker_lines(path.read_text(encoding="utf-8", errors="replace")))
    }

    assert held == {}, "merge-conflict markers left in by a merge, by file and line number"


def test_ci_workflow_runs_the_guardrail_commands():
    assert workflow_commands() == guardrail_commands(), "the workflow and the guardrails page name different commands"


def test_pre_commit_hook_runs_the_guardrail_commands_but_the_test_suite():
    from_the_page = [command for command in guardrail_commands() if not command.startswith("uv run pytest")]
    guardrails_the_hook_runs = [command for command in hook_commands() if command in guardrail_commands()]

    assert guardrails_the_hook_runs == from_the_page, "the hook and the guardrails page name different guardrails"


@pytest.mark.parametrize(
    "page",
    PAGES_THAT_NAME_COMMANDS,
    ids=[page.relative_to(DOCS_DIR.parent).as_posix() for page in PAGES_THAT_NAME_COMMANDS],
)
def test_no_page_names_a_notebook_script_command_that_is_gone(page):
    gone = [command for command in GONE_COMMANDS if command in page.read_text(encoding="utf-8")]

    assert gone == [], f"{page.name}: names commands the notebook script no longer has"


@pytest.mark.parametrize(
    "page",
    PAGES_THAT_NAME_FRAMES,
    ids=[page.relative_to(DOCS_DIR.parent).as_posix() for page in PAGES_THAT_NAME_FRAMES],
)
def test_no_page_or_docstring_names_a_notebook_name_that_is_gone(page):
    gone = [name for name in GONE_NAMES if name in page.read_text(encoding="utf-8")]

    assert gone == [], f"{page.name}: names {gone}, gone from the notebooks"


def test_guardrails_page_lists_the_commands_the_pre_commit_hook_runs():
    assert hook_commands() == section_commands(PRE_COMMIT_HOOK_HEADING), (
        "the pre-commit hook and its section of the guardrails page name different commands"
    )


def test_pipeline_settings_page_has_an_entry_for_every_experiment_setting_the_check_accepts():
    missing = [
        name
        for name in accepted_experiment_settings()
        if name not in settings_page_entries(EXPERIMENT_SETTINGS_HEADING)
    ]

    assert missing == [], "the settings page has no entry for settings the check accepts"


def test_pipeline_settings_page_has_one_entry_per_setting_and_none_for_a_setting_the_check_refuses():
    entries = settings_page_entries(EXPERIMENT_SETTINGS_HEADING)

    assert sorted(entries) == sorted(set(entries)), "the settings page has a setting twice"
    assert [name for name in entries if name not in accepted_experiment_settings()] == [], (
        "the settings page has entries for settings the check refuses"
    )


def test_each_pipeline_settings_entry_starts_by_saying_whether_it_is_required_and_its_default_when_it_is_not():
    paragraphs = settings_page_first_paragraphs()

    unsaid = [name for name, paragraph in paragraphs.items() if not paragraph.startswith(("Required", "Optional"))]
    assert unsaid == [], "these entries do not start with Required or Optional"
    wrong = [name for name, must in required_settings().items() if must and not paragraphs[name].startswith("Required")]
    assert wrong == [], "these entries are of settings the check requires, but do not start with Required"
    optional = [name for name, paragraph in paragraphs.items() if "Optional" in paragraph or "optional" in paragraph]
    no_default = [name for name in optional if "when not given" not in paragraphs[name]]
    assert no_default == [], "these entries of optional settings do not say what is used when not given"


@pytest.mark.parametrize("heading", STAGE_SETTINGS)
def test_pipeline_settings_page_has_one_entry_for_each_setting_the_check_of_a_stage_accepts(heading):
    entries = settings_page_entries(heading)

    assert sorted(entries) == sorted(STAGE_SETTINGS[heading]), (
        f"the entries under {heading} differ from the settings its check accepts"
    )


def test_the_wilson_sections_worked_example_gives_the_lift_interval_the_lift_table_gives():
    example = wilson_worked_example()
    n_rows, n_positive, n, k = (int(example[symbol]) for symbol in ["N", "K", "n", "k"])
    rows = worked_example_rows(n_rows, n_positive, n, k)

    decile_1 = pipeline.lift_table(rows["row_set"], rows["target"], rows["prediction"]).iloc[0]
    low, high = wilson_interval(pd.Series([k]), pd.Series([n]))

    assert (decile_1["decile"], decile_1["n"], decile_1["n_positive"]) == (1, n, k)
    worked_out = {
        "p": decile_1["target_rate"],
        "lift": decile_1["lift"],
        "low": low.iloc[0],
        "high": high.iloc[0],
        "lift_low": decile_1["lift_low"],
        "lift_high": decile_1["lift_high"],
    }
    wrong = {
        symbol: (example[symbol], value)
        for symbol, value in worked_out.items()
        if abs(value - float(example[symbol])) > half_the_last_decimal(example[symbol])
    }
    assert wrong == {}, "the worked example's numbers, as written, differ from the code's"


def test_the_wilson_section_links_to_the_wilson_score_interval_in_wikipedia():
    assert WILSON_SCORE_INTERVAL_LINK in "\n".join(wilson_section_lines()), (
        "the Wilson interval's section does not link to the Wilson score interval in Wikipedia"
    )


def test_the_description_of_the_lift_intervals_columns_links_to_the_wilson_section():
    # The lift table and the top shares table each have a row for the lift interval's columns.
    rows = [line for line in page_lines(EXPERIMENT_PAGE) if line.startswith(LIFT_INTERVAL_COLUMNS_ROW)]

    assert len(rows) == 2 and all(f"]({WILSON_SECTION_ANCHOR})" in row for row in rows), (
        "the lift interval's columns do not link to the Wilson interval's section"
    )
    assert WILSON_SECTION_HEADING in page_lines(EXPERIMENT_PAGE), "the experiment page has no Wilson interval section"
