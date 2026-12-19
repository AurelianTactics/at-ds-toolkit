"""Every public EDA and modelling function is called in each of the four EDA notebooks.

The notebooks are read as JSON and never run. A function counts as called
when a code cell calls it as ``eda.<name>(...)``, the notebooks' import alias
for their library's package, or ``modelling.<name>(...)`` for the modelling
package. Calls inside comments or strings do not count.

Each notebook's settings cell leaves ``text_columns``, ``key_columns`` and
``date_columns`` as None, so the guess of ``guess_column_kinds`` is used: one
cell fills them with ``settings_from_guess``, which takes ``kinds``, the table
of the guess. The Dates section draws ``plot_counts_over_time``, and
``plot_target_rate_over_time`` when there is a target, once per date column,
in a loop over ``date_columns`` that draws nothing when there are none, then
``calendar_counts`` once, on ``date_columns``, in a cell skipped when there are
none. The settings cell sets ``date_pairs``, never guessed: an empty list in the
blank notebooks, ``signup_date`` and ``last_updated`` in the demos; the Dates
section ends with ``days_between`` once per pair, in a loop that does nothing
when there are none. The polars notebooks set ``max_rows`` once and pass it to every
function that samples. ``screen_pii`` and ``guess_column_kinds`` run on
``data_df``, the whole screened dataset. Then one cell makes ``text_df``, the
text columns, makes ``data_df`` the dataset without them, and downcasts it,
only when the ``downcast`` setting is True, so each column is held once.
After that cell, and before the findings, ``date_summary`` summarises the
date columns, in a cell that skips itself when there are none. The
text functions run on ``text_df``, and the text section starts with a
``level_counts`` cell on ``text_df``; every other EDA function runs on
``data_df``. The last section, Quick models, runs on ``model_df``, which one
call of ``quick_models_data`` makes from ``data_df``: the dataset without its
keys and date columns, and without its PII columns when the
``drop_pii_from_models`` setting is True, a pandas sample in the polars
notebooks.
The settings cell sets ``downcast = True``, and its comment names
``data_df``. It sets ``drop_pii_from_models = False``, so the quick models see
the masked PII columns unless the owner says. The first code cell sets the
display limits, and each call writes out the one argument most worth
changing, with its default value.

The blank notebooks' notes keep the section headings the notebook script finds
sections by; the first note shows where the docstrings are; no note names a docs
page, a path or a link, or says which cells skip themselves; and each pandas
note is in the polars notebook, but for the library's name.

No notebook of the repo, anywhere in it, holds an output or an execution
count: notebooks are committed without them. Git lists the notebooks, so a
notebook in a git-ignored folder, such as the HTML folder, is not checked.
The HTML folder, ``notebooks/eda/html/``, is git-ignored, as git itself says.
"""

import ast
import inspect
import json
import subprocess
from pathlib import Path

import pytest

from at_ds_toolkit import modelling
from at_ds_toolkit.eda import pandas_eda, polars_eda

NOTEBOOKS_DIR = Path(__file__).parent.parent / "notebooks" / "eda"

NOTEBOOKS = [
    ("pandas_demo.ipynb", pandas_eda),
    ("polars_demo.ipynb", polars_eda),
    ("pandas_blank.ipynb", pandas_eda),
    ("polars_blank.ipynb", polars_eda),
]

POLARS_NOTEBOOKS = ["polars_demo.ipynb", "polars_blank.ipynb"]

BLANK_NOTEBOOKS = ["pandas_blank.ipynb", "polars_blank.ipynb"]

# The functions that run on the table of guess_column_kinds, not on a dataset.
ON_THE_KINDS = {"settings_from_guess"}

# The one argument of each function most worth changing, which every call writes out.
# The functions not named here have none worth writing out.
ARGUMENT_WORTH_CHANGING = {
    "eda": {
        "categorical_summary": "rare_pct",
        "cross_table": "percent",
        "downcast": "max_distinct_pct",
        "duplicate_keys": "top_n",
        "findings": "near_constant_pct",
        "guess_column_kinds": "min_words",
        "level_counts": "top_n",
        "missing_summary": "na_values",
        "nmf_topics": "n_topics",
        "numeric_summary": "percentiles",
        "plot_association_heatmap": "cluster",
        "plot_categorical_distributions": "top_n",
        "plot_correlation_heatmap": "method",
        "plot_counts_over_time": "period",
        "plot_target_rate_by_segment": "n_segments",
        "plot_target_rate_over_time": "period",
        "rank_features": "top_n",
        "screen_pii": "method",
        "similar_levels": "n",
        "target_rate_by_segment": "n_segments",
        "target_rate_table": "top_n",
        "top_associations": "n",
        "top_correlations": "method",
        "top_missing_together": "n",
        "top_ngrams": "top_n",
        "top_tfidf": "top_n",
        "woe_table": "top_n",
    },
    "modelling": {
        "best_single_splits": "min_rows_pct",
        "quick_importance": "method",
        "top_feature_pairs": "top_n",
    },
}


def cell_sources(notebook_path: Path, cell_type: str) -> list[str]:
    """The source of each of the notebook's cells of cell_type, "code" or "markdown", in order.

    A code cell's source has its comments and magics; a markdown cell's is its note.
    """
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == cell_type]


def code_cell_trees(notebook_path: Path) -> list[ast.Module]:
    """The Python of each of the notebook's code cells, parsed, in order.

    Lines starting with ``%`` (IPython magics such as ``%autoreload 2``) are
    dropped before each cell is parsed as Python.
    """
    trees = []
    for source in cell_sources(notebook_path, "code"):
        lines = [line for line in source.splitlines() if not line.lstrip().startswith("%")]
        trees.append(ast.parse("\n".join(lines)))
    return trees


def code_cell_statements(notebook_path: Path) -> list[list[str]]:
    """The statements of each of the notebook's code cells, each written out as Python, in order."""
    return [[ast.unparse(statement) for statement in tree.body] for tree in code_cell_trees(notebook_path)]


def code_cell_nodes(notebook_path: Path) -> list[ast.AST]:
    """Every node of the Python in the notebook's code cells, cell by cell."""
    return [node for tree in code_cell_trees(notebook_path) for node in ast.walk(tree)]


def package_calls(notebook_path: Path, alias: str) -> list[ast.Call]:
    """The calls of the form ``<alias>.<name>(...)`` in the notebook's code cells, in order."""
    return [
        node
        for node in code_cell_nodes(notebook_path)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == alias
    ]


def eda_calls(notebook_path: Path) -> list[ast.Call]:
    """The calls of the form ``eda.<name>(...)`` in the notebook's code cells, in order."""
    return package_calls(notebook_path, "eda")


def modelling_calls(notebook_path: Path) -> list[ast.Call]:
    """The calls of the form ``modelling.<name>(...)`` in the notebook's code cells, in order."""
    return package_calls(notebook_path, "modelling")


def called_eda_functions(notebook_path: Path) -> set[str]:
    """Names of the functions called as ``eda.<name>(...)`` in the notebook's code cells."""
    return {call.func.attr for call in eda_calls(notebook_path)}


def assignments(tree: ast.AST) -> dict[str, ast.expr]:
    """The value assigned to each plain variable name in tree; the last one wins."""
    return {
        target.id: node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def settings(notebook_path: Path) -> dict[str, ast.expr]:
    """The assignments of the settings cell: the first code cell that sets ``target``."""
    for tree in code_cell_trees(notebook_path):
        if "target" in assignments(tree):
            return assignments(tree)
    raise AssertionError(f"{notebook_path.name} has no settings cell.")


def settings_source(notebook_path: Path) -> list[str]:
    """The lines of the settings cell, comments included."""
    for source in cell_sources(notebook_path, "code"):
        if any(line.startswith("target = ") for line in source.splitlines()):
            return source.splitlines()
    raise AssertionError(f"{notebook_path.name} has no settings cell.")


def text_df_filtered(node: ast.AST) -> bool:
    """Whether node takes some rows of text_df: ``text_df[...]`` in pandas, ``text_df.filter(...)`` in polars."""
    if isinstance(node, ast.Subscript):
        return ast.unparse(node.value) == "text_df"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return ast.unparse(node.func.value) == "text_df" and node.func.attr == "filter"
    return False


@pytest.mark.parametrize(("notebook_name", "package"), NOTEBOOKS, ids=[name for name, _ in NOTEBOOKS])
def test_notebook_calls_every_public_function(notebook_name, package):
    called = called_eda_functions(NOTEBOOKS_DIR / notebook_name)

    not_called = sorted(set(package.__all__) - called)

    assert not_called == []


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_notebook_calls_every_public_modelling_function(notebook_name):
    called = {call.func.attr for call in modelling_calls(NOTEBOOKS_DIR / notebook_name)}

    not_called = sorted(set(modelling.__all__) - called)

    assert not_called == []


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_each_modelling_call_runs_on_model_df(notebook_name):
    wrong = [
        ast.unparse(call)
        for call in modelling_calls(NOTEBOOKS_DIR / notebook_name)
        if ast.unparse(call.args[0]) != "model_df"
    ]

    assert wrong == []


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_settings_cell_leaves_the_guessed_settings_as_none(notebook_name):
    values = settings(NOTEBOOKS_DIR / notebook_name)

    for name in ["text_columns", "key_columns", "date_columns"]:
        assert name in values, f"the settings cell does not set {name}"
        assert ast.literal_eval(values[name]) is None, f"{name} is not None"
    assert "date_column" not in values, "the settings cell still sets date_column"


@pytest.mark.parametrize("notebook_name", POLARS_NOTEBOOKS)
def test_polars_settings_cell_sets_max_rows(notebook_name):
    values = settings(NOTEBOOKS_DIR / notebook_name)

    assert ast.literal_eval(values["max_rows"]) == 100_000


@pytest.mark.parametrize("notebook_name", POLARS_NOTEBOOKS)
def test_polars_notebook_passes_max_rows_to_every_function_that_samples(notebook_name):
    sampling = {
        name for name in polars_eda.__all__ if "max_rows" in inspect.signature(getattr(polars_eda, name)).parameters
    }
    calls = [call for call in eda_calls(NOTEBOOKS_DIR / notebook_name) if call.func.attr in sampling]

    passed_the_setting = {
        call.func.attr
        for call in calls
        for keyword in call.keywords
        if keyword.arg == "max_rows" and ast.unparse(keyword.value) == "max_rows"
    }
    without_max_rows = [ast.unparse(call) for call in calls if "max_rows" not in [k.arg for k in call.keywords]]

    assert passed_the_setting == sampling
    assert without_max_rows == []


@pytest.mark.parametrize(("notebook_name", "package"), NOTEBOOKS, ids=[name for name, _ in NOTEBOOKS])
def test_each_call_runs_on_the_dataset_of_its_section(notebook_name, package):
    wrong = []
    for call in eda_calls(NOTEBOOKS_DIR / notebook_name):
        name = call.func.attr
        first_argument = call.args[0]
        if name in ON_THE_KINDS:
            right = ast.unparse(first_argument) == "kinds"
        elif getattr(package, name).__module__.endswith(".text"):
            # The text section may filter the rows first, e.g. text_df[data_df[target] == 1].
            right = ast.unparse(first_argument) == "text_df" or text_df_filtered(first_argument)
        elif name == "level_counts":
            # level_counts runs on data_df, and once, in the text section, on text_df.
            right = ast.unparse(first_argument) in ["data_df", "text_df"]
        else:
            # Every other EDA function, quick_models_data included, which makes model_df from data_df.
            right = ast.unparse(first_argument) == "data_df"
        if not right:
            wrong.append(ast.unparse(call))

    assert wrong == []


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_settings_cell_downcasts_by_default(notebook_name):
    values = settings(NOTEBOOKS_DIR / notebook_name)

    assert "downcast" in values, "the settings cell does not set downcast"
    assert ast.literal_eval(values["downcast"]) is True


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_one_cell_makes_text_df_then_data_df_without_its_text_columns_downcast_only_when_the_setting_is_true(
    notebook_name,
):
    trees = code_cell_trees(NOTEBOOKS_DIR / notebook_name)
    [cell] = [tree for tree in trees if "text_df" in assignments(tree)]
    statements = [ast.unparse(statement) for statement in cell.body]
    downcast_calls = [call for call in eda_calls(NOTEBOOKS_DIR / notebook_name) if call.func.attr == "downcast"]
    if notebook_name in POLARS_NOTEBOOKS:
        made = ["text_df = data_df.select(text_columns)", "data_df = data_df.drop(text_columns)"]
    else:
        made = ["text_df = data_df[text_columns]", "data_df = data_df.drop(columns=text_columns)"]

    # The cell takes the text columns out first, then downcasts what is left,
    # so a text column is never made a category, and each column is held once.
    assert statements == [*made, "if downcast:\n    data_df = eda.downcast(data_df, max_distinct_pct=50)"]
    assert len(downcast_calls) == 1


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_no_text_df_is_named_nowhere_in_the_notebook(notebook_name):
    text = (NOTEBOOKS_DIR / notebook_name).read_text(encoding="utf-8")

    assert "no_text_df" not in text


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_the_downcast_setting_comment_names_data_df(notebook_name):
    [line] = [line for line in settings_source(NOTEBOOKS_DIR / notebook_name) if line.startswith("downcast = ")]

    assert "data_df" in line.partition("#")[2]


@pytest.mark.parametrize(("notebook_name", "package"), NOTEBOOKS, ids=[name for name, _ in NOTEBOOKS])
def test_text_section_starts_with_level_counts_on_text_df_alone_in_its_cell_with_a_pii_comment(notebook_name, package):
    notebook_path = NOTEBOOKS_DIR / notebook_name
    trees = code_cell_trees(notebook_path)
    text_functions = {name for name in package.__all__ if getattr(package, name).__module__.endswith(".text")}
    first_text_cell = next(
        index
        for index, tree in enumerate(trees)
        if any(isinstance(node, ast.Attribute) and node.attr in text_functions for node in ast.walk(tree))
    )
    cell = first_text_cell - 1
    comments = [
        line for line in cell_sources(notebook_path, "code")[cell].splitlines() if line.lstrip().startswith("#")
    ]

    # The cell just before the first text function's is the text section's first.
    assert [ast.unparse(statement) for statement in trees[cell].body] == [
        "if text_columns:\n    _ = eda.level_counts(text_df, top_n=10)"
    ]
    assert any("PII" in comment for comment in comments)


@pytest.mark.parametrize(("notebook_name", "package"), NOTEBOOKS, ids=[name for name, _ in NOTEBOOKS])
@pytest.mark.parametrize("alias", ["eda", "modelling"])
def test_each_call_writes_out_the_argument_most_worth_changing(notebook_name, package, alias):
    library = package if alias == "eda" else modelling
    without = []
    not_the_default = []
    seen = set()
    for call in package_calls(NOTEBOOKS_DIR / notebook_name, alias):
        name = call.func.attr
        argument = ARGUMENT_WORTH_CHANGING[alias].get(name)
        if argument is None:
            continue
        written = {keyword.arg: keyword.value for keyword in call.keywords}
        if argument not in written:
            without.append(ast.unparse(call))
            continue
        default = inspect.signature(getattr(library, name)).parameters[argument].default
        # A function's first call, when it passes no other argument but the polars max_rows, writes out
        # the default; a later demo call may change it, as top_correlations(data_df, method="spearman").
        plain = set(written) <= {argument, "max_rows"}
        if name not in seen and plain and ast.literal_eval(written[argument]) != default:
            not_the_default.append(ast.unparse(call))
        seen.add(name)

    assert without == []
    assert not_the_default == []


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_first_code_cell_sets_the_display_limits(notebook_name):
    [first] = code_cell_trees(NOTEBOOKS_DIR / notebook_name)[:1]
    statements = [ast.unparse(statement) for statement in first.body]
    limits = ["pd.set_option('display.max_rows', 300)", "pd.set_option('display.max_columns', 600)"]
    if notebook_name in POLARS_NOTEBOOKS:
        # The cell's last line is assigned to _, so the cell displays nothing, not polars' Config object.
        limits += ["pl.Config.set_tbl_rows(300)", "_ = pl.Config.set_tbl_cols(600)"]

    assert [statement for statement in statements if not statement.startswith(("import ", "from "))] == limits


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_settings_are_filled_from_the_guess_by_one_call(notebook_name):
    trees = code_cell_trees(NOTEBOOKS_DIR / notebook_name)
    [cell] = [tree for tree in trees if "settings_from_guess" in ast.unparse(tree)]

    assert [ast.unparse(statement) for statement in cell.body] == [
        "text_columns, keys, date_columns = eda.settings_from_guess(kinds, text_columns, key_columns, date_columns)"
    ]


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_dates_section_draws_both_date_plots_once_per_date_column(notebook_name):
    cells = code_cell_statements(NOTEBOOKS_DIR / notebook_name)
    counts = "for date_column in date_columns:\n    _ = eda.plot_counts_over_time(data_df, date_column, period='month')"
    rates = "for date_column in date_columns:\n    _ = eda.plot_target_rate_over_time(data_df, target, date_column, period='month')"
    if notebook_name in BLANK_NOTEBOOKS:
        # A blank notebook may have no target; the demo's target is set.
        rates = "if target is not None:\n" + "\n".join("    " + line for line in rates.splitlines())

    # A loop over an empty list draws nothing, so the cells skip themselves when there are no date columns.
    assert [counts] in cells
    assert [rates] in cells


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_settings_cell_sets_date_pairs_empty_in_the_blank_notebooks_and_to_the_demo_pair_in_the_demos(notebook_name):
    values = settings(NOTEBOOKS_DIR / notebook_name)
    expected = [] if notebook_name in BLANK_NOTEBOOKS else [("signup_date", "last_updated")]

    assert "date_pairs" in values, "the settings cell does not set date_pairs"
    assert ast.literal_eval(values["date_pairs"]) == expected


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_dates_section_ends_with_days_between_once_per_date_pair(notebook_name):
    cells = code_cell_statements(NOTEBOOKS_DIR / notebook_name)
    days = "for first, second in date_pairs:\n    _ = eda.days_between(data_df, first, second)"
    calendar = "if date_columns:\n    _ = eda.calendar_counts(data_df, columns=date_columns)"
    [rates] = [index for index, cell in enumerate(cells) if "plot_target_rate_over_time" in "".join(cell)]

    # A loop over an empty list does nothing, so the cell skips itself when date_pairs is empty.
    assert [days] in cells
    assert cells.index([days]) > rates
    assert cells.index([days]) > cells.index([calendar])


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_overview_summarises_the_date_columns_after_the_frames_cell_and_before_the_findings(notebook_name):
    cells = code_cell_statements(NOTEBOOKS_DIR / notebook_name)
    frames = next(index for index, cell in enumerate(cells) if any(line.startswith("text_df = ") for line in cell))
    findings = next(index for index, cell in enumerate(cells) if any("eda.findings(" in line for line in cell))
    summary = ["if date_columns:\n    _ = eda.date_summary(data_df, columns=date_columns)"]

    # The cell skips itself when there are no date columns.
    assert summary in cells
    assert frames < cells.index(summary) < findings


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_dates_section_counts_the_date_columns_by_calendar_part_once_after_the_date_plots(notebook_name):
    notebook_path = NOTEBOOKS_DIR / notebook_name
    cells = code_cell_statements(notebook_path)
    calendar = "if date_columns:\n    _ = eda.calendar_counts(data_df, columns=date_columns)"
    plots = [
        index
        for index, tree in enumerate(code_cell_trees(notebook_path))
        if "plot_counts_over_time" in ast.unparse(tree) or "plot_target_rate_over_time" in ast.unparse(tree)
    ]
    calls = [call for call in eda_calls(notebook_path) if call.func.attr == "calendar_counts"]

    assert [calendar] in cells
    assert len(calls) == 1
    assert cells.index([calendar]) > max(plots)


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_settings_cell_keeps_the_pii_columns_in_the_quick_models_by_default(notebook_name):
    values = settings(NOTEBOOKS_DIR / notebook_name)

    assert "drop_pii_from_models" in values, "the settings cell does not set drop_pii_from_models"
    assert ast.literal_eval(values["drop_pii_from_models"]) is False


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_model_df_is_made_by_one_call_that_passes_the_pii_setting(notebook_name):
    trees = code_cell_trees(NOTEBOOKS_DIR / notebook_name)
    [cell] = [tree for tree in trees if "model_df" in assignments(tree)]
    made = [ast.unparse(node) for node in ast.walk(cell) if isinstance(node, ast.Assign)]
    arguments = "data_df, kinds, keys, date_columns, pii_columns, drop_pii=drop_pii_from_models"
    if notebook_name in POLARS_NOTEBOOKS:
        arguments += ", max_rows=max_rows"
    expected = f"model_df = eda.quick_models_data({arguments})"

    assert made == [expected]


@pytest.mark.parametrize("notebook_name", ["pandas_demo.ipynb", "polars_demo.ipynb"])
@pytest.mark.parametrize("function", ["top_correlations", "plot_correlation_heatmap"])
def test_demo_notebook_calls_the_correlation_functions_with_spearman_too(notebook_name, function):
    methods = [
        ast.unparse(keyword.value)
        for call in eda_calls(NOTEBOOKS_DIR / notebook_name)
        if call.func.attr == function
        for keyword in call.keywords
        if keyword.arg == "method"
    ]

    assert "'spearman'" in methods


@pytest.mark.parametrize("notebook_name", ["pandas_demo.ipynb", "polars_demo.ipynb"])
def test_demo_notebook_shows_channel_and_offer_together(notebook_name):
    # channel and offer say little alone and a lot together, so one demo call
    # splits one of them by the other.
    calls = [
        ast.unparse(call)
        for call in eda_calls(NOTEBOOKS_DIR / notebook_name)
        if call.func.attr == "target_rate_by_segment"
    ]

    assert "eda.target_rate_by_segment(data_df, target, 'channel', columns=['offer'], n_segments=5)" in calls


@pytest.mark.parametrize("notebook_name", ["pandas_demo.ipynb", "polars_demo.ipynb"])
def test_demo_notebook_runs_quick_importance_with_and_without_the_leaked_column(notebook_name):
    # Once with exit_survey_score, to show the leakage line, and once on
    # every other feature.
    notebook_path = NOTEBOOKS_DIR / notebook_name
    calls = [ast.unparse(call) for call in modelling_calls(notebook_path) if call.func.attr == "quick_importance"]
    assignments = [ast.unparse(node) for node in code_cell_nodes(notebook_path) if isinstance(node, ast.Assign)]

    assert calls == [
        "modelling.quick_importance(model_df, target, method='rf')",
        "modelling.quick_importance(model_df, target, columns=features, method='rf')",
    ]
    assert "features = [name for name in model_df.columns if name not in [target, 'exit_survey_score']]" in assignments


# The sections of every notebook, in order, by their headings: the notebook script finds a section by its heading.
SECTION_HEADINGS = [
    "## Load the data",
    "## PII",
    "## Overview",
    "## Findings",
    "## Missing",
    "## Summaries",
    "## Correlations",
    "## Distributions",
    "## Dates",
    "## Target",
    "## Text",
    "## Quick models",
]

# What a pandas blank notebook's note says differently in the polars one, as (pandas, polars).
LIBRARY_WORDS = [("(pandas)", "(polars)"), ("pandas_eda", "polars_eda"), ("pd.", "pl.")]


@pytest.mark.parametrize("notebook_name", BLANK_NOTEBOOKS)
def test_blank_notebook_keeps_its_section_headings(notebook_name):
    lines = [line for note in cell_sources(NOTEBOOKS_DIR / notebook_name, "markdown") for line in note.splitlines()]
    headings = [line for line in lines if line.startswith("## ")]

    assert headings == SECTION_HEADINGS


@pytest.mark.parametrize("notebook_name", BLANK_NOTEBOOKS)
def test_first_note_of_a_blank_notebook_says_every_function_has_a_docstring(notebook_name):
    assert "help(eda." in cell_sources(NOTEBOOKS_DIR / notebook_name, "markdown")[0]


@pytest.mark.parametrize("notebook_name", BLANK_NOTEBOOKS)
def test_no_note_of_a_blank_notebook_names_a_docs_page_a_path_or_a_link(notebook_name):
    for note in cell_sources(NOTEBOOKS_DIR / notebook_name, "markdown"):
        for named in ["docs/", ".md", "](", "http"]:
            assert named not in note, f"{notebook_name}: a note names {named!r}: {note[:60]}"


@pytest.mark.parametrize("notebook_name", BLANK_NOTEBOOKS)
def test_no_note_of_a_blank_notebook_says_which_cells_skip_themselves(notebook_name):
    # The `if target is not None:` line of a cell says when it skips itself.
    for note in cell_sources(NOTEBOOKS_DIR / notebook_name, "markdown"):
        assert "skip" not in note.lower(), f"{notebook_name}: a note says what is skipped: {note[:60]}"


def test_each_note_of_the_pandas_blank_notebook_is_in_the_polars_one_but_for_the_library():
    # The polars notes may add lines of their own, such as on max_rows.
    pandas_notes = cell_sources(NOTEBOOKS_DIR / "pandas_blank.ipynb", "markdown")
    polars_notes = cell_sources(NOTEBOOKS_DIR / "polars_blank.ipynb", "markdown")

    assert len(pandas_notes) == len(polars_notes)
    for pandas_note, polars_note in zip(pandas_notes, polars_notes):
        for line in pandas_note.splitlines():
            for pandas_word, polars_word in LIBRARY_WORDS:
                line = line.replace(pandas_word, polars_word)
            assert line in polars_note.splitlines(), f"polars_blank.ipynb has no line {line!r}"


REPO_DIR = NOTEBOOKS_DIR.parent.parent


def repo_notebooks() -> list[Path]:
    """Every notebook of the repo that git does not ignore, committed or not, anywhere in the repo.

    Git lists them, so the git-ignored folders are left out: the HTML folder,
    whose executed notebooks keep their outputs, and Jupyter's checkpoints.
    """
    listed = subprocess.run(
        ["git", "-C", str(REPO_DIR), "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.ipynb"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [REPO_DIR / line for line in sorted(set(listed)) if (REPO_DIR / line).exists()]


REPO_NOTEBOOKS = repo_notebooks()


@pytest.mark.parametrize(
    "notebook_path", REPO_NOTEBOOKS, ids=[path.relative_to(REPO_DIR).as_posix() for path in REPO_NOTEBOOKS]
)
def test_notebook_holds_no_output_and_no_execution_count(notebook_path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    ran = [
        cell.get("id")
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and (cell["outputs"] or cell["execution_count"] is not None)
    ]

    assert ran == [], f"{notebook_path.name}: cells hold outputs; clear them with uv run python scripts/nb.py clear"


@pytest.mark.parametrize("file_name", ["pandas_demo.html", "pandas_demo.ipynb"])
def test_the_html_folder_is_git_ignored(file_name):
    # git check-ignore exits 0 when git ignores the path, whether or not the file exists.
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", str(NOTEBOOKS_DIR / "html" / file_name)],
        check=False,
        cwd=NOTEBOOKS_DIR.parent.parent,
    )

    assert result.returncode == 0, f"git does not ignore notebooks/eda/html/{file_name}"
