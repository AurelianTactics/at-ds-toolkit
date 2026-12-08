"""Every public EDA and modelling function is called in each of the four EDA notebooks.

The notebooks are read as JSON and never run. A function counts as called
when a code cell calls it as ``eda.<name>(...)``, the notebooks' import alias
for their library's package, or ``modelling.<name>(...)`` for the modelling
package. Calls inside comments or strings do not count.

Each notebook's settings cell leaves ``text_columns``, ``key_columns`` and
``date_column`` as None, so the guess of ``guess_column_kinds`` is used: one
cell fills them with ``settings_from_guess``, which takes ``kinds``, the table
of the guess. The polars notebooks set ``max_rows`` once and pass it to every
function that samples. ``screen_pii`` and ``guess_column_kinds`` run on ``data_df``, the
whole screened dataset, the text section on ``data_df`` too, with its text
columns, and every other EDA section on ``no_text_df``, the dataset without
them. The last section, Quick models, runs on ``model_df``, which one call
of ``quick_models_data`` makes from ``no_text_df``: the dataset without its
keys and date columns, and without its PII columns when the
``drop_pii_from_models`` setting is True, a pandas sample in the polars
notebooks.
The settings cell sets ``downcast = True``, and ``no_text_df`` is downcast as
it is made, only when that setting is True. It sets ``drop_pii_from_models =
False``, so the quick models see the masked PII columns unless the owner says.

No notebook under the notebooks folder, the git-ignored HTML folder apart,
holds an output or an execution count: notebooks are committed without them.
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

# The functions that run on the whole screened dataset.
ON_THE_WHOLE_DATASET = {"screen_pii", "guess_column_kinds"}

# The functions that run on the table of guess_column_kinds, not on a dataset.
ON_THE_KINDS = {"settings_from_guess"}


def code_cell_trees(notebook_path: Path) -> list[ast.Module]:
    """The Python of each of the notebook's code cells, parsed, in order.

    Lines starting with ``%`` (IPython magics such as ``%autoreload 2``) are
    dropped before each cell is parsed as Python.
    """
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    trees = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        lines = [line for line in source.splitlines() if not line.lstrip().startswith("%")]
        trees.append(ast.parse("\n".join(lines)))
    return trees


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


def names_in(node: ast.AST) -> set[str]:
    """The variable names used anywhere in node."""
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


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

    for name in ["text_columns", "key_columns", "date_column"]:
        assert name in values, f"the settings cell does not set {name}"
        assert ast.literal_eval(values[name]) is None, f"{name} is not None"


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
        if name in ON_THE_WHOLE_DATASET:
            right = ast.unparse(first_argument) == "data_df"
        elif name in ON_THE_KINDS:
            right = ast.unparse(first_argument) == "kinds"
        elif getattr(package, name).__module__.endswith(".text"):
            # The text section may filter the rows first, e.g. data_df[data_df[target] == 1].
            right = "data_df" in names_in(first_argument) and "no_text_df" not in names_in(first_argument)
        else:
            # Every other EDA section, and quick_models_data, which makes model_df from no_text_df.
            right = ast.unparse(first_argument) == "no_text_df"
        if not right:
            wrong.append(ast.unparse(call))

    assert wrong == []


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_settings_cell_downcasts_by_default(notebook_name):
    values = settings(NOTEBOOKS_DIR / notebook_name)

    assert "downcast" in values, "the settings cell does not set downcast"
    assert ast.literal_eval(values["downcast"]) is True


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_no_text_df_is_downcast_as_it_is_made_only_when_the_setting_is_true(notebook_name):
    trees = code_cell_trees(NOTEBOOKS_DIR / notebook_name)
    [cell] = [tree for tree in trees if "no_text_df" in assignments(tree)]
    statements = [ast.unparse(statement) for statement in cell.body]
    downcast_calls = [call for call in eda_calls(NOTEBOOKS_DIR / notebook_name) if call.func.attr == "downcast"]

    # The cell drops the text columns, then downcasts what is left, so a text
    # column is never made a category.
    assert len(statements) == 2
    assert statements[0].startswith("no_text_df = data_df.drop(")
    assert statements[1] == "if downcast:\n    no_text_df = eda.downcast(no_text_df)"
    assert len(downcast_calls) == 1


@pytest.mark.parametrize("notebook_name", [name for name, _ in NOTEBOOKS])
def test_settings_are_filled_from_the_guess_by_one_call(notebook_name):
    trees = code_cell_trees(NOTEBOOKS_DIR / notebook_name)
    [cell] = [tree for tree in trees if "settings_from_guess" in ast.unparse(tree)]

    assert [ast.unparse(statement) for statement in cell.body] == [
        "text_columns, keys, date_column = eda.settings_from_guess(kinds, text_columns, key_columns, date_column)"
    ]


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
    arguments = "no_text_df, kinds, keys, date_column, pii_columns, drop_pii=drop_pii_from_models"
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

    assert "eda.target_rate_by_segment(no_text_df, target, 'channel', columns=['offer'])" in calls


@pytest.mark.parametrize("notebook_name", ["pandas_demo.ipynb", "polars_demo.ipynb"])
def test_demo_notebook_runs_quick_importance_with_and_without_the_leaked_column(notebook_name):
    # Once with exit_survey_score, to show the leakage line, and once on
    # every other feature.
    notebook_path = NOTEBOOKS_DIR / notebook_name
    calls = [ast.unparse(call) for call in modelling_calls(notebook_path) if call.func.attr == "quick_importance"]
    assignments = [ast.unparse(node) for node in code_cell_nodes(notebook_path) if isinstance(node, ast.Assign)]

    assert calls == [
        "modelling.quick_importance(model_df, target)",
        "modelling.quick_importance(model_df, target, columns=features)",
    ]
    assert "features = [name for name in model_df.columns if name not in [target, 'exit_survey_score']]" in assignments


# Every notebook under the notebooks folder but those in the git-ignored folders:
# the HTML folder, whose executed notebooks keep their outputs, and Jupyter's checkpoints.
REPO_NOTEBOOKS = [
    path
    for path in sorted(NOTEBOOKS_DIR.parent.rglob("*.ipynb"))
    if not path.is_relative_to(NOTEBOOKS_DIR / "html") and ".ipynb_checkpoints" not in path.parts
]


@pytest.mark.parametrize(
    "notebook_path", REPO_NOTEBOOKS, ids=[path.relative_to(NOTEBOOKS_DIR.parent).as_posix() for path in REPO_NOTEBOOKS]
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
