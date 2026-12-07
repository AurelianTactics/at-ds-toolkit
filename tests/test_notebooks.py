"""Every public EDA function is called in each of the four EDA notebooks.

The notebooks are read as JSON and never run. A function counts as called
when a code cell calls it as ``eda.<name>(...)``, the notebooks' import alias
for their library's package. Calls inside comments or strings do not count.

Each notebook also names its text columns in ``text_columns``, and every
section but the text section runs on ``no_text_df``, the dataset without them.
"""

import ast
import json
from pathlib import Path

import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

NOTEBOOKS_DIR = Path(__file__).parent.parent / "notebooks" / "eda"

NOTEBOOKS = [
    ("pandas_demo.ipynb", pandas_eda),
    ("polars_demo.ipynb", polars_eda),
    ("pandas_blank.ipynb", pandas_eda),
    ("polars_blank.ipynb", polars_eda),
]

TEXT_COLUMNS = [
    ("pandas_demo.ipynb", ["support_note"]),
    ("polars_demo.ipynb", ["support_note"]),
    ("pandas_blank.ipynb", []),
    ("polars_blank.ipynb", []),
]


def code_cell_nodes(notebook_path: Path) -> list[ast.AST]:
    """Every node of the Python in the notebook's code cells, cell by cell.

    Lines starting with ``%`` (IPython magics such as ``%autoreload 2``) are
    dropped before each cell is parsed as Python.
    """
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    nodes = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        lines = [line for line in source.splitlines() if not line.lstrip().startswith("%")]
        nodes.extend(ast.walk(ast.parse("\n".join(lines))))
    return nodes


def eda_calls(notebook_path: Path) -> list[ast.Call]:
    """The calls of the form ``eda.<name>(...)`` in the notebook's code cells, in order."""
    return [
        node
        for node in code_cell_nodes(notebook_path)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "eda"
    ]


def called_eda_functions(notebook_path: Path) -> set[str]:
    """Names of the functions called as ``eda.<name>(...)`` in the notebook's code cells."""
    return {call.func.attr for call in eda_calls(notebook_path)}


def assigned_values(notebook_path: Path, name: str) -> list:
    """The values assigned to the variable name in the notebook's code cells, read as Python literals."""
    return [
        ast.literal_eval(node.value)
        for node in code_cell_nodes(notebook_path)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]


@pytest.mark.parametrize(
    ("notebook_name", "package"), NOTEBOOKS, ids=[name for name, _ in NOTEBOOKS]
)
def test_notebook_calls_every_public_function(notebook_name, package):
    called = called_eda_functions(NOTEBOOKS_DIR / notebook_name)

    not_called = sorted(set(package.__all__) - called)

    assert not_called == []


@pytest.mark.parametrize(
    ("notebook_name", "text_columns"), TEXT_COLUMNS, ids=[name for name, _ in TEXT_COLUMNS]
)
def test_notebook_names_its_text_columns_once(notebook_name, text_columns):
    assert assigned_values(NOTEBOOKS_DIR / notebook_name, "text_columns") == [text_columns]


@pytest.mark.parametrize(
    ("notebook_name", "package"), NOTEBOOKS, ids=[name for name, _ in NOTEBOOKS]
)
def test_every_section_but_pii_and_text_runs_without_the_text_columns(notebook_name, package):
    # screen_pii runs on the whole dataset, and the text section on the dataset with its text columns.
    calls = [
        call
        for call in eda_calls(NOTEBOOKS_DIR / notebook_name)
        if call.func.attr != "screen_pii"
        and not getattr(package, call.func.attr).__module__.endswith(".text")
    ]

    first_arguments = {ast.unparse(call.args[0]) for call in calls}

    assert first_arguments == {"no_text_df"}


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
