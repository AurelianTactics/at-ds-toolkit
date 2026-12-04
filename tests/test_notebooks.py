"""Every public EDA function is called in each of the four EDA notebooks.

The notebooks are read as JSON and never run. A function counts as called
when a code cell calls it as ``eda.<name>(...)``, the notebooks' import alias
for their library's package. Calls inside comments or strings do not count.
"""

import ast
import json
from pathlib import Path

import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

NOTEBOOKS_DIR = Path(__file__).parent.parent / "notebooks" / "eda"

NOTEBOOKS = [
    ("pandas_titanic.ipynb", pandas_eda),
    ("polars_titanic.ipynb", polars_eda),
    ("pandas_blank.ipynb", pandas_eda),
    ("polars_blank.ipynb", polars_eda),
]


def called_eda_functions(notebook_path: Path) -> set[str]:
    """Names of the functions called as ``eda.<name>(...)`` in the notebook's code cells.

    Lines starting with ``%`` (IPython magics such as ``%autoreload 2``) are
    dropped before each cell is parsed as Python.
    """
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    called = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        lines = [line for line in source.splitlines() if not line.lstrip().startswith("%")]
        for node in ast.walk(ast.parse("\n".join(lines))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "eda"
            ):
                called.add(node.func.attr)
    return called


@pytest.mark.parametrize(
    ("notebook_name", "package"), NOTEBOOKS, ids=[name for name, _ in NOTEBOOKS]
)
def test_notebook_calls_every_public_function(notebook_name, package):
    called = called_eda_functions(NOTEBOOKS_DIR / notebook_name)

    not_called = sorted(set(package.__all__) - called)

    assert not_called == []
