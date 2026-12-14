"""The pipeline package lists its public functions in __all__, and only its Snowflake module imports Snowflake."""

import ast
import inspect
from pathlib import Path

from at_ds_toolkit import pipeline

PIPELINE_DIR = Path(pipeline.__file__).parent

# The one module of the package that may import Snowflake (ADR 0005).
SNOWFLAKE_MODULE = "snowflake.py"


def imported_packages(module: Path) -> list[str]:
    """The top-level names of the packages the module imports, such as ``"pandas"``; relative imports left out."""
    names = []
    for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.append(node.module.split(".")[0])
    return names


def test_all_lists_exactly_the_functions_the_package_offers():
    offered = [name for name, value in vars(pipeline).items() if inspect.isfunction(value) and not name.startswith("_")]

    assert sorted(pipeline.__all__) == sorted(offered)


def test_no_module_but_the_snowflake_module_imports_snowflake():
    modules = [module for module in sorted(PIPELINE_DIR.rglob("*.py")) if module.name != SNOWFLAKE_MODULE]

    assert modules
    assert [module.name for module in modules if "snowflake" in imported_packages(module)] == []
