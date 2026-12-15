"""A project's functions: look up the functions a settings file names in the project's one Python file, and apply them."""

import importlib.util
import inspect
from pathlib import Path

import pandas as pd

# The project's one Python file, in the project folder: its treatment and feature functions.
PROJECT_FUNCTIONS_FILE = "functions.py"


def apply_project_functions(df: pd.DataFrame, project_folder: str | Path, names: list[str]) -> pd.DataFrame:
    """Apply the project's functions called ``names`` to ``df``, in order, and return the result.

    Each function is looked up by name in the project's one Python file,
    ``functions.py`` in ``project_folder``, and all of them are looked up
    before the first is applied. Each takes a DataFrame and returns a
    DataFrame, and each is given what the one before it returned. A line
    for each function, with the rows and columns it returned, is printed.

    A name that is not a function of the file raises a ValueError, and a
    function that returns something other than a DataFrame a TypeError,
    each one line that names it.
    """
    functions = _project_functions(project_folder, names)
    for name, function in zip(names, functions):
        result = function(df)
        if not isinstance(result, pd.DataFrame):
            raise TypeError(f"Function {name!r} must return a DataFrame, not {type(result).__name__}.")
        print(
            f"Applied {name}: {len(df):,} rows and {df.shape[1]} columns in, {len(result):,} and {result.shape[1]} out."
        )
        df = result
    return df


def _project_functions(project_folder: str | Path, names: list[str]) -> list:
    """The functions called names in the project's functions.py, in order; a ValueError names the first not there."""
    path = Path(project_folder) / PROJECT_FUNCTIONS_FILE
    if not path.is_file():
        raise ValueError(f"The project has no {PROJECT_FUNCTIONS_FILE}: {path} is not a file.")
    spec = importlib.util.spec_from_file_location("project_functions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    in_file = {name: value for name, value in vars(module).items() if inspect.isfunction(value)}
    for name in names:
        if name not in in_file:
            raise ValueError(f"Function {name!r} is not in the project's {PROJECT_FUNCTIONS_FILE} ({path}).")
    return [in_file[name] for name in names]
