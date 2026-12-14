"""Treatment steps: for each step, one function that learns its values from the training rows and one that applies them.

The learned values of a step are a plain dict that can be written as JSON
(ADR 0006). Which features a step treats follows their dtype.
"""

import numpy as np
import pandas as pd

from ..eda.pandas_eda._helpers import _categorical_columns, _top_counts


def learn_treatment(training: pd.DataFrame, steps: list[str]) -> list[dict]:
    """Learn the values of each treatment step in ``steps`` from the training rows, in order, and return them.

    ``training`` holds the training rows' features. Each step learns from
    the training rows as the steps before it left them. Returns one dict
    per step, in order: ``{"step": name, "learned": learned values}``, as
    ``treatment.json`` holds them. An unknown step raises a ValueError.
    """
    learned_steps = []
    for step in steps:
        if step == "categories":
            learned = learn_categories(training)
        else:
            raise ValueError(f"Unknown treatment step {step!r}.")
        learned_steps.append({"step": step, "learned": learned})
        training = _apply_step(training, step, learned)
    return learned_steps


def apply_treatment(rows: pd.DataFrame, learned_steps: list[dict]) -> pd.DataFrame:
    """Return any rows with every learned treatment step applied, in order; the rows given are left as they were.

    ``learned_steps`` is what ``learn_treatment`` returned.
    """
    for learned_step in learned_steps:
        rows = _apply_step(rows, learned_step["step"], learned_step["learned"])
    return rows


def _apply_step(rows: pd.DataFrame, step: str, learned: dict) -> pd.DataFrame:
    """Return the rows with one treatment step's learned values applied. An unknown step raises a ValueError."""
    if step == "categories":
        return apply_categories(rows, learned)
    raise ValueError(f"Unknown treatment step {step!r}.")


# --- categories --------------------------------------------------------------


def learn_categories(training: pd.DataFrame) -> dict:
    """Learn each categorical feature's levels from the training rows and return them as ``{feature: [level, ...]}``.

    The categorical features are the string, category and boolean columns
    of ``training``; the numeric ones are left out. A feature's levels are
    every value its training rows hold, most frequent first, equal counts
    going to the value whose text sorts first. A missing value is not a
    level. The levels are plain Python values (a boolean feature's are True
    and False), so the dict can be written as JSON.
    """
    return {
        name: [_plain(level) for level in _top_counts(training[name], top_n=len(training)).index]
        for name in _categorical_columns(training)
    }


def apply_categories(rows: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """Return a copy of any rows in which each learned feature is a pandas category of its learned levels.

    ``learned`` is what ``learn_categories`` returned. A feature's
    categories are exactly its learned levels, in their order, so a level
    means the same to the model in every row set. A value the training rows
    never had becomes missing and raises nothing, as does a missing value.
    Other columns are left as they were.
    """
    treated = rows.copy()
    for name, levels in learned.items():
        treated[name] = pd.Categorical(rows[name], categories=levels)
    return treated


def _plain(value):
    """The value as a plain Python value: a numpy scalar, such as numpy's True, becomes its Python equal."""
    if isinstance(value, np.generic):
        return value.item()
    return value
