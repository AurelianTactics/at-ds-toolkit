"""Treatment steps: for each step, one function that learns its values from the training rows and one that applies them.

The learned values of a step are a plain dict that can be written as JSON
(ADR 0006). Which features a step treats follows their dtype.
"""

import numpy as np
import pandas as pd

from ..eda.pandas_eda._helpers import (
    MISSING,
    OTHER,
    _assign_categorical_levels,
    _categorical_columns,
    _learn_categorical_levels,
    _numeric_columns,
    _top_counts,
)


def learn_treatment(training: pd.DataFrame, steps: list[str], treatment_settings: dict) -> list[dict]:
    """Learn the values of each treatment step in ``steps`` from the training rows, in order, and return them.

    ``training`` holds the training rows' features, and
    ``treatment_settings`` the steps' own settings, each under the step's
    name, as the experiment setting ``treatment_settings`` gives them; a
    step not in it takes its defaults. Each step learns from the training
    rows as the steps before it left them. Returns one dict
    per step, in order: ``{"step": name, "learned": learned values}``, as
    ``treatment.json`` holds them. An unknown step raises a ValueError.
    """
    learned_steps = []
    for step in steps:
        if step == "categories":
            learned = learn_categories(training)
        elif step == "impute":
            learned = learn_impute(training)
        elif step == "scale":
            learned = learn_scale(training)
        elif step == "one_hot":
            learned = learn_one_hot(training, **treatment_settings.get("one_hot", {}))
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
    if step == "impute":
        return apply_impute(rows, learned)
    if step == "scale":
        return apply_scale(rows, learned)
    if step == "one_hot":
        return apply_one_hot(rows, learned)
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


# --- impute ------------------------------------------------------------------


def learn_impute(training: pd.DataFrame) -> dict:
    """Learn each numeric feature's median in the training rows and return them as ``{feature: median}``.

    The numeric features are the integer and float columns of
    ``training``; the string, category and boolean ones are left out. A
    median skips the missing values. The medians are plain Python floats,
    so the dict can be written as JSON.
    """
    return {name: float(training[name].median()) for name in _numeric_columns(training)}


def apply_impute(rows: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """Return a copy of any rows in which each learned feature's missing values are filled with its learned median.

    ``learned`` is what ``learn_impute`` returned. Other columns, and the
    values that are not missing, are left as they were.
    """
    treated = rows.copy()
    for name, median in learned.items():
        treated[name] = rows[name].fillna(median)
    return treated


# --- scale -------------------------------------------------------------------


def learn_scale(training: pd.DataFrame) -> dict:
    """Learn each numeric feature's mean and standard deviation in the training rows: ``{feature: {"mean", "std"}}``.

    The numeric features are the integer and float columns of
    ``training``; the string, category and boolean ones are left out. Both
    skip the missing values, and the standard deviation is the one of the
    rows themselves (dividing by their count, not by one less), as
    scikit-learn's ``StandardScaler`` has it. The values are plain Python
    floats, so the dict can be written as JSON. A feature with one value in
    the training rows, or none, has no spread to standardise by, and raises
    a ValueError naming it.
    """
    learned = {}
    for name in _numeric_columns(training):
        std = float(training[name].std(ddof=0))
        if not std > 0:
            raise ValueError(
                f"Feature {name!r} has one value in the training rows, or none, so the scale step cannot standardise it."
            )
        learned[name] = {"mean": float(training[name].mean()), "std": std}
    return learned


def apply_scale(rows: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """Return a copy of any rows in which each learned feature is standardised: (value - mean) / std.

    ``learned`` is what ``learn_scale`` returned, so a value's distance
    from the training rows' mean is counted in their standard deviations.
    A missing value stays missing. Other columns are left as they were.
    """
    treated = rows.copy()
    for name, values in learned.items():
        treated[name] = (rows[name] - values["mean"]) / values["std"]
    return treated


# --- one_hot -----------------------------------------------------------------


def learn_one_hot(training: pd.DataFrame, top_n: int = 10) -> dict:
    """Learn each categorical feature's top levels in the training rows and return them as ``{feature: [level, ...]}``.

    The categorical features are the string, category and boolean columns
    of ``training``; the numeric ones are left out. A feature's top levels
    are its ``top_n`` most frequent values in the training rows, most
    frequent first, equal counts going to the value whose text sorts
    first, by the EDA level rules; a missing value is not one. They are
    plain Python values, so the dict can be written as JSON. Two top levels
    of one feature whose text is the same, such as the number 1 and the
    text "1", would name the same column, and raise a ValueError naming the
    feature, as does a value that is one of the labels ``(other)`` and
    ``(missing)``.
    """
    learned = {}
    for name in _categorical_columns(training):
        top = _learn_categorical_levels(training[name], top_n)["top"]
        texts = [str(level) for level in top]
        for text in texts:
            if texts.count(text) > 1:
                raise ValueError(
                    f"Feature {name!r} has two top levels whose text is {text!r}, so the one_hot step cannot "
                    "name a column for each."
                )
        learned[name] = top
    return learned


def apply_one_hot(rows: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """Return any rows with each learned feature turned into 0/1 columns, one for each of its levels.

    ``learned`` is what ``learn_one_hot`` returned. A feature's columns
    stand in its place, named ``feature=level``: one for each top level,
    then ``feature=(other)`` and ``feature=(missing)``. Each row has a 1 in
    the column of its level and 0 in the others, by the EDA level rules: a
    value that is not a top level, a value the training rows never had
    among them, is ``(other)``, and a missing value is ``(missing)``. Every
    rows given get the same columns, whatever levels they hold. Other
    columns are left as they were, and so are the rows given.
    """
    columns = {}
    for name in rows.columns:
        if name not in learned:
            columns[name] = rows[name]
            continue
        places, order = _assign_categorical_levels(rows[name], {"kind": "categorical", "top": learned[name]})
        texts = pd.Series([str(order[place]) for place in places], index=rows.index)
        for level in [*learned[name], OTHER, MISSING]:
            columns[f"{name}={level}"] = (texts == str(level)).astype("int64")
    return pd.DataFrame(columns, index=rows.index)
