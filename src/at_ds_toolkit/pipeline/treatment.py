"""Treatment steps: for each step, one function that learns its values from the training rows and one that applies them.

The learned values of a step are a plain dict that can be written as JSON
(ADR 0006). Which features a step treats follows their dtype.
"""

import numpy as np
import pandas as pd

from ..eda.pandas_eda._helpers import (
    OTHER,
    _assign_levels,
    _categorical_columns,
    _learn_levels,
    _level_counts,
    _numeric_columns,
    _top_counts,
)
from ..eda.pandas_eda.target import _woe_and_iv_part


def learn_treatment(
    training: pd.DataFrame, steps: list[str], target: pd.Series, treatment_settings: dict
) -> list[dict]:
    """Learn the values of each treatment step in ``steps`` from the training rows, in order, and return them.

    ``training`` holds the training rows' features and ``target`` their 0/1
    target, which the ``woe`` step learns from. ``treatment_settings`` maps
    a step's name to its own settings. Each step learns from the training
    rows as the steps before it left them. Returns one dict per step, in
    order: ``{"step": name, "learned": learned values}``, as
    ``treatment.json`` holds them. An unknown step raises a ValueError.
    """
    learned_steps = []
    for step in steps:
        if step == "categories":
            learned = learn_categories(training)
        elif step == "woe":
            learned = learn_woe(training, target, treatment_settings.get("woe", {}))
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
    if step == "woe":
        return apply_woe(rows, learned)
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


# --- woe ---------------------------------------------------------------------


def learn_woe(training: pd.DataFrame, target: pd.Series, settings: dict) -> dict:
    """Learn each feature's levels, the WoE of each level and the feature's IV from the training rows, and return them.

    ``training`` holds the training rows' features and ``target`` their 0/1
    target, with the same index. Every feature is treated. Its levels follow
    the EDA level rules, learned from the training rows: a numeric
    feature's distinct values, or its equal-frequency buckets, and any
    other feature's top levels, then ``(other)`` and ``(missing)`` when the
    training rows have them. ``settings``, the step's own settings under
    ``treatment_settings``, may give ``n_buckets`` and ``top_n`` (10 each
    when not given), and ``edges``, a mapping of a numeric feature to its
    bucket edges, used in place of the learned ones. A feature named in
    ``edges`` that is not a numeric feature raises a ValueError.

    The WoE and the IV are worked out as ``woe_table`` works them out, the
    half-row rule included. Returns ``{feature: {"levels": ..., "woe":
    {level: WoE}, "iv": IV}}``: the learned levels as the level rules hold
    them, each level's WoE by its text, in level order, and the feature's
    IV, the sum of its levels' IV parts. A level with no training rows (an
    empty bucket) has no WoE, written as None. All are plain Python values,
    so the dict can be written as JSON.
    """
    n_buckets, top_n = settings.get("n_buckets", 10), settings.get("top_n", 10)
    edges = settings.get("edges", {})
    _check_woe_edges(training, edges)
    learned = {}
    for name in training.columns:
        if name in edges:
            levels = {"kind": "buckets", "edges": [float(edge) for edge in edges[name]]}
        else:
            levels = _learn_levels(training, name, top_n, n_buckets)
        places, order = _assign_levels(training[name], levels)
        counts = _level_counts(target, places, order)
        n_positive = int(target.sum())
        table = _woe_and_iv_part(counts, n_positive, len(target) - n_positive)
        learned[name] = {
            "levels": levels,
            "woe": {level: (None if pd.isna(woe) else float(woe)) for level, woe in table["woe"].items()},
            "iv": float(table["iv_part"].sum()),
        }
    return learned


def apply_woe(rows: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """Return a copy of any rows in which each learned feature is replaced by the WoE of the row's level.

    ``learned`` is what ``learn_woe`` returned. Each row is given its level
    from the feature's learned levels, by the EDA level rules: a value that
    is not a learned top level or distinct value is ``(other)``, a missing
    value is ``(missing)``, and a number outside the bucket edges goes to
    the nearest end bucket. A level the training rows never had gets the
    WoE of ``(other)`` when the feature has that level, and 0, no evidence,
    when it has not; so does a level with no WoE (an empty bucket). Other
    columns are left as they were.
    """
    treated = rows.copy()
    for name, feature in learned.items():
        places, order = _assign_levels(rows[name], feature["levels"])
        woe = feature["woe"]
        unseen = woe.get(OTHER) or 0.0
        level_woe = [woe.get(str(level)) for level in order]
        level_woe = [unseen if value is None else value for value in level_woe]
        treated[name] = places.map(dict(enumerate(level_woe))).astype("float64")
    return treated


def _check_woe_edges(training: pd.DataFrame, edges: dict) -> None:
    """Raise a ValueError naming the first feature of edges that is not a numeric feature of the training rows."""
    numeric = _numeric_columns(training)
    for name in edges:
        if name not in numeric:
            raise ValueError(f"Setting 'treatment_settings.woe.edges' gives edges for {name!r}, not a numeric feature.")


def _plain(value):
    """The value as a plain Python value: a numpy scalar, such as numpy's True, becomes its Python equal."""
    if isinstance(value, np.generic):
        return value.item()
    return value
