"""Treatment steps: for each step, one function that learns its values from the training rows and one that applies them.

The learned values of a step are a plain dict that can be written as JSON
(ADR 0006). Which features a step treats follows their dtype.
"""

import re

import numpy as np
import pandas as pd

from ..eda.pandas_eda._helpers import (
    MISSING,
    OTHER,
    _assign_categorical_levels,
    _assign_levels,
    _categorical_columns,
    _check_no_reserved_labels,
    _learn_categorical_levels,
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
    a step's name to its own settings, as the resolved settings'
    ``treatment_settings`` give them: every setting of each listed step
    that takes any, its defaults filled (ADR 0007). Each step learns from the training rows as the steps before it left
    them, and the scale step leaves alone the 0/1 columns an earlier
    one_hot step made. Returns one dict per step, in order,
    ``{"step": name, "learned": learned values}``, as ``treatment.json``
    holds them. An unknown step raises a ValueError.
    """
    learned_steps = []
    one_hot_columns = []
    for step in steps:
        if step == "categories":
            learned = learn_categories(training)
        elif step == "impute":
            learned = learn_impute(training)
        elif step == "scale":
            learned = learn_scale(training, one_hot_columns)
        elif step == "one_hot":
            learned = learn_one_hot(training, treatment_settings["one_hot"]["top_n"])
            one_hot_columns += one_hot_step_columns(learned)
        elif step == "woe":
            woe = treatment_settings["woe"]
            learned = learn_woe(training, target, woe["n_buckets"], woe["top_n"], woe["edges"])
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
    and False), so the dict can be written as JSON. A value whose text is
    one of the labels of the level rules, such as ``(other)``, raises a
    ValueError naming the feature and the value. So do two levels whose
    text is the same, such as the number 1 and the text "1": each level's
    category is its text (``apply_categories``), so they would be one.
    """
    learned = {}
    for name in _categorical_columns(training):
        _check_no_reserved_labels(training[name])
        levels = [_plain(level) for level in _top_counts(training[name], top_n=len(training)).index]
        _check_level_texts(name, levels, "categories")
        learned[name] = levels
    return learned


def apply_categories(rows: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """Return a copy of any rows in which each learned feature is a pandas category of its learned levels, then ``(other)``.

    ``learned`` is what ``learn_categories`` returned. A feature's
    categories are its learned levels' text, in their order, then
    ``(other)``, so a level means the same to the model in every row set;
    each value becomes its text too, as ``True`` becomes ``"True"``. The
    Snowflake Model Registry takes a category column only when its
    categories are text. A value the training rows never had becomes
    ``(other)``, a category the model knows, and raises nothing; a missing
    value stays missing. Other columns are left as they were.
    """
    treated = rows.copy()
    for name, levels in learned.items():
        texts = rows[name].astype(object).map(str).where(rows[name].notna())
        categories = pd.Categorical(texts, categories=[*(str(level) for level in levels), OTHER])
        # A value that is not one of the categories gets no code (-1), as a missing value does.
        unseen = (categories.codes == -1) & rows[name].notna().to_numpy()
        categories[unseen] = OTHER
        treated[name] = categories
    return treated


# --- woe ---------------------------------------------------------------------


def learn_woe(training: pd.DataFrame, target: pd.Series, n_buckets: int, top_n: int, edges: dict) -> dict:
    """Learn each feature's levels, the WoE of each level and the feature's IV from the training rows, and return them.

    ``training`` holds the training rows' features and ``target`` their 0/1
    target, with the same index. Every feature is treated. Its levels follow
    the EDA level rules, learned from the training rows: a numeric
    feature's distinct values, or its equal-frequency buckets, and any
    other feature's top levels, then ``(other)`` and ``(missing)`` when the
    training rows have them. ``n_buckets``, ``top_n`` and ``edges`` are the
    step's own settings under ``treatment_settings``: the most buckets of a
    numeric feature, the most top levels of any other feature, and a
    mapping of a numeric feature to its bucket edges, used in place of the
    learned ones, which may be empty. A feature named in ``edges`` that is
    not a numeric feature raises a ValueError. So do two levels of a feature
    whose text is the same, such as the number 1 and the text "1", naming
    the feature and not the text: each level's WoE is kept by its text, so
    they would share one.

    The WoE and the IV are worked out as ``woe_table`` works them out, the
    half-row rule included. Returns ``{feature: {"levels": ..., "woe":
    {level: WoE}, "iv": IV}}``: the learned levels as the level rules hold
    them, each level's WoE by its text, in level order, and the feature's
    IV, the sum of its levels' IV parts. A level with no training rows (an
    empty bucket) has no WoE, written as None. All are plain Python values,
    so the dict can be written as JSON.
    """
    _check_woe_edges(training, edges)
    n_positive = int(target.sum())
    learned = {}
    for name in training.columns:
        if name in edges:
            levels = {"rule": "buckets", "edges": [float(edge) for edge in edges[name]]}
        else:
            levels = _learn_levels(training, name, top_n, n_buckets)
        places, order = _assign_levels(training[name], levels)
        _check_level_texts(name, order, "woe")
        counts = _level_counts(target, places, order)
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
        woe_by_place = {place: level_woe(feature["woe"], str(level)) for place, level in enumerate(order)}
        treated[name] = places.map(woe_by_place).astype("float64")
    return treated


def level_woe(woe: dict, level: str) -> float:
    """Return the WoE the woe step gives the rows of a level, by its text, from one feature's learned ``woe``.

    A level with a WoE gets it. A level the training rows never had, such as
    ``(missing)`` when they had no missing value, gets the WoE of
    ``(other)`` when the feature has that level, and 0, no evidence, when
    it has not; so does a level with no WoE (an empty bucket).
    """
    if woe.get(level) is not None:
        return woe[level]
    return woe.get(OTHER) or 0.0


def _check_woe_edges(training: pd.DataFrame, edges: dict) -> None:
    """Raise a ValueError naming the first feature of edges that is not a numeric feature of the training rows."""
    numeric = _numeric_columns(training)
    for name in edges:
        if name not in numeric:
            raise ValueError(f"Setting 'treatment_settings.woe.edges' gives edges for {name!r}, not a numeric feature.")


def _check_level_texts(name: str, levels: list, step: str) -> None:
    """Raise a ValueError naming the feature, and not the text, when two of its levels have the same text.

    ``step`` is the step that learned the levels, ``"categories"`` or
    ``"woe"``, and says in the message what the two levels would break. The
    categories step makes each level's text a category, and the woe step
    keeps each level's WoE by its text, so two such levels, such as the
    number 1 and the text "1", would be one category or share one WoE. The
    message quotes no level, as no error of the toolkit quotes a value of
    the data (ADR 0009).
    """
    cannot = {"categories": "make a category of each", "woe": "give each its own WoE"}[step]
    seen = set()
    for level in levels:
        text = str(level)
        if text in seen:
            raise ValueError(
                f"Feature {name!r} has two levels whose text is the same, so the {step} step cannot {cannot}."
            )
        seen.add(text)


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


def learn_scale(training: pd.DataFrame, one_hot_columns: list[str]) -> dict:
    """Learn each numeric feature's mean and standard deviation in the training rows: ``{feature: {"mean", "std"}}``.

    The numeric features are the integer and float columns of
    ``training``; the string, category and boolean ones are left out, and
    so are ``one_hot_columns``, the 0/1 columns an earlier one_hot step
    made, which the scale step leaves as they were. Both
    skip the missing values, and the standard deviation is the one of the
    rows themselves (dividing by their count, not by one less), as
    scikit-learn's ``StandardScaler`` has it. The values are plain Python
    floats, so the dict can be written as JSON. A feature with one value in
    the training rows, or none, has no spread to standardise by, and raises
    a ValueError naming it.
    """
    learned = {}
    for name in _numeric_columns(training):
        if name in one_hot_columns:
            continue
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


def learn_one_hot(training: pd.DataFrame, top_n: int) -> dict:
    """Learn each categorical feature's top levels in the training rows and return them as ``{feature: [level, ...]}``.

    The categorical features are the string, category and boolean columns
    of ``training``; the numeric ones are left out. A feature's top levels
    are its ``top_n`` most frequent values in the training rows, most
    frequent first, equal counts going to the value whose text sorts
    first, by the EDA level rules; a missing value is not one. They are
    plain Python values, so the dict can be written as JSON. A value that
    is one of the labels ``(other)`` and ``(missing)`` raises a ValueError.
    So does a column name the step would give twice (``check_one_hot_columns``).
    """
    learned = {}
    for name in _categorical_columns(training):
        learned[name] = _learn_categorical_levels(training[name], top_n)["top"]
    check_one_hot_columns(training.columns, learned)
    return learned


def one_hot_column_name(feature: str, level) -> str:
    """Return the name of the one_hot step's column for ``level`` of ``feature``: a plain Snowflake name.

    A top level's column is ``feature_level``, with the level's text in
    lower case and any character but a letter, a digit or an underscore
    made an underscore, as ``tenure_band_1_2_years`` for the level
    ``1-2 Years``. The column of ``(other)`` is ``feature__other``, and
    that of ``(missing)`` ``feature__missing``: with two underscores, so a
    level named other or missing keeps a column of its own. The Snowflake
    Model Registry takes only plain names as a model's features.
    """
    if level == OTHER:
        return f"{feature}__other"
    if level == MISSING:
        return f"{feature}__missing"
    return f"{feature}_{re.sub(r'[^a-z0-9_]', '_', str(level).lower())}"


def _feature_one_hot_columns(feature: str, levels: list) -> list[tuple]:
    """Return one feature's one_hot columns as ``(level, column name)`` pairs, in the order the step makes them.

    ``levels`` are the feature's learned top levels. There is one column
    for each top level, then one for ``(other)`` and one for
    ``(missing)``, each named by ``one_hot_column_name``.
    """
    return [(level, one_hot_column_name(feature, level)) for level in [*levels, OTHER, MISSING]]


def one_hot_step_columns(learned: dict) -> list[str]:
    """Return the names of every 0/1 column the one_hot step makes, from what ``learn_one_hot`` learned.

    Each feature's columns are those ``apply_one_hot`` gives it: one for
    each top level, then those of ``(other)`` and ``(missing)``.
    """
    columns = []
    for name, levels in learned.items():
        columns += [column for _, column in _feature_one_hot_columns(name, levels)]
    return columns


def check_one_hot_columns(columns, learned: dict) -> None:
    """Raise a ValueError naming the first two columns the one_hot step would give the same name, with case ignored.

    ``columns`` are the columns of the rows, and ``learned`` what
    ``learn_one_hot`` learned. The columns after the step are each
    feature's one-hot columns (``one_hot_column_name``) and every other column
    as it was. Two of them would be one column: two levels whose text
    is the same, as the number 1 and the text "1", or that differ only in
    case, since Snowflake reads a plain name in upper case; a level's
    column and another column of that name; or the columns of two
    features, as the level ``c`` of ``a_b`` and the level ``b_c`` of ``a``.
    The message names a level's column by its feature, as ``a level of
    'plan'``, and quotes neither the level nor the name made from it, as no
    error of the toolkit quotes a value of the data (ADR 0009).
    """
    seen = {}
    for name in columns:
        if name in learned:
            columns_after = []
            for level, column in _feature_one_hot_columns(name, learned[name]):
                if level in [OTHER, MISSING]:
                    columns_after.append((column, f"the label {level} of {name!r}"))
                else:
                    columns_after.append((column, f"a level of {name!r}"))
        else:
            columns_after = [(name, f"the column {name!r}")]
        for column, description in columns_after:
            key = column.upper()
            if key in seen:
                raise ValueError(
                    "The one_hot step would give two columns the same name, with case ignored: "
                    f"{seen[key]} and {description}."
                )
            seen[key] = description


def apply_one_hot(rows: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """Return any rows with each learned feature turned into 0/1 columns, one for each of its levels.

    ``learned`` is what ``learn_one_hot`` returned. A feature's columns
    stand in its place, named by ``one_hot_column_name``: one for each top
    level, as ``plan_basic``, then ``plan__other`` and ``plan__missing``. Each row has a 1 in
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
        places, order = _assign_categorical_levels(rows[name], {"rule": "categorical", "top": learned[name]})
        text_by_place = {place: str(level) for place, level in enumerate(order)}
        texts = places.map(text_by_place)
        for level, column in _feature_one_hot_columns(name, learned[name]):
            columns[column] = (texts == str(level)).astype("int64")
    return pd.DataFrame(columns, index=rows.index)
