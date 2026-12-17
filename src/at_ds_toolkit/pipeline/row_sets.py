"""Row sets: assign each row of an experiment to the training, validation or test rows (ADR 0004)."""

import hashlib

import numpy as np
import pandas as pd

from ..eda.pandas_eda._helpers import _check_columns_exist

# The names of the row sets, in the order the record lists them: the test rows, which a model is judged by, first.
# Assigning rows to row sets does not read this order (ADR 0004).
ROW_SETS = ["test", "training", "validation"]


def assign_row_sets(df: pd.DataFrame, split: dict, key: str, date: str | None = None) -> pd.Series:
    """Return the row set of each row of ``df``: ``"training"``, ``"validation"``, ``"test"``, or None when left out.

    ``split`` is the experiment's ``split`` settings, ``key`` its key and
    ``date`` its date column, which only ``method: dates`` reads.

    With ``method: random``, each row's value in the column ``split["by"]``,
    or in the key when ``by`` is not given, is hashed with ``split["seed"]``
    into a number from 0 to 1 (see ``_hash_numbers``). A number below
    ``test_rate`` makes a test row; one below ``test_rate + (1 - test_rate)
    * validation_rate`` a validation row, so the validation rate is a share
    of the rows that are not test rows; the rest are training rows. The
    shares are near the rates, not exactly them, and the rows of one value
    always share a row set, whatever the order of the rows and whatever
    other rows are present. No row is left out.

    With ``method: dates``, a row whose day in the ``date`` column falls in
    the ``train`` range is a training row, and one in the ``test`` range a
    test row; a range is a list of its first and last day, and includes
    both. ``validation`` is a third range, or ``"sample"``: then the rows of
    the training range are hashed as above, and a number below
    ``validation_rate`` makes a validation row. A row in no range, or with
    a missing date, is left out: its row set is None.

    Returns a Series named ``row_set``, with ``df``'s index. A column read
    that is not in ``df``, a hashed column with a missing value in the rows
    it hashes, or a date column that is not a datetime64 column, raises a
    ValueError.
    """
    if split["method"] == "dates":
        return _row_sets_by_dates(df, split, key, date)
    numbers = _hash_numbers(df, split, key)
    validation_end = split["test_rate"] + (1 - split["test_rate"]) * split["validation_rate"]
    row_sets = pd.Series("training", index=df.index, name="row_set")
    row_sets[numbers < validation_end] = "validation"
    row_sets[numbers < split["test_rate"]] = "test"
    return row_sets


def _row_sets_by_dates(df: pd.DataFrame, split: dict, key: str, date: str) -> pd.Series:
    """The row sets of ``method: dates``: training and test rows by their range, validation rows by theirs or sampled."""
    days = _days(df, date)
    row_sets = pd.Series([None] * len(df), index=df.index, name="row_set", dtype=object)
    row_sets[_in_range(days, split["train"])] = "training"
    row_sets[_in_range(days, split["test"])] = "test"
    if split["validation"] == "sample":
        training = (row_sets == "training").to_numpy()
        numbers = _hash_numbers(df[training], split, key)
        row_sets[training] = np.where(numbers < split["validation_rate"], "validation", "training")
    else:
        row_sets[_in_range(days, split["validation"])] = "validation"
    return row_sets


def _days(df: pd.DataFrame, date: str) -> pd.Series:
    """Each row's day in the column date, at midnight, so a time of day never moves a row out of a range.

    The column must be a datetime64 column without a time zone; any other
    raises a ValueError naming it.
    """
    _check_columns_exist(df, [date])
    if not pd.api.types.is_datetime64_dtype(df[date]):
        raise ValueError(
            f"Column {date!r}, which the split by dates reads, must be a datetime64 column, not {df[date].dtype}."
        )
    return df[date].dt.normalize()


def _in_range(days: pd.Series, day_range: list) -> pd.Series:
    """Whether each day falls in the range given by its first and last day, both included; a missing day does not."""
    first, last = day_range
    return days.between(pd.Timestamp(first), pd.Timestamp(last), inclusive="both")


def _hash_numbers(df: pd.DataFrame, split: dict, key: str) -> pd.Series:
    """Each row's hash number from 0 to 1: its value in the column ``split["by"]``, or in the key, hashed with the split seed.

    The numbers are plain floats whatever the column's dtype: a ``category``
    column is read as its values, so it gives the numbers of the same values
    held as plain values. A column that is not in ``df``, or that has a
    missing value, raises a ValueError.
    """
    by = split.get("by", key)
    _check_columns_exist(df, [by])
    n_missing = int(df[by].isna().sum())
    if n_missing > 0:
        raise ValueError(f"Column {by!r}, which the split hashes, has {n_missing:,} missing values.")
    return df[by].astype(object).map(lambda value: _hash_number(split["seed"], value))


def _hash_number(seed: int, value) -> float:
    """A number from 0 to 1 fixed by the split seed and the value, the same on every machine and in every session.

    It is the first 16 hex digits of the SHA-256 of the text
    ``"<seed>|<value>"``, read as a number and divided by 16**16. The value
    is hashed as its text, so the integer 7 and the text "7" give the same
    number, and the float 7.0 another. Changing this changes every row set.
    """
    digest = hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()
    return int(digest[:16], 16) / 16**16
