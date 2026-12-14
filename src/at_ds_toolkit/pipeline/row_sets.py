"""Row sets: assign each row of an experiment to the training, validation or test rows (ADR 0004)."""

import hashlib

import pandas as pd

from ..eda.pandas_eda._helpers import _check_columns_exist

# The names of the row sets, in the order the record lists them.
ROW_SETS = ["training", "validation", "test"]


def assign_row_sets(df: pd.DataFrame, split: dict, key: str) -> pd.Series:
    """Return the row set of each row of ``df``: ``"training"``, ``"validation"`` or ``"test"``.

    ``split`` is the experiment's ``split`` settings, with ``method:
    random``, and ``key`` is the experiment's key. Each row's value in the
    column ``split["by"]``, or in the key when ``by`` is not given, is
    hashed with ``split["seed"]`` into a number from 0 to 1 (see
    ``_hash_number``). A number below ``test_rate`` makes a test row; one
    below ``test_rate + (1 - test_rate) * validation_rate`` a validation
    row, so the validation rate is a share of the rows that are not test
    rows; the rest are training rows. The shares are near the rates, not
    exactly them, and the rows of one value always share a row set,
    whatever the order of the rows and whatever other rows are present.

    Returns a Series named ``row_set``, with ``df``'s index. A hashed column
    that is not in ``df``, or that has a missing value, raises a ValueError.
    """
    by = split.get("by", key)
    _check_columns_exist(df, [by])
    n_missing = int(df[by].isna().sum())
    if n_missing > 0:
        raise ValueError(f"Column {by!r}, which the split hashes, has {n_missing:,} missing values.")
    numbers = df[by].map(lambda value: _hash_number(split["seed"], value))
    validation_end = split["test_rate"] + (1 - split["test_rate"]) * split["validation_rate"]
    row_sets = pd.Series("training", index=df.index, name="row_set")
    row_sets[numbers < validation_end] = "validation"
    row_sets[numbers < split["test_rate"]] = "test"
    return row_sets


def _hash_number(seed: int, value) -> float:
    """A number from 0 to 1 fixed by the split seed and the value, the same on every machine and in every session.

    It is the first 16 hex digits of the SHA-256 of the text
    ``"<seed>|<value>"``, read as a number and divided by 16**16. The value
    is hashed as its text, so the integer 7 and the text "7" give the same
    number, and the float 7.0 another. Changing this changes every row set.
    """
    digest = hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()
    return int(digest[:16], 16) / 16**16
