"""PII screen of a pandas DataFrame: mask or clear the PII columns the owner names."""

import pandas as pd


def screen_pii(df: pd.DataFrame, columns: list[str], method: str = "mask") -> pd.DataFrame:
    """Return a copy of df with the named PII columns masked or cleared.

    - ``method="mask"``: each distinct non-missing value of a column becomes
      ``<column>_<k>``, where k counts from 1 in order of first appearance,
      so a value that repeats keeps its stand-in. Missing values stay
      missing. The column becomes text whatever its dtype.
    - ``method="clear"``: every value of a column becomes missing; the
      column keeps its name.

    Only the owner decides which columns are PII; the other columns are
    returned as they are. ``df`` itself is not changed.

    Displays nothing; returns the screened copy. Raises a ValueError for
    a column not in ``df`` or a ``method`` other than "mask" or "clear".
    """
    if method not in ("mask", "clear"):
        raise ValueError(f"method must be 'mask' or 'clear', not {method!r}.")
    for name in columns:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} is not in the DataFrame.")

    screened = df.copy()
    for name in columns:
        if method == "mask":
            screened[name] = _mask(screened[name])
        else:
            # Cleared: all missing, with no particular type (object, all None).
            screened[name] = pd.Series([None] * len(screened), index=screened.index, dtype="object")
    return screened


def _mask(column: pd.Series) -> pd.Series:
    """Replace each distinct non-missing value with '<column>_<k>', k in order of first appearance.

    Returns a text (object) column, with None where the value was missing.
    """
    # factorize numbers the distinct values 0, 1, 2, ... in order of first appearance, -1 for missing.
    codes, _ = pd.factorize(column)
    stand_ins = [f"{column.name}_{code + 1}" if code >= 0 else None for code in codes]
    return pd.Series(stand_ins, index=column.index, dtype="object")
