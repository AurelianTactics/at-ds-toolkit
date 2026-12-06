"""PII screen of a polars DataFrame: mask or clear the PII columns the owner names."""

import polars as pl


def screen_pii(df: pl.DataFrame, columns: list[str], method: str = "mask") -> pl.DataFrame:
    """Return a copy of df with the named PII columns masked or cleared.

    - ``method="mask"``: each distinct non-missing value of a column becomes
      ``<column>_<k>``, where k counts from 1 in order of first appearance,
      so a value that repeats keeps its stand-in. Missing values (null, and
      NaN as in pandas) stay missing, as null. The column becomes text
      (String) whatever its dtype.
    - ``method="clear"``: every value of a column becomes missing; the
      column keeps its name.

    Only the owner decides which columns are PII; the other columns are
    returned as they are. ``df`` itself is not changed.

    Displays nothing; returns the screened copy as a polars DataFrame,
    not pandas (see ADR 0001), so it can be passed to every other polars
    function. Raises a ValueError for a column not in ``df`` or a
    ``method`` other than "mask" or "clear".
    """
    if method not in ("mask", "clear"):
        raise ValueError(f"method must be 'mask' or 'clear', not {method!r}.")
    for name in columns:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} is not in the DataFrame.")

    if method == "mask":
        screened = df.with_columns([_mask(df[name]) for name in columns])
    else:
        # Cleared: all missing, with no particular type (polars Null), like pandas' all-None object column.
        screened = df.with_columns([pl.lit(None).alias(name) for name in columns])
    return screened


def _mask(column: pl.Series) -> pl.Series:
    """Replace each distinct non-missing value with '<column>_<k>', k in order of first appearance.

    Returns a String column, with null where the value was missing (null or NaN).
    """
    values = column.drop_nulls()
    if column.dtype.is_float():
        values = values.drop_nans()
    # The distinct values in order of first appearance, and a stand-in for each.
    first_seen = values.unique(maintain_order=True)
    stand_ins = [f"{column.name}_{k}" for k in range(1, len(first_seen) + 1)]
    # In pandas terms: column.map(dict(zip(first_seen, stand_ins))); anything else (missing) becomes null.
    return column.replace_strict(first_seen, stand_ins, default=None, return_dtype=pl.String)
