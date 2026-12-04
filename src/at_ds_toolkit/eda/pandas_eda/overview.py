"""Overview of a pandas DataFrame: its size, column types and duplicate rows."""

import pandas as pd


def overview(df: pd.DataFrame) -> None:
    """Print the overview of a dataset.

    Shows pandas' own ``info()`` output (rows, columns, each column's dtype
    and non-missing count, memory use), then one line with the number of
    duplicate rows. A duplicate row matches an earlier row in every column,
    so three identical rows count as two duplicates.

    Returns nothing.
    """
    df.info(memory_usage="deep")
    print(f"Duplicate rows: {df.duplicated().sum()}")
