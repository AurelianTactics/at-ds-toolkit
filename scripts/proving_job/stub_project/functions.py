"""The stub project's one Python file: a treatment function, as a project's would be.

The proving job imports it from the folder the job was submitted with, to
show that a job can import a project folder (fact 1 of
docs/pipeline/proving-job.md).
"""

import pandas as pd


def add_amount_doubled(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the rows with ``amount_doubled``, twice ``amount``."""
    treated = df.copy()
    treated["amount_doubled"] = treated["amount"] * 2
    return treated
