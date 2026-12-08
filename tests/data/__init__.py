"""Hand-built test data, one module per topic, with expected values worked out by hand.

conftest.py turns each dataset into a pandas and a polars fixture.
"""

import pandas as pd
import polars as pl


def frame(data, library):
    """Build a frame of data for library ("pandas" or "polars") and return it.

    data is a dict of a topic's data module, made into a frame as it is, or a
    named function of that module, which builds the frame for the library.
    The parity tests use it to build both frames from the same data.
    """
    if callable(data):
        return data(library)
    if library == "pandas":
        return pd.DataFrame(data)
    return pl.DataFrame(data)
