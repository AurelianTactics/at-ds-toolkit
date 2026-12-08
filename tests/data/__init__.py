"""Hand-built test data, one module per topic, with expected values worked out by hand.

Each test builds the frames it uses from a topic's module, never through a
fixture. A plain frame is built in the test from a dict of the module
(``pd.DataFrame(LEAKAGE)``). A frame that takes more, such as a dtype set by
hand, is a named function of the module that takes the library name,
"pandas" or "polars", and returns the frame (``constant_dates("polars")``).
A parity test parametrizes over the dict or the function and builds both
frames with ``frame`` below.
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
