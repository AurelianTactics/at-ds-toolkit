"""Shared fixtures for the tests.

The hand-built data lives in tests/data, one module per topic, with the
expected values worked out by hand beside it. Each dataset becomes a pandas
fixture (``*_pd``) and a polars fixture (``*_pl``) built from the same data,
so the hand-worked expectations apply to both.
"""

import matplotlib

# Plot tests draw with matplotlib's non-interactive Agg backend. It is chosen
# before pyplot is imported anywhere, so no window ever opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402

from data import summaries, target  # noqa: E402
from data.correlations import GAPS, RANKED  # noqa: E402
from data.distributions import WIDE  # noqa: E402
from data.missing import SENTINELS  # noqa: E402
from data.overview import PEOPLE  # noqa: E402
from data.summaries import NUMBERS, PASSENGERS, SIZE_ORDER, SIZES  # noqa: E402
from data.target import BY_TARGET  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure after each test so figures do not pile up."""
    yield
    plt.close("all")


# --- overview ----------------------------------------------------------------


@pytest.fixture
def people_pd():
    return pd.DataFrame(PEOPLE)


@pytest.fixture
def people_pl():
    return pl.DataFrame(PEOPLE)


@pytest.fixture
def empty_pd():
    """The people columns with no rows."""
    return pd.DataFrame(PEOPLE).head(0)


@pytest.fixture
def empty_pl():
    """The people columns with no rows."""
    return pl.DataFrame(PEOPLE).head(0)


@pytest.fixture
def single_row_pd():
    """The first person only."""
    return pd.DataFrame(PEOPLE).head(1)


@pytest.fixture
def single_row_pl():
    """The first person only."""
    return pl.DataFrame(PEOPLE).head(1)


# --- missing -----------------------------------------------------------------


@pytest.fixture
def sentinels_pd():
    return pd.DataFrame(SENTINELS)


@pytest.fixture
def sentinels_pl():
    return pl.DataFrame(SENTINELS)


# --- summaries ---------------------------------------------------------------


@pytest.fixture
def passengers_pd():
    df = pd.DataFrame(PASSENGERS)
    df["klass"] = df["klass"].astype("category")
    return df


@pytest.fixture
def passengers_pl():
    return pl.DataFrame(PASSENGERS).with_columns(pl.col("klass").cast(pl.Categorical))


@pytest.fixture
def shirts_pd():
    return pd.DataFrame({"size": pd.Categorical(SIZES, categories=SIZE_ORDER, ordered=True)})


@pytest.fixture
def shirts_pl():
    # A polars Enum keeps its declared order, as a pandas category does.
    return pl.DataFrame({"size": pl.Series(SIZES, dtype=pl.Enum(SIZE_ORDER))})


@pytest.fixture
def numbers_pd():
    return pd.DataFrame(NUMBERS)


@pytest.fixture
def numbers_pl():
    return pl.DataFrame(NUMBERS)


@pytest.fixture
def numbers_summary():
    """The numeric summary of NUMBERS, worked by hand in data/summaries.py."""
    return summaries.numbers_summary()


# --- correlations ------------------------------------------------------------


@pytest.fixture
def ranked_pd():
    return pd.DataFrame(RANKED)


@pytest.fixture
def ranked_pl():
    return pl.DataFrame(RANKED)


@pytest.fixture
def gaps_pd():
    return pd.DataFrame(GAPS)


@pytest.fixture
def gaps_pl():
    return pl.DataFrame(GAPS)


# --- distributions -----------------------------------------------------------


@pytest.fixture
def wide_pd():
    return pd.DataFrame(WIDE)


@pytest.fixture
def wide_pl():
    return pl.DataFrame(WIDE)


# --- target ------------------------------------------------------------------


@pytest.fixture
def by_target_pd():
    return pd.DataFrame(BY_TARGET)


@pytest.fixture
def by_target_pl():
    return pl.DataFrame(BY_TARGET)


@pytest.fixture
def by_survived():
    """The per-class table of BY_TARGET with target "survived", worked by hand in data/target.py."""
    return target.by_survived()


@pytest.fixture
def by_klass():
    """The per-class table of BY_TARGET with target "klass", worked by hand in data/target.py."""
    return target.by_klass()
