"""Shared fixtures for the tests.

The hand-built data lives in tests/data, one module per topic, with the
expected values worked out by hand beside it. Each dataset becomes a pandas
fixture (``*_pd``) and a polars fixture (``*_pl``) built from the same data,
so the hand-worked expectations apply to both. The modelling package is
pandas only (ADR 0001), so its datasets have a pandas fixture only.
"""

from pathlib import Path

import matplotlib

# Plot tests draw with matplotlib's non-interactive Agg backend. It is chosen
# before pyplot is imported anywhere, so no window ever opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import pytest

from at_ds_toolkit.eda import pandas_eda, polars_eda

from data import correlations, dates, findings, missing, quick_models, summaries, target, text
from data.correlations import (
    APART,
    ASSOCIATED,
    BUCKETED,
    BUCKETED_COUNTS,
    CURVED,
    GAPS,
    RANK_GAPS,
    RANKED,
    SIDE_BY_SIDE,
    TIES,
)
from data.dates import CHURN_WORDS, CHURNS, NO_SIGNUPS, SIGNUP_TEXT, SIGNUP_TIMES, SIGNUPS
from data.distributions import JOBS, WIDE
from data.findings import (
    ALL_MISSING_COLUMN,
    CONSTANT,
    CONSTANT_DATES,
    DUPLICATE_COLUMNS,
    FAR_LEVELS,
    FEW_DISTINCT,
    LEAKAGE,
    MISSING_TOGETHER,
    MOSTLY_MISSING,
    NEAR_CONSTANT,
    NOTHING_TO_FIND,
    PLANTED_SENTINELS,
    SIMILAR_LEVELS,
    STRONG_CORRELATION,
)
from data.missing import SENTINELS, TOGETHER
from data.overview import (
    CODES,
    DOWNCAST,
    KEY_WITH_A_GAP,
    KINDS,
    MODELS_DATA,
    NULLABLE_INTEGERS,
    ORDERS,
    PEOPLE,
    SPACED,
)
from data.pii import (
    ALL_MISSING,
    BOTH_REASONS,
    CONTACTS,
    CUSTOMERS,
    LOOKALIKE_VALUES,
    NAMES,
    NOTHING_TO_SUGGEST,
    PLAIN_WORDS,
    SCORES,
    WORDS_THEN_EMAILS,
)
from data.quick_models import SLIVER, SPLITS
from data.summaries import LEVELS, NUMBERS, PASSENGERS, PLAN_CATEGORIES, RARE, SIMILAR, SIZE_ORDER, SIZES, TAILS
from data.target import (
    ALL_POSITIVES,
    AWKWARD,
    BY_TARGET,
    CLASSES,
    EMPTY_BUCKET,
    GAMES,
    LOW_BASELINE,
    NEGATIVE_ZERO,
    NO_POSITIVES,
    RATES,
    SEGMENTS,
)
from data.text import COLOURS, NOTES, PETS, REVIEWS, THIRDS, TOPICS, many_notes

CHURN_CSV = Path(__file__).parent.parent / "data" / "customer_churn.csv"


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure after each test so figures do not pile up."""
    yield
    plt.close("all")


@pytest.fixture
def shown_figures(monkeypatch):
    """Record each figure that plt.show() would show, in place of showing it.

    Returns a list that fills up, in the order shown, with one dict per
    figure open at each plt.show() call:
    - ``titles``: the title of each of its visible panels;
    - ``size``: its (width, height) in inches;
    - ``xticklabels`` and ``yticklabels``: the tick label texts of its
      visible panels, in tick order (top to bottom for a horizontal bar plot);
    - ``panels``: its visible panels (axes), to read bars and histograms from.

    A figure left open is recorded again at the next plt.show() call.
    """
    shown = []

    def record_open_figures():
        for number in plt.get_fignums():
            fig = plt.figure(number)
            panels = [ax for ax in fig.axes if ax.get_visible()]
            shown.append(
                {
                    "titles": [ax.get_title() for ax in panels],
                    "size": tuple(float(inches) for inches in fig.get_size_inches()),
                    "xticklabels": [label.get_text() for ax in panels for label in ax.get_xticklabels()],
                    "yticklabels": [label.get_text() for ax in panels for label in ax.get_yticklabels()],
                    "panels": panels,
                }
            )

    monkeypatch.setattr(plt, "show", record_open_figures)
    return shown


@pytest.fixture
def every_column_printed():
    """Print displayed tables whole and unwrapped, whatever the console's width.

    Outside IPython, display prints a table as pandas writes it, which hides
    middle columns behind "..." when the table is wide, and wraps it to fit
    the console when pandas thinks there is one (a pytest-xdist worker looks
    like one to pandas, and falls back to 80 characters). With this fixture
    the printed table matches the table's to_string(), serially, in a worker
    and with the output piped.
    """
    with pd.option_context("display.max_columns", None, "display.expand_frame_repr", False):
        yield


# --- pii ---------------------------------------------------------------------


@pytest.fixture
def customers_pd():
    return pd.DataFrame(CUSTOMERS)


@pytest.fixture
def customers_pl():
    return pl.DataFrame(CUSTOMERS)


@pytest.fixture
def scores_pd():
    return pd.DataFrame(SCORES)


@pytest.fixture
def scores_pl():
    return pl.DataFrame(SCORES)


@pytest.fixture
def all_missing_pd():
    return pd.DataFrame(ALL_MISSING)


@pytest.fixture
def all_missing_pl():
    return pl.DataFrame(ALL_MISSING)


@pytest.fixture
def names_pl():
    """NAMES as a polars Categorical column, "name"."""
    return pl.DataFrame({"name": pl.Series(NAMES, dtype=pl.Categorical)})


@pytest.fixture
def contacts_pd():
    return pd.DataFrame(CONTACTS)


@pytest.fixture
def contacts_pl():
    return pl.DataFrame(CONTACTS)


@pytest.fixture
def both_reasons_pd():
    return pd.DataFrame(BOTH_REASONS)


@pytest.fixture
def both_reasons_pl():
    return pl.DataFrame(BOTH_REASONS)


@pytest.fixture
def words_then_emails_pd():
    return pd.DataFrame(WORDS_THEN_EMAILS)


@pytest.fixture
def words_then_emails_pl():
    return pl.DataFrame(WORDS_THEN_EMAILS)


@pytest.fixture
def lookalike_values_pd():
    return pd.DataFrame(LOOKALIKE_VALUES)


@pytest.fixture
def lookalike_values_pl():
    return pl.DataFrame(LOOKALIKE_VALUES)


@pytest.fixture
def nothing_to_suggest_pd():
    return pd.DataFrame(NOTHING_TO_SUGGEST)


@pytest.fixture
def nothing_to_suggest_pl():
    return pl.DataFrame(NOTHING_TO_SUGGEST)


@pytest.fixture
def plain_words_named_pd():
    """Build a pandas frame of one column of PLAIN_WORDS under the given name."""
    return lambda name: pd.DataFrame({name: PLAIN_WORDS})


@pytest.fixture
def plain_words_named_pl():
    """Build a polars frame of one column of PLAIN_WORDS under the given name."""
    return lambda name: pl.DataFrame({name: PLAIN_WORDS})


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


@pytest.fixture
def orders_pd():
    return pd.DataFrame(ORDERS)


@pytest.fixture
def orders_pl():
    return pl.DataFrame(ORDERS)


@pytest.fixture
def codes_pd():
    return pd.DataFrame(CODES)


@pytest.fixture
def codes_pl():
    return pl.DataFrame(CODES)


@pytest.fixture
def kinds_pd():
    """KINDS, with "joined" as pandas datetimes at midnight (pandas has no date dtype)."""
    return pd.DataFrame(KINDS).astype({"joined": "datetime64[ns]"})


@pytest.fixture
def kinds_pl():
    """KINDS, with "joined" a polars Date column and "blank" of polars' Null dtype."""
    return pl.DataFrame(KINDS)


@pytest.fixture
def spaced_pd():
    return pd.DataFrame(SPACED)


@pytest.fixture
def spaced_pl():
    return pl.DataFrame(SPACED)


@pytest.fixture
def key_with_a_gap_pd():
    return pd.DataFrame(KEY_WITH_A_GAP)


@pytest.fixture
def key_with_a_gap_pl():
    return pl.DataFrame(KEY_WITH_A_GAP)


@pytest.fixture
def models_data_pd():
    """MODELS_DATA, with "joined" and "shipped" as pandas datetimes at midnight."""
    return pd.DataFrame(MODELS_DATA).astype({"joined": "datetime64[ns]", "shipped": "datetime64[ns]"})


@pytest.fixture
def models_data_pl():
    """MODELS_DATA, with "joined" and "shipped" polars Date columns."""
    return pl.DataFrame(MODELS_DATA)


@pytest.fixture
def downcast_pd():
    """DOWNCAST, with "joined" as pandas datetimes at midnight and "small" as 8-bit integers."""
    return pd.DataFrame(DOWNCAST).astype({"joined": "datetime64[ns]", "small": "int8"})


@pytest.fixture
def downcast_pl():
    """DOWNCAST, with "joined" a polars Date column, "small" Int8 and "blank" of polars' Null dtype."""
    return pl.DataFrame(DOWNCAST, schema_overrides={"small": pl.Int8})


@pytest.fixture
def nullable_integers_pd():
    """NULLABLE_INTEGERS, as pandas' nullable Int64 columns."""
    return pd.DataFrame(NULLABLE_INTEGERS).astype("Int64")


@pytest.fixture
def nullable_integers_pl():
    """NULLABLE_INTEGERS, as polars Int64 columns with a null."""
    return pl.DataFrame(NULLABLE_INTEGERS)


# --- findings ----------------------------------------------------------------


@pytest.fixture
def leakage_pd():
    return pd.DataFrame(LEAKAGE)


@pytest.fixture
def leakage_pl():
    return pl.DataFrame(LEAKAGE)


@pytest.fixture
def leakage_found():
    """The findings of LEAKAGE, worked by hand in data/findings.py."""
    return findings.leakage_found()


@pytest.fixture
def far_levels_pd():
    return pd.DataFrame(FAR_LEVELS)


@pytest.fixture
def far_levels_pl():
    return pl.DataFrame(FAR_LEVELS)


@pytest.fixture
def far_levels_found():
    """The findings of FAR_LEVELS, worked by hand in data/findings.py."""
    return findings.far_levels_found()


@pytest.fixture
def constant_pd():
    return pd.DataFrame(CONSTANT)


@pytest.fixture
def constant_pl():
    return pl.DataFrame(CONSTANT)


@pytest.fixture
def constant_found():
    """The findings of CONSTANT, worked by hand in data/findings.py."""
    return findings.constant_found()


@pytest.fixture
def near_constant_pd():
    return pd.DataFrame(NEAR_CONSTANT)


@pytest.fixture
def near_constant_pl():
    return pl.DataFrame(NEAR_CONSTANT)


@pytest.fixture
def near_constant_found():
    """The findings of NEAR_CONSTANT, worked by hand in data/findings.py."""
    return findings.near_constant_found()


@pytest.fixture
def constant_dates_pd():
    """CONSTANT_DATES, as pandas datetimes (pandas has no date dtype)."""
    return pd.DataFrame(CONSTANT_DATES).astype("datetime64[ns]")


@pytest.fixture
def constant_dates_pl():
    """CONSTANT_DATES, with "signed_up" and "renewed" polars Date columns."""
    return pl.DataFrame(CONSTANT_DATES, schema_overrides={"signed_up": pl.Date, "renewed": pl.Date})


@pytest.fixture
def constant_dates_found():
    """The findings of CONSTANT_DATES, worked by hand in data/findings.py."""
    return findings.constant_dates_found()


@pytest.fixture
def mostly_missing_pd():
    return pd.DataFrame(MOSTLY_MISSING)


@pytest.fixture
def mostly_missing_pl():
    return pl.DataFrame(MOSTLY_MISSING)


@pytest.fixture
def mostly_missing_found():
    """The findings of MOSTLY_MISSING, worked by hand in data/findings.py."""
    return findings.mostly_missing_found()


@pytest.fixture
def planted_sentinels_pd():
    """PLANTED_SENTINELS, with "status" a category column."""
    return pd.DataFrame(PLANTED_SENTINELS).astype({"status": "category"})


@pytest.fixture
def planted_sentinels_pl():
    """PLANTED_SENTINELS, with "status" a Categorical column."""
    return pl.DataFrame(PLANTED_SENTINELS).with_columns(pl.col("status").cast(pl.Categorical))


@pytest.fixture
def planted_sentinels_found():
    """The findings of PLANTED_SENTINELS, worked by hand in data/findings.py."""
    return findings.planted_sentinels_found()


@pytest.fixture
def nothing_to_find_pd():
    return pd.DataFrame(NOTHING_TO_FIND)


@pytest.fixture
def nothing_to_find_pl():
    return pl.DataFrame(NOTHING_TO_FIND)


@pytest.fixture
def all_missing_column_pd():
    return pd.DataFrame(ALL_MISSING_COLUMN)


@pytest.fixture
def all_missing_column_pl():
    return pl.DataFrame(ALL_MISSING_COLUMN)


@pytest.fixture
def all_missing_column_found():
    """The findings of ALL_MISSING_COLUMN, worked by hand in data/findings.py."""
    return findings.all_missing_column_found()


@pytest.fixture
def few_distinct_pd():
    return pd.DataFrame(FEW_DISTINCT)


@pytest.fixture
def few_distinct_pl():
    return pl.DataFrame(FEW_DISTINCT)


@pytest.fixture
def few_distinct_found():
    """Build the findings of FEW_DISTINCT for "pandas" or "polars", worked by hand in data/findings.py."""
    return findings.few_distinct_found


@pytest.fixture
def similar_levels_pd():
    return pd.DataFrame(SIMILAR_LEVELS)


@pytest.fixture
def similar_levels_pl():
    return pl.DataFrame(SIMILAR_LEVELS)


@pytest.fixture
def similar_levels_found():
    """The findings of SIMILAR_LEVELS, worked by hand in data/findings.py."""
    return findings.similar_levels_found()


@pytest.fixture
def duplicate_columns_pd():
    return pd.DataFrame(DUPLICATE_COLUMNS)


@pytest.fixture
def duplicate_columns_pl():
    return pl.DataFrame(DUPLICATE_COLUMNS)


@pytest.fixture
def duplicate_columns_found():
    """The findings of DUPLICATE_COLUMNS, worked by hand in data/findings.py."""
    return findings.duplicate_columns_found()


@pytest.fixture
def strong_correlation_pd():
    return pd.DataFrame(STRONG_CORRELATION)


@pytest.fixture
def strong_correlation_pl():
    return pl.DataFrame(STRONG_CORRELATION)


@pytest.fixture
def strong_correlation_found():
    """The findings of STRONG_CORRELATION, worked by hand in data/findings.py."""
    return findings.strong_correlation_found()


@pytest.fixture
def missing_together_pd():
    return pd.DataFrame(MISSING_TOGETHER)


@pytest.fixture
def missing_together_pl():
    return pl.DataFrame(MISSING_TOGETHER)


@pytest.fixture
def missing_together_found():
    """The findings of MISSING_TOGETHER, worked by hand in data/findings.py."""
    return findings.missing_together_found()


@pytest.fixture
def findings_table():
    """Build an expected findings table from (column, check, detail) rows."""
    return findings.findings_table


# --- missing -----------------------------------------------------------------


@pytest.fixture
def sentinels_pd():
    return pd.DataFrame(SENTINELS)


@pytest.fixture
def sentinels_pl():
    return pl.DataFrame(SENTINELS)


@pytest.fixture
def sentinels_display():
    """The missing summary of SENTINELS as displayed, worked by hand in data/missing.py."""
    return missing.sentinels_display()


@pytest.fixture
def together_pd():
    return pd.DataFrame(TOGETHER)


@pytest.fixture
def together_pl():
    return pl.DataFrame(TOGETHER)


@pytest.fixture
def together_with_sentinels():
    """top_missing_together of TOGETHER with na_values=[-999], worked by hand in data/missing.py."""
    return missing.together_with_sentinels()


@pytest.fixture
def together_without_sentinels():
    """top_missing_together of TOGETHER without na_values, worked by hand in data/missing.py."""
    return missing.together_without_sentinels()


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
def rare_pd():
    return pd.DataFrame(RARE)


@pytest.fixture
def rare_pl():
    return pl.DataFrame(RARE)


@pytest.fixture
def numbers_pd():
    return pd.DataFrame(NUMBERS)


@pytest.fixture
def numbers_pl():
    return pl.DataFrame(NUMBERS)


@pytest.fixture
def tails_pd():
    return pd.DataFrame(TAILS)


@pytest.fixture
def tails_pl():
    return pl.DataFrame(TAILS)


@pytest.fixture
def numbers_summary():
    """The numeric summary of NUMBERS, worked by hand in data/summaries.py."""
    return summaries.numbers_summary()


@pytest.fixture
def first_three_passengers_display():
    """The categorical summary of the first three passengers as displayed, worked by hand in data/summaries.py."""
    return summaries.first_three_passengers_display()


@pytest.fixture
def numbers_display():
    """The numeric summary of NUMBERS as displayed, worked by hand in data/summaries.py."""
    return summaries.numbers_display()


@pytest.fixture
def levels_pd():
    return pd.DataFrame(LEVELS)


@pytest.fixture
def levels_pl():
    return pl.DataFrame(LEVELS)


@pytest.fixture
def levels_top_2():
    """The level counts of LEVELS with top_n=2, worked by hand in data/summaries.py."""
    return summaries.levels_top_2()


@pytest.fixture
def first_three_levels_display():
    """The level counts of the first three rows of LEVELS as displayed, worked by hand in data/summaries.py."""
    return summaries.first_three_levels_display()


@pytest.fixture
def level_table():
    """Build an expected level_counts table from (column, level, n, pct) rows."""
    return summaries.level_table


@pytest.fixture
def cross_pd():
    return pd.DataFrame(summaries.CROSS)


@pytest.fixture
def cross_pl():
    return pl.DataFrame(summaries.CROSS)


@pytest.fixture
def colour_by_size_counts():
    """The cross table of CROSS (top_n=2), colour down and size across, as counts, worked by hand in data/summaries.py."""
    return summaries.colour_by_size_counts()


@pytest.fixture
def colour_by_size_row_pct():
    """The cross table of CROSS (top_n=2), colour down and size across, as row percents, worked by hand in data/summaries.py."""
    return summaries.colour_by_size_row_pct()


@pytest.fixture
def colour_by_size_column_pct():
    """The cross table of CROSS (top_n=2), colour down and size across, as column percents, worked by hand in data/summaries.py."""
    return summaries.colour_by_size_column_pct()


@pytest.fixture
def colour_by_size_column_pct_display():
    """The column-percent cross table of CROSS as displayed, worked by hand in data/summaries.py."""
    return summaries.colour_by_size_column_pct_display()


@pytest.fixture
def colour_by_size_all_pct():
    """The cross table of CROSS (top_n=2), colour down and size across, as percents of all rows, worked by hand in data/summaries.py."""
    return summaries.colour_by_size_all_pct()


@pytest.fixture
def age_by_colour_counts():
    """The cross table of CROSS, age in 2 buckets down and colour across, as counts, worked by hand in data/summaries.py."""
    return summaries.age_by_colour_counts()


@pytest.fixture
def similar_pd():
    """SIMILAR, with "plan" a category column that has an unused category."""
    df = pd.DataFrame(SIMILAR)
    df["plan"] = pd.Categorical(df["plan"], categories=PLAN_CATEGORIES)
    return df


@pytest.fixture
def similar_pl():
    """SIMILAR, with "plan" an Enum column that has an unused category."""
    return pl.DataFrame(SIMILAR).with_columns(pl.col("plan").cast(pl.Enum(PLAN_CATEGORIES)))


@pytest.fixture
def similar_found():
    """The similar_levels table of SIMILAR, worked by hand in data/summaries.py."""
    return summaries.similar_found()


@pytest.fixture
def similar_table():
    """Build an expected similar_levels table from (column, shared_form, level, n) rows."""
    return summaries.similar_table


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


@pytest.fixture
def gaps_display():
    """The top correlations of GAPS as displayed, worked by hand in data/correlations.py."""
    return correlations.gaps_display()


@pytest.fixture
def curved_pd():
    return pd.DataFrame(CURVED)


@pytest.fixture
def curved_pl():
    return pl.DataFrame(CURVED)


@pytest.fixture
def ties_pd():
    return pd.DataFrame(TIES)


@pytest.fixture
def ties_pl():
    return pl.DataFrame(TIES)


@pytest.fixture
def rank_gaps_pd():
    return pd.DataFrame(RANK_GAPS)


@pytest.fixture
def rank_gaps_pl():
    return pl.DataFrame(RANK_GAPS)


@pytest.fixture
def side_by_side_pd():
    return pd.DataFrame(SIDE_BY_SIDE)


@pytest.fixture
def side_by_side_pl():
    return pl.DataFrame(SIDE_BY_SIDE)


@pytest.fixture
def associated_pd():
    return pd.DataFrame(ASSOCIATED)


@pytest.fixture
def associated_pl():
    return pl.DataFrame(ASSOCIATED)


@pytest.fixture
def bucketed_pd():
    return pd.DataFrame(BUCKETED)


@pytest.fixture
def bucketed_pl():
    return pl.DataFrame(BUCKETED)


@pytest.fixture
def bucketed_counts():
    """The cross table counts of BUCKETED's city and age, worked by hand in data/correlations.py."""
    return BUCKETED_COUNTS


@pytest.fixture
def apart_pd():
    return pd.DataFrame(APART)


@pytest.fixture
def apart_pl():
    return pl.DataFrame(APART)


@pytest.fixture
def shown_heatmap():
    """Read the column order and the annotated values of a shown lower-triangle heatmap.

    Takes one figure recorded by ``shown_figures``. The heatmap's columns
    are the order without its last column, and its rows the order without
    its first. Returns (order, sorted annotated values).
    """

    def read(figure):
        ax = figure["panels"][0]
        columns = [label.get_text() for label in ax.get_xticklabels()]
        rows = [label.get_text() for label in ax.get_yticklabels()]
        assert rows[:-1] == columns[1:]
        return columns + rows[-1:], sorted(text.get_text() for text in ax.texts)

    return read


# --- distributions -----------------------------------------------------------


@pytest.fixture
def wide_pd():
    return pd.DataFrame(WIDE)


@pytest.fixture
def wide_pl():
    return pl.DataFrame(WIDE)


@pytest.fixture
def jobs_pd():
    return pd.DataFrame(JOBS)


@pytest.fixture
def jobs_pl():
    return pl.DataFrame(JOBS)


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


@pytest.fixture
def by_klass_display():
    """The per-class table of BY_TARGET with target "klass" as displayed, worked by hand in data/target.py."""
    return target.by_klass_display()


@pytest.fixture
def rates_pd():
    return pd.DataFrame(RATES)


@pytest.fixture
def rates_pl():
    return pl.DataFrame(RATES)


@pytest.fixture
def rates_table():
    """The target rate table of RATES (top_n=2, n_buckets=3), worked by hand in data/target.py."""
    return target.rates_table()


@pytest.fixture
def rates_display():
    """The target rate table of RATES (top_n=2, n_buckets=3) as displayed, worked by hand in data/target.py."""
    return target.rates_display()


@pytest.fixture
def games_pd():
    return pd.DataFrame(GAMES)


@pytest.fixture
def games_pl():
    return pl.DataFrame(GAMES)


@pytest.fixture
def empty_bucket_pd():
    return pd.DataFrame(EMPTY_BUCKET)


@pytest.fixture
def empty_bucket_pl():
    return pl.DataFrame(EMPTY_BUCKET)


@pytest.fixture
def negative_zero_pd():
    return pd.DataFrame(NEGATIVE_ZERO)


@pytest.fixture
def negative_zero_pl():
    return pl.DataFrame(NEGATIVE_ZERO)


@pytest.fixture
def awkward_pd():
    return pd.DataFrame(AWKWARD)


@pytest.fixture
def awkward_pl():
    return pl.DataFrame(AWKWARD)


@pytest.fixture
def churn_pd():
    """The demo customer-churn data, read from the repo's CSV as the demo notebooks read it.

    ``converters`` keeps plan's "" sentinels as text; pandas would make them missing.
    """
    return pd.read_csv(CHURN_CSV, converters={"plan": str}, parse_dates=["dob", "signup_date"])


@pytest.fixture
def churn_pl():
    """The demo customer-churn data, read from the repo's CSV as the demo notebooks read it."""
    return pl.read_csv(CHURN_CSV, try_parse_dates=True)


# The demo notebooks' PII columns and text column.
CHURN_PII_COLUMNS = ["full_name", "email", "phone", "dob", "contact"]
CHURN_TEXT_COLUMNS = ["support_note"]


@pytest.fixture
def churn_no_text_pd(churn_pd):
    """The demo data as the demo notebooks make no_text_df: PII masked, the text column dropped."""
    return pandas_eda.screen_pii(churn_pd, CHURN_PII_COLUMNS).drop(columns=CHURN_TEXT_COLUMNS)


@pytest.fixture
def churn_model_pd(churn_pd, churn_no_text_pd):
    """The demo data as the demo notebooks make model_df for the quick models.

    That is no_text_df (PII masked, the text column dropped), downcast, then
    passed to quick_models_data with the kinds guessed on the screened data
    and the keys and date column that settings_from_guess fills from them,
    keeping the masked PII columns, as the demo notebooks do.
    """
    kinds = pandas_eda.guess_column_kinds(pandas_eda.screen_pii(churn_pd, CHURN_PII_COLUMNS))
    _, keys, date_column = pandas_eda.settings_from_guess(kinds)
    no_text_df = pandas_eda.downcast(churn_no_text_pd)
    return pandas_eda.quick_models_data(no_text_df, kinds, keys, date_column, CHURN_PII_COLUMNS)


@pytest.fixture
def churn_no_text_pl(churn_pl):
    """The demo data as the demo notebooks make no_text_df: PII masked, the text column dropped."""
    return polars_eda.screen_pii(churn_pl, CHURN_PII_COLUMNS).drop(CHURN_TEXT_COLUMNS)


@pytest.fixture
def random_numbers():
    """Make a dict of 301 random rows from a seed (see data/target.py)."""
    return target.random_numbers


@pytest.fixture
def rate_table():
    """Build an expected target rate table from (feature, level, n, pct_rows, n_positive, target_rate) rows."""
    return target.rate_table


@pytest.fixture
def segments_pd():
    return pd.DataFrame(SEGMENTS)


@pytest.fixture
def segments_pl():
    return pl.DataFrame(SEGMENTS)


@pytest.fixture
def low_baseline_pd():
    return pd.DataFrame(LOW_BASELINE)


@pytest.fixture
def low_baseline_pl():
    return pl.DataFrame(LOW_BASELINE)


@pytest.fixture
def no_positives_pd():
    return pd.DataFrame(NO_POSITIVES)


@pytest.fixture
def no_positives_pl():
    return pl.DataFrame(NO_POSITIVES)


@pytest.fixture
def all_positives_pd():
    return pd.DataFrame(ALL_POSITIVES)


@pytest.fixture
def all_positives_pl():
    return pl.DataFrame(ALL_POSITIVES)


@pytest.fixture
def by_sex_table():
    """SEGMENTS split by sex, rows of pclass, worked by hand in data/target.py."""
    return target.by_sex_table()


@pytest.fixture
def by_age_table():
    """SEGMENTS split by 2 age buckets, rows of sex, worked by hand in data/target.py."""
    return target.by_age_table()


@pytest.fixture
def by_deck_table():
    """SEGMENTS split by deck (2 segments, (other), (missing)), rows of sex, worked by hand in data/target.py."""
    return target.by_deck_table()


@pytest.fixture
def by_deck_display():
    """SEGMENTS split by deck, rows of sex, as displayed, worked by hand in data/target.py."""
    return target.by_deck_display()


@pytest.fixture
def segment_table():
    """Build an expected target rate by segment table from segment names and hand-worked rows."""
    return target.segment_table


@pytest.fixture
def rates_ranking():
    """RATES ranked against survived (top_n=2, n_buckets=3), worked by hand in data/target.py."""
    return target.rates_ranking()


@pytest.fixture
def rates_ranking_display():
    """RATES ranked against survived (top_n=2, n_buckets=3) as displayed, worked by hand in data/target.py."""
    return target.rates_ranking_display()


@pytest.fixture
def ranking():
    """Build an expected feature ranking from (feature, n_levels, cramers_v, auc, iv) rows."""
    return target.ranking


@pytest.fixture
def rates_woe():
    """The weight of evidence table of RATES (top_n=2, n_buckets=3), worked by hand in data/target.py."""
    return target.rates_woe()


@pytest.fixture
def rates_woe_display():
    """The weight of evidence table of RATES (top_n=2, n_buckets=3) as displayed, worked by hand in data/target.py."""
    return target.rates_woe_display()


@pytest.fixture
def woe_rows():
    """Build an expected weight of evidence table from hand-worked rows."""
    return target.woe_rows


@pytest.fixture
def classes_pd():
    return pd.DataFrame(CLASSES)


@pytest.fixture
def classes_pl():
    return pl.DataFrame(CLASSES)


@pytest.fixture
def classes_summary():
    """The target summary of CLASSES, worked by hand in data/target.py."""
    return target.classes_summary()


@pytest.fixture
def class_table():
    """Build an expected target summary from (class, n, pct) rows."""
    return target.class_table


# --- dates -------------------------------------------------------------------


@pytest.fixture
def signups_pd():
    """SIGNUPS, with its dates as pandas datetimes at midnight (pandas has no date dtype)."""
    return pd.DataFrame(SIGNUPS).astype({"signed_up": "datetime64[ns]", "renewed": "datetime64[ns]"})


@pytest.fixture
def signups_pl():
    """SIGNUPS, with polars Date columns."""
    return pl.DataFrame(SIGNUPS)


@pytest.fixture
def signup_times_pd():
    return pd.DataFrame(SIGNUP_TIMES)


@pytest.fixture
def signup_times_pl():
    return pl.DataFrame(SIGNUP_TIMES)


@pytest.fixture
def signup_text_pd():
    return pd.DataFrame(SIGNUP_TEXT)


@pytest.fixture
def signup_text_pl():
    return pl.DataFrame(SIGNUP_TEXT)


@pytest.fixture
def no_signups_pd():
    """NO_SIGNUPS, with signed_up a date column of missing values."""
    return pd.DataFrame(NO_SIGNUPS).astype({"signed_up": "datetime64[ns]"})


@pytest.fixture
def no_signups_pl():
    """NO_SIGNUPS, with signed_up a date column of missing values."""
    return pl.DataFrame(NO_SIGNUPS, schema_overrides={"signed_up": pl.Date})


@pytest.fixture
def counts_by_period():
    """The counts of SIGNUPS for each period, worked by hand in data/dates.py."""
    return {
        "week": dates.signups_by_week(),
        "month": dates.signups_by_month(),
        "quarter": dates.signups_by_quarter(),
        "year": dates.signups_by_year(),
    }


@pytest.fixture
def signups_by_day_first_four():
    """The first four rows of SIGNUPS by day, worked by hand in data/dates.py."""
    return dates.signups_by_day_first_four()


@pytest.fixture
def signups_by_month_and_plan():
    """SIGNUPS by month, split by plan with n_segments=1, worked by hand in data/dates.py."""
    return dates.signups_by_month_and_plan()


@pytest.fixture
def no_rows_counts_table():
    """The empty counts table without a segment, worked by hand in data/dates.py."""
    return dates.no_rows_table()


@pytest.fixture
def churns_pd():
    """CHURNS, with signed_up as pandas datetimes at midnight; churned is 0.0/1.0 floats with NaN."""
    return pd.DataFrame(CHURNS).astype({"signed_up": "datetime64[ns]"})


@pytest.fixture
def churns_pl():
    """CHURNS, with signed_up a polars Date column; churned is integers with nulls."""
    return pl.DataFrame(CHURNS)


@pytest.fixture
def churn_words_pd():
    return pd.DataFrame(CHURN_WORDS).astype({"signed_up": "datetime64[ns]"})


@pytest.fixture
def churn_words_pl():
    return pl.DataFrame(CHURN_WORDS)


@pytest.fixture
def rates_by_period():
    """The target rates of CHURNS for each period, worked by hand in data/dates.py."""
    return {
        "week": dates.churns_by_week(),
        "month": dates.churns_by_month(),
        "quarter": dates.churns_by_quarter(),
        "year": dates.churns_by_year(),
    }


@pytest.fixture
def churns_by_day_first_four():
    """The first four rows of CHURNS by day, worked by hand in data/dates.py."""
    return dates.churns_by_day_first_four()


@pytest.fixture
def churns_first_three_by_month():
    """The first three rows of CHURNS by month, a single period, worked by hand in data/dates.py."""
    return dates.churns_first_three_by_month()


@pytest.fixture
def no_rates_table():
    """The empty target rate over time table, worked by hand in data/dates.py."""
    return dates.no_rates_table()


# --- text --------------------------------------------------------------------


@pytest.fixture
def notes_pd():
    return pd.DataFrame(NOTES)


@pytest.fixture
def notes_pl():
    return pl.DataFrame(NOTES)


@pytest.fixture
def notes_lengths():
    """The text length summary of NOTES' "note", "tag" and "reply", worked by hand in data/text.py."""
    return text.notes_lengths()


@pytest.fixture
def notes_lengths_display():
    """The text length summary of NOTES' "note", "tag" and "reply" as displayed, worked by hand in data/text.py."""
    return text.notes_lengths_display()


@pytest.fixture
def length_table():
    """Build an expected text_length_summary table from {column name: [n, n_unique, chars_min, ...]}."""
    return text.length_table


@pytest.fixture
def reviews_pd():
    return pd.DataFrame(REVIEWS)


@pytest.fixture
def reviews_pl():
    return pl.DataFrame(REVIEWS)


@pytest.fixture
def thirds_pd():
    return pd.DataFrame(THIRDS)


@pytest.fixture
def thirds_pl():
    return pl.DataFrame(THIRDS)


@pytest.fixture
def colours_pd():
    return pd.DataFrame(COLOURS)


@pytest.fixture
def colours_pl():
    return pl.DataFrame(COLOURS)


@pytest.fixture
def pets_pd():
    return pd.DataFrame(PETS)


@pytest.fixture
def pets_pl():
    return pl.DataFrame(PETS)


@pytest.fixture
def topics_pd():
    return pd.DataFrame(TOPICS)


@pytest.fixture
def topics_pl():
    return pl.DataFrame(TOPICS)


@pytest.fixture
def notes_100_pd():
    """many_notes(100): as many rows as the polars max_rows tests sample."""
    return pd.DataFrame(many_notes(100))


@pytest.fixture
def notes_100_pl():
    """many_notes(100): as many rows as the polars max_rows tests sample."""
    return pl.DataFrame(many_notes(100))


@pytest.fixture
def notes_1000_pl():
    """many_notes(1_000): more rows than the polars max_rows tests sample."""
    return pl.DataFrame(many_notes(1_000))


# --- quick_models ------------------------------------------------------------


@pytest.fixture
def splits_pd():
    return pd.DataFrame(SPLITS)


@pytest.fixture
def splits_worked_by_hand():
    """The best single splits of SPLITS against churned, worked by hand in data/quick_models.py."""
    return quick_models.splits_worked_by_hand()


@pytest.fixture
def make_splits_table():
    """Build an expected best single splits table from rows."""
    return quick_models.splits_table


@pytest.fixture
def sliver_pd():
    return pd.DataFrame(SLIVER)


@pytest.fixture
def planted_pd():
    """quick_models.planted(): churned follows calls; tenure, plan and spend are noise."""
    return pd.DataFrame(quick_models.planted())


@pytest.fixture
def planted_pair_pd():
    """1,000 seeded rows where colour and size predict churned only together."""
    return pd.DataFrame(quick_models.planted_pair())
