"""No error of the pipeline quotes a value of the data: each gives a count or a column name (ADR 0009).

Each data error of the pipeline is raised on rows that hold a marker value,
in the column the error is about, and its message must not hold the marker.
"""

from pathlib import Path

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import run

REPO = Path(__file__).parent.parent.parent
DEMO_CSV = REPO / "data" / "customer_churn.csv"
BASE_SETTINGS = REPO / "projects" / "customer_churn" / "experiments" / "base.yaml"

# A text no message of the toolkit holds by chance, looked for with case ignored.
MARKER = "Zq7Marker"
# A number whose text no message of the toolkit holds by chance, for the errors about a number and its text.
MARKER_NUMBER = 7_319_043


def message_holds_a_marker(message: str) -> bool:
    """Whether the message holds MARKER, with case ignored, or the text of MARKER_NUMBER."""
    return MARKER.lower() in message.lower() or str(MARKER_NUMBER) in message


def duplicate_key(tmp_path):
    """Run an experiment whose key has a marker value on three rows."""
    df = experiment_rows()
    df.loc[[1, 5, 9], "customer_id"] = MARKER
    run(tmp_path, df=df)


def two_levels_with_the_same_text_for_categories(tmp_path):
    """Learn the categories of a feature that holds the marker number and the marker number's text."""
    pipeline.learn_categories(pd.DataFrame({"plan": [MARKER_NUMBER, str(MARKER_NUMBER), "basic"]}))


def two_levels_with_the_same_text_for_woe(tmp_path):
    """Learn the woe of a feature that holds the marker number and the marker number's text."""
    training = pd.DataFrame({"plan": [MARKER_NUMBER, str(MARKER_NUMBER), MARKER_NUMBER, "basic"]})
    pipeline.learn_woe(training, pd.Series([1, 0, 0, 1]), n_buckets=10, top_n=10, edges={})


DATA_ERRORS = {
    "duplicate key": duplicate_key,
    "two levels with the same text, categories": two_levels_with_the_same_text_for_categories,
    "two levels with the same text, woe": two_levels_with_the_same_text_for_woe,
}


@pytest.mark.parametrize("raise_error", DATA_ERRORS.values(), ids=DATA_ERRORS.keys())
def test_a_data_error_does_not_quote_the_marker_value(tmp_path, raise_error):
    with pytest.raises(ValueError) as raised:
        raise_error(tmp_path)

    assert not message_holds_a_marker(str(raised.value))


def test_the_duplicate_key_error_on_the_demo_csv_gives_the_count_of_duplicate_keys(tmp_path):
    # The demo csv before the pull's treatment, whose functions drop the rows of its 16 duplicate keys.
    df = pd.read_csv(DEMO_CSV, converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])

    with pytest.raises(ValueError, match=r"^Key 'customer_id' has 16 duplicate keys\.$"):
        pipeline.run_experiment(pipeline.read_settings(BASE_SETTINGS), df, tmp_path / "record")
