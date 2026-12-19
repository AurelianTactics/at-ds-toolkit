"""No error of the pipeline quotes a value of the data: each gives a count or a column name (ADR 0009).

Each data error of the pipeline is raised on rows that hold a marker value,
in the column the error is about, and its message must not hold the marker.
An error that names a setting's value, a column, a file or a table is not
about a value of the data, and is not here. Two errors quote text the
toolkit fixes, never one a marker could be: the class, 0 or 1, of a row set
that holds a single class, and a value whose text is one of the toolkit's
own labels, such as ``(other)``, which is left out here.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_experiment import experiment_rows
from data.pipeline_project import PULL, write_project
from data.pipeline_runs import run
from data.pipeline_settings import EXPERIMENT, LOGISTIC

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


def rows_with_a_marker_contract_type() -> pd.DataFrame:
    """experiment_rows() with the marker as the contract type of every tenth row."""
    df = experiment_rows()
    df.loc[df.index % 10 == 0, "contract_type"] = MARKER
    return df


# --- the checks before fitting -----------------------------------------------


def target_not_binary(tmp_path):
    """Run an experiment whose target is the marker on three rows."""
    df = experiment_rows()
    df["churned"] = df["churned"].astype(object)
    df.loc[[1, 5, 9], "churned"] = MARKER
    run(tmp_path, df=df)


def target_missing(tmp_path):
    """Run an experiment whose target is missing on two rows, and whose contract type holds the marker."""
    df = rows_with_a_marker_contract_type()
    df["churned"] = df["churned"].astype("float64")
    df.loc[[3, 7], "churned"] = np.nan
    run(tmp_path, df=df)


def duplicate_key(tmp_path):
    """Run an experiment whose key has a marker value on three rows."""
    df = experiment_rows()
    df.loc[[1, 5, 9], "customer_id"] = MARKER
    run(tmp_path, df=df)


def single_class_in_a_row_set(tmp_path):
    """Run an experiment whose target is 0 in every row, and whose contract type holds the marker."""
    df = rows_with_a_marker_contract_type()
    df["churned"] = 0
    run(tmp_path, df=df)


def constant_feature(tmp_path):
    """Run an experiment whose contract type is the marker in every row."""
    df = experiment_rows()
    df["contract_type"] = MARKER
    run(tmp_path, df=df)


# --- the row sets ------------------------------------------------------------


def date_not_a_date(tmp_path):
    """Assign row sets by dates read from a column of the marker text."""
    df = experiment_rows()
    df["signup_date"] = MARKER
    split = {"method": "dates", "train": ["2023-01-01", "2023-06-30"], "test": ["2023-07-01", "2023-07-31"]}
    pipeline.assign_row_sets(df, split | {"validation": ["2023-08-01", "2023-08-31"]}, "customer_id", "signup_date")


def missing_value_in_the_hashed_column(tmp_path):
    """Assign row sets by the hash of a column that holds the marker and a missing value."""
    df = experiment_rows()
    df.loc[1, "customer_id"] = MARKER
    df.loc[2, "customer_id"] = None
    pipeline.assign_row_sets(df, EXPERIMENT["split"] | {"by": "customer_id"}, "customer_id")


# --- the treatment steps -----------------------------------------------------


def two_levels_with_the_same_text_for_categories(tmp_path):
    """Learn the categories of a feature that holds the marker number and the marker number's text."""
    pipeline.learn_categories(pd.DataFrame({"plan": [MARKER_NUMBER, str(MARKER_NUMBER), "basic"]}))


def two_levels_with_the_same_text_for_woe(tmp_path):
    """Learn the woe of a feature that holds the marker number and the marker number's text."""
    training = pd.DataFrame({"plan": [MARKER_NUMBER, str(MARKER_NUMBER), MARKER_NUMBER, "basic"]})
    pipeline.learn_woe(training, pd.Series([1, 0, 0, 1]), n_buckets=10, top_n=10, edges={})


def woe_edges_for_a_feature_that_is_not_numeric(tmp_path):
    """Learn the woe of a feature of marker text, with edges given for it."""
    training = pd.DataFrame({"plan": [MARKER, "basic", MARKER, "basic"]})
    pipeline.learn_woe(training, pd.Series([1, 0, 0, 1]), n_buckets=10, top_n=10, edges={"plan": [1.0]})


def two_one_hot_columns_from_levels_that_differ_in_case(tmp_path):
    """Learn the one_hot step of a feature whose two levels are the marker in two cases."""
    pipeline.learn_one_hot(pd.DataFrame({"plan": [MARKER, MARKER.lower(), "basic"]}), top_n=10)


def two_one_hot_columns_from_the_levels_of_two_features(tmp_path):
    """Learn the one_hot step of two features whose levels, with the marker in them, give one column name."""
    training = pd.DataFrame({"a_b": [MARKER, "c"], "a": [f"b_{MARKER}", "d"]})
    pipeline.learn_one_hot(training, top_n=10)


def scale_of_a_feature_with_one_value(tmp_path):
    """Learn the scale step of a feature that is the marker number in every row."""
    pipeline.learn_scale(pd.DataFrame({"income": [MARKER_NUMBER] * 3}), one_hot_columns=[])


# --- the algorithms ----------------------------------------------------------


def logistic_feature_not_numeric(tmp_path):
    """Run logistic regression with no treatment step on a contract type that holds the marker."""
    settings = copy.deepcopy(LOGISTIC) | {"treatment": [], "treatment_settings": {}}
    run(tmp_path, settings, rows_with_a_marker_contract_type())


def logistic_missing_value(tmp_path):
    """Run logistic regression with only the one_hot step on a missing tenure and a contract type with the marker."""
    df = rows_with_a_marker_contract_type()
    df["tenure_months"] = df["tenure_months"].astype("float64")
    df.loc[df.index % 7 == 0, "tenure_months"] = np.nan
    settings = copy.deepcopy(LOGISTIC) | {"treatment": ["one_hot"]}
    run(tmp_path, settings, df)


def monotonic_feature_not_numeric(tmp_path):
    """Run LightGBM held to a direction on a contract type that holds the marker."""
    run(tmp_path, copy.deepcopy(EXPERIMENT) | {"monotonic": {"contract_type": 1}}, rows_with_a_marker_contract_type())


# --- the pull ----------------------------------------------------------------


def column_that_looks_like_pii(tmp_path):
    """Pull rows with a column of emails that hold the marker, named in neither list."""
    rows = pd.DataFrame({"id": [1, 2, 3], "amount": [5.0, 1.0, 2.0], "contact": [f"{MARKER}@example.com"] * 3})
    pipeline.run_pull(copy.deepcopy(PULL) | {"treatment_functions": []}, rows, write_project(tmp_path))


# Each data error: the function that raises it, and the start of its message, so the error raised is the one meant.
DATA_ERRORS = {
    "target not binary": (target_not_binary, "Target 'churned' must hold only"),
    "target missing": (target_missing, "Target 'churned' has 2 missing values"),
    "duplicate key": (duplicate_key, "Key 'customer_id' has 1 duplicate keys"),
    "single class in a row set": (single_class_in_a_row_set, "Row set 'test' holds a single class"),
    "constant feature": (constant_feature, "Features that are constant columns"),
    "date not a date": (date_not_a_date, "Column 'signup_date', which the split by dates reads"),
    "missing value in the hashed column": (missing_value_in_the_hashed_column, "Column 'customer_id', which the split"),
    "two levels with the same text, categories": (two_levels_with_the_same_text_for_categories, "Feature 'plan'"),
    "two levels with the same text, woe": (two_levels_with_the_same_text_for_woe, "Feature 'plan'"),
    "woe edges for a feature that is not numeric": (woe_edges_for_a_feature_that_is_not_numeric, "Setting 'treatment"),
    "two one_hot columns from levels that differ in case": (
        two_one_hot_columns_from_levels_that_differ_in_case,
        "The one_hot step",
    ),
    "two one_hot columns from the levels of two features": (
        two_one_hot_columns_from_the_levels_of_two_features,
        "The one_hot step",
    ),
    "scale of a feature with one value": (scale_of_a_feature_with_one_value, "Feature 'income' has one value"),
    "logistic feature not numeric": (logistic_feature_not_numeric, "Logistic regression needs every feature numeric"),
    "logistic missing value": (logistic_missing_value, "Logistic regression cannot use missing values"),
    "monotonic feature not numeric": (monotonic_feature_not_numeric, "Feature 'contract_type' of the setting"),
    "column that looks like pii": (column_that_looks_like_pii, "These columns look like PII"),
}


@pytest.mark.parametrize(("raise_error", "start"), DATA_ERRORS.values(), ids=DATA_ERRORS.keys())
def test_a_data_error_does_not_quote_the_marker_value(tmp_path, raise_error, start):
    with pytest.raises(ValueError) as raised:
        raise_error(tmp_path)

    message = str(raised.value)
    assert message.startswith(start)
    assert not message_holds_a_marker(message)


def test_the_duplicate_key_error_on_the_demo_csv_gives_the_count_of_duplicate_keys(tmp_path):
    # The demo csv before the pull's treatment, whose functions drop the rows of its 16 duplicate keys.
    df = pd.read_csv(DEMO_CSV, converters={"plan": str}, parse_dates=["dob", "signup_date", "last_updated"])

    with pytest.raises(ValueError, match=r"^Key 'customer_id' has 16 duplicate keys\.$"):
        pipeline.run_experiment(pipeline.read_settings(BASE_SETTINGS), df, tmp_path / "record")
