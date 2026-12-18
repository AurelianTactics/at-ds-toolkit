"""The checks before fitting stop an experiment with one line that names the column or the row set at fault."""

import copy

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import run
from data.pipeline_settings import EXPERIMENT

# --- the target --------------------------------------------------------------


def test_run_experiment_stops_when_the_target_has_missing_values(tmp_path):
    df = experiment_rows()
    df["churned"] = df["churned"].astype("float64")
    df.loc[[3, 10], "churned"] = np.nan

    with pytest.raises(ValueError, match=r"^Target 'churned' has 2 missing values\.$"):
        run(tmp_path, df=df)


@pytest.mark.parametrize("values", [[0, 1, 2], ["no", "yes", "no"], [0.0, 1.0, 0.5]])
def test_run_experiment_stops_when_the_target_is_not_binary(tmp_path, values):
    df = experiment_rows()
    df["churned"] = (values * len(df))[: len(df)]

    with pytest.raises(ValueError, match=r"^Target 'churned' must hold only 0/1 integers or True/False\.$"):
        run(tmp_path, df=df)


def test_run_experiment_takes_a_true_false_target(tmp_path):
    df = experiment_rows()
    df["churned"] = df["churned"].astype(bool)

    metrics = run(tmp_path, df=df)

    # Every metric is given, but the lift and capture rate of a top share raised to 10 rows, missing by rule.
    assert metrics.loc[~metrics["metric"].str.contains("_top_"), "value"].notna().all()


def test_run_experiment_stops_when_the_target_is_not_in_the_table(tmp_path):
    with pytest.raises(ValueError, match=r"^Column 'churned' is not in the DataFrame\.$"):
        run(tmp_path, df=experiment_rows().drop(columns="churned"))


# --- the key -----------------------------------------------------------------


def test_run_experiment_stops_when_the_key_has_duplicate_keys(tmp_path):
    df = experiment_rows()
    # Rows 5 and 9 share C00001 with row 1, and row 12 shares C00002 with row 2: two duplicate keys.
    df.loc[[5, 9], "customer_id"] = "C00001"
    df.loc[12, "customer_id"] = "C00002"

    with pytest.raises(ValueError, match=r"^Key 'customer_id' has 2 duplicate keys, such as 'C00001'\.$"):
        run(tmp_path, df=df)


def test_run_experiment_stops_when_the_key_is_not_in_the_table(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["split"]["by"] = "contract_type"

    with pytest.raises(ValueError, match=r"^Column 'customer_id' is not in the DataFrame\.$"):
        run(tmp_path, settings, experiment_rows().drop(columns="customer_id"))


def test_run_experiment_leaves_missing_values_of_the_key_out_of_the_duplicate_keys(tmp_path):
    df = experiment_rows()
    df.loc[[5, 9], "customer_id"] = None
    # The split hashes another column, which has no missing values.
    df["account"] = [f"A{number:05d}" for number in range(len(df))]
    settings = copy.deepcopy(EXPERIMENT)
    settings["split"]["by"] = "account"

    metrics = run(tmp_path, settings, df)

    assert metrics.drop_duplicates("row_set")["n"].sum() == len(df)


def test_run_experiment_stops_when_the_key_is_a_feature(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["features"] = ["tenure_months", "customer_id", "contract_type"]

    with pytest.raises(ValueError, match=r"^Key 'customer_id' is among the features: the key is never a feature\.$"):
        run(tmp_path, settings)

    assert not any(tmp_path.iterdir())


def test_run_experiment_stops_when_the_key_is_a_segment(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["segments"] = ["contract_type", "customer_id"]

    with pytest.raises(ValueError, match=r"^Key 'customer_id' is among the segments: the key is never a segment\.$"):
        run(tmp_path, settings)

    assert not any(tmp_path.iterdir())


# --- the features ------------------------------------------------------------


def test_run_experiment_stops_naming_every_feature_that_is_not_in_the_table(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["features"] = ["plan", "tenure_months", "income", "contract_type"]

    with pytest.raises(ValueError, match=r"^Features not in the DataFrame: 'plan', 'income'\.$"):
        run(tmp_path, settings)


# --- the row sets ------------------------------------------------------------


def row_sets_of(df: pd.DataFrame) -> pd.Series:
    """The row set of each row of df under EXPERIMENT's split."""
    return pipeline.assign_row_sets(df, EXPERIMENT["split"], EXPERIMENT["key"])


@pytest.mark.parametrize("row_set", ["training", "validation", "test"])
def test_run_experiment_stops_naming_a_row_set_that_is_empty(tmp_path, row_set):
    df = experiment_rows()
    # A row's row set follows from its own key alone, so the rows left keep theirs.
    df = df[row_sets_of(df) != row_set]

    with pytest.raises(ValueError, match=rf"^Row set {row_set!r} has no rows\.$"):
        run(tmp_path, df=df)


@pytest.mark.parametrize("row_set, target", [("training", 1), ("validation", 0), ("test", 1)])
def test_run_experiment_stops_naming_a_row_set_that_holds_a_single_class(tmp_path, row_set, target):
    df = experiment_rows()
    df.loc[row_sets_of(df) == row_set, "churned"] = target

    with pytest.raises(ValueError, match=rf"^Row set {row_set!r} holds a single class, {target}: it needs both\.$"):
        run(tmp_path, df=df)


def test_run_experiment_names_a_single_class_of_a_true_false_target_as_0_or_1(tmp_path):
    df = experiment_rows()
    df["churned"] = df["churned"].astype(bool)
    df.loc[row_sets_of(df) == "test", "churned"] = False

    with pytest.raises(ValueError, match=r"^Row set 'test' holds a single class, 0: it needs both\.$"):
        run(tmp_path, df=df)


# --- constant features -------------------------------------------------------


def test_run_experiment_stops_naming_every_feature_that_is_a_constant_column_in_the_training_rows(tmp_path):
    df = experiment_rows()
    training = row_sets_of(df) == "training"
    # Constant in the training rows only: the held-out rows keep their values, and a missing value is not a value.
    df.loc[training, "tenure_months"] = 12
    df.loc[training, "contract_type"] = "monthly"
    df.loc[df.index[training][:5], "contract_type"] = None

    with pytest.raises(
        ValueError,
        match=r"^Features that are constant columns in the training rows: 'tenure_months', 'contract_type'\.$",
    ):
        run(tmp_path, df=df)


def test_run_experiment_fits_a_feature_that_is_constant_only_in_the_held_out_rows(tmp_path):
    df = experiment_rows()
    df.loc[row_sets_of(df) != "training", "tenure_months"] = 12

    metrics = run(tmp_path, df=df)

    # Every metric is given, but the lift and capture rate of a top share raised to 10 rows, missing by rule.
    assert metrics.loc[~metrics["metric"].str.contains("_top_"), "value"].notna().all()
