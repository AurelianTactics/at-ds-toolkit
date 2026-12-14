"""The checks before fitting stop an experiment with one line that names the column or the row set at fault."""

import copy

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT


def run(tmp_path, df, settings=None) -> pd.DataFrame:
    """Run the experiment of EXPERIMENT, or of settings, on df, into tmp_path / "record"."""
    settings = copy.deepcopy(EXPERIMENT) if settings is None else settings
    return pipeline.run_experiment(settings, df, tmp_path / "record")


# --- the target --------------------------------------------------------------


def test_run_experiment_stops_when_the_target_has_missing_values(tmp_path):
    df = experiment_rows()
    df["churned"] = df["churned"].astype("float64")
    df.loc[[3, 10], "churned"] = np.nan

    with pytest.raises(ValueError, match=r"^Target 'churned' has 2 missing values\.$"):
        run(tmp_path, df)


@pytest.mark.parametrize("values", [[0, 1, 2], ["no", "yes", "no"], [0.0, 1.0, 0.5]])
def test_run_experiment_stops_when_the_target_is_not_binary(tmp_path, values):
    df = experiment_rows()
    df["churned"] = (values * len(df))[: len(df)]

    with pytest.raises(ValueError, match=r"^Target 'churned' must hold only 0/1 integers or True/False\.$"):
        run(tmp_path, df)


def test_run_experiment_takes_a_true_false_target(tmp_path):
    df = experiment_rows()
    df["churned"] = df["churned"].astype(bool)

    metrics = run(tmp_path, df)

    assert metrics["value"].notna().all()


def test_run_experiment_stops_when_the_target_is_not_in_the_table(tmp_path):
    with pytest.raises(ValueError, match=r"^Column 'churned' is not in the DataFrame\.$"):
        run(tmp_path, experiment_rows().drop(columns="churned"))


# --- the key -----------------------------------------------------------------


def test_run_experiment_stops_when_the_key_has_duplicate_keys(tmp_path):
    df = experiment_rows()
    # Rows 5 and 9 share C00001 with row 1, and row 12 shares C00002 with row 2: two duplicate keys.
    df.loc[[5, 9], "customer_id"] = "C00001"
    df.loc[12, "customer_id"] = "C00002"

    with pytest.raises(ValueError, match=r"^Key 'customer_id' has 2 duplicate keys, such as 'C00001'\.$"):
        run(tmp_path, df)


def test_run_experiment_stops_when_the_key_is_not_in_the_table(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["split"]["by"] = "contract_type"

    with pytest.raises(ValueError, match=r"^Column 'customer_id' is not in the DataFrame\.$"):
        run(tmp_path, experiment_rows().drop(columns="customer_id"), settings)


def test_run_experiment_leaves_missing_values_of_the_key_out_of_the_duplicate_keys(tmp_path):
    df = experiment_rows()
    df.loc[[5, 9], "customer_id"] = None
    # The split hashes another column, which has no missing values.
    df["account"] = [f"A{number:05d}" for number in range(len(df))]
    settings = copy.deepcopy(EXPERIMENT)
    settings["split"]["by"] = "account"

    metrics = run(tmp_path, df, settings)

    assert metrics["n"].sum() == len(df) * 2


# --- the features ------------------------------------------------------------


def test_run_experiment_stops_naming_every_feature_that_is_not_in_the_table(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["features"] = ["plan", "tenure_months", "income", "contract_type"]

    with pytest.raises(ValueError, match=r"^Features not in the DataFrame: 'plan', 'income'\.$"):
        run(tmp_path, experiment_rows(), settings)
