"""LightGBM's built-in importance: the gain, split counts and SHAP values a LightGBM experiment writes into its record.

SHAP values cannot be worked out by hand, so the tests check what must be
true of them: a row's contributions add up to its log odds, and the same
data and seed give the same table.
"""

import copy
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import lightgbm_model

from data.pipeline_evaluation_tables import LIGHTGBM_FILES, PNG_SIGNATURE
from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import run, saved_model
from data.pipeline_settings import EXPERIMENT, LOGISTIC, SCORECARD_EXPERIMENT

# A random forest: LightGBM needs rows or features sampled for each tree, so the settings give both.
RANDOM_FOREST = EXPERIMENT["hyperparameters"] | {
    "boosting_type": "rf",
    "n_estimators": 50,
    "subsample": 0.632,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
}


def experiment(**settings) -> dict:
    """A deep copy of EXPERIMENT with the settings given replaced or added."""
    result = copy.deepcopy(EXPERIMENT)
    result.update(copy.deepcopy(settings))
    return result


def the_test_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The test rows of df, as EXPERIMENT's split assigns them."""
    return df[pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"]


def treated_features(tmp_path, df: pd.DataFrame, name="record") -> pd.DataFrame:
    """The features of EXPERIMENT in df, with the categories the record in tmp_path / name learned applied."""
    learned = json.loads((tmp_path / name / "treatment.json").read_text(encoding="utf-8"))[0]["learned"]
    return pipeline.apply_categories(df[EXPERIMENT["features"]], learned)


# --- SHAP values ---------------------------------------------------------------


@pytest.mark.parametrize("hyperparameters", [EXPERIMENT["hyperparameters"], RANDOM_FOREST], ids=["gbdt", "rf"])
def test_each_rows_contributions_and_the_expected_value_add_up_to_the_log_odds_of_its_prediction(
    tmp_path, hyperparameters
):
    run(tmp_path, experiment(hyperparameters=hyperparameters))
    model = saved_model(tmp_path / "record")
    x = treated_features(tmp_path, the_test_rows(experiment_rows()))

    contributions = lightgbm_model.lightgbm_shap_values(model, x)

    assert list(contributions.columns) == [*EXPERIMENT["features"], "expected_value"]
    assert contributions.index.equals(x.index)
    prediction = model.predict_proba(x)[:, 1]
    np.testing.assert_allclose(contributions.sum(axis=1), np.log(prediction / (1 - prediction)), atol=1e-9)


# --- the table -----------------------------------------------------------------


def test_a_lightgbm_experiment_writes_the_gain_splits_and_mean_absolute_shap_of_each_column_the_largest_gain_first(
    tmp_path,
):
    run(tmp_path)
    model = saved_model(tmp_path / "record")
    x = treated_features(tmp_path, the_test_rows(experiment_rows()))

    importance = pd.read_csv(tmp_path / "record" / "lightgbm_importance.csv")

    assert list(importance.columns) == ["feature", "gain", "splits", "mean_abs_shap"]
    assert sorted(importance["feature"]) == sorted(x.columns)
    assert importance["gain"].is_monotonic_decreasing
    assert (importance["splits"] > 0).all()
    # The test rows are fewer than 10,000, so the SHAP values are of every one of them.
    mean_abs_shap = lightgbm_model.lightgbm_shap_values(model, x).drop(columns="expected_value").abs().mean()
    np.testing.assert_allclose(importance["mean_abs_shap"], mean_abs_shap[importance["feature"]])


def test_a_model_that_stopped_early_gives_the_gain_splits_and_shap_of_the_trees_it_kept(tmp_path):
    many_trees = EXPERIMENT["hyperparameters"] | {"n_estimators": 2000}
    run(tmp_path, experiment(hyperparameters=many_trees, early_stopping_rounds=20), name="stopped")
    kept = saved_model(tmp_path / "stopped").booster_.num_trees()
    assert kept < 2000

    # The same data and seed with only the trees kept, and no early stopping, fit the same trees.
    run(tmp_path, experiment(hyperparameters=many_trees | {"n_estimators": kept}), name="kept_trees")

    stopped = pd.read_csv(tmp_path / "stopped" / "lightgbm_importance.csv")
    kept_trees = pd.read_csv(tmp_path / "kept_trees" / "lightgbm_importance.csv")
    pd.testing.assert_frame_equal(stopped, kept_trees)


def many_rows(copies: int) -> pd.DataFrame:
    """experiment_rows() repeated, each copy's customers given their own keys."""
    rows = experiment_rows()
    return pd.concat(
        [rows.assign(customer_id=rows["customer_id"] + f"_{copy_number}") for copy_number in range(copies)],
        ignore_index=True,
    )


@pytest.mark.parametrize("copies", [1, 130], ids=["fewer_test_rows", "more_than_10000_test_rows"])
def test_the_same_data_settings_and_seed_give_the_same_table(tmp_path, copies):
    df = many_rows(copies)
    if copies > 1:
        assert len(the_test_rows(df)) > 10_000

    run(tmp_path, df=df, name="first")
    run(tmp_path, df=df, name="second")

    first = pd.read_csv(tmp_path / "first" / "lightgbm_importance.csv")
    second = pd.read_csv(tmp_path / "second" / "lightgbm_importance.csv")
    pd.testing.assert_frame_equal(first, second)


# --- which experiments write it ------------------------------------------------

# An experiment of each algorithm but LightGBM.
OTHER_ALGORITHMS = {
    "logistic": LOGISTIC,
    "scorecard": SCORECARD_EXPERIMENT,
    "woe": EXPERIMENT | {"algorithm": "woe", "treatment": ["woe"], "hyperparameters": {}},
    "iv": EXPERIMENT | {"algorithm": "iv", "treatment": ["woe"], "hyperparameters": {}},
}


def test_a_lightgbm_experiment_writes_the_table_and_the_plot_as_png_without_opening_a_figure(tmp_path, shown_figures):
    run(tmp_path)

    assert (tmp_path / "record" / "lightgbm_importance.csv").is_file()
    assert (tmp_path / "record" / "lightgbm_importance.png").read_bytes()[:8] == PNG_SIGNATURE
    plt.show()
    assert plt.get_fignums() == []
    assert shown_figures == []


@pytest.mark.parametrize("algorithm", list(OTHER_ALGORITHMS))
def test_an_experiment_of_any_other_algorithm_writes_neither_file(tmp_path, algorithm):
    run(tmp_path, copy.deepcopy(OTHER_ALGORITHMS[algorithm]))

    assert [name for name in LIGHTGBM_FILES if (tmp_path / "record" / name).exists()] == []
    assert (tmp_path / "record" / "importance.csv").is_file()
