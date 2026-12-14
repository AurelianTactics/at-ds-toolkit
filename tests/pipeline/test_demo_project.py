"""The demo project's experiments run on the customer-churn demo data and write their records."""

import pickle
from pathlib import Path

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

DEMO_PROJECT = Path(__file__).parent.parent.parent / "projects" / "customer_churn"
BASE_SETTINGS = DEMO_PROJECT / "experiments" / "base.yaml"


def test_the_demo_experiment_settings_file_passes_the_check():
    pipeline.check_experiment_settings(pipeline.read_settings(BASE_SETTINGS))


def test_the_demo_experiment_runs_on_the_demo_csv_and_writes_its_record(tmp_path, churn_pd):
    settings = pipeline.read_settings(BASE_SETTINGS)
    # The demo data's key has 16 duplicate keys, which stop an experiment before fitting, so their rows are left out.
    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / "base")

    record = tmp_path / "base"
    files = ["log.txt", "metrics.csv", "model.pkl", "settings.yaml", "treatment.json"]
    assert sorted(path.name for path in record.iterdir()) == files
    assert pipeline.read_settings(record / "settings.yaml") == settings
    pd.testing.assert_frame_equal(pd.read_csv(record / "metrics.csv"), metrics)
    assert metrics["n"].iloc[::2].sum() == len(df)
    assert metrics["value"].notna().all()
    # The demo data's churn follows its features, so the model ranks the test rows well above chance.
    test_auc = metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item()
    assert test_auc > 0.7


@pytest.mark.parametrize("name", ["woe", "iv"])
def test_the_demo_woe_and_iv_experiment_settings_files_pass_the_check(name):
    pipeline.check_experiment_settings(pipeline.read_settings(DEMO_PROJECT / "experiments" / f"{name}.yaml"))


@pytest.mark.parametrize("name", ["woe", "iv"])
def test_the_demo_woe_and_iv_experiments_run_on_the_demo_csv_and_save_their_model_as_tables(tmp_path, churn_pd, name):
    settings = pipeline.read_settings(DEMO_PROJECT / "experiments" / f"{name}.yaml")
    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / name)

    files = ["log.txt", "metrics.csv", "model.json", "settings.yaml", "treatment.json"]
    assert sorted(path.name for path in (tmp_path / name).iterdir()) == files
    assert settings["algorithm"] == name
    assert metrics["value"].notna().all()
    # Even with the features taken as independent, the WoE tables rank the test rows above chance.
    assert auc_on_the_test_rows(metrics) > 0.65


@pytest.mark.parametrize("name", ["early_stopping.yaml", "random_forest.yaml"])
def test_the_demo_lightgbm_experiment_settings_files_pass_the_check(name):
    pipeline.check_experiment_settings(pipeline.read_settings(DEMO_PROJECT / "experiments" / name))


def test_the_demo_early_stopping_experiment_keeps_fewer_trees_than_its_most(tmp_path, churn_pd):
    settings = pipeline.read_settings(DEMO_PROJECT / "experiments" / "early_stopping.yaml")

    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / "early_stopping")

    with open(tmp_path / "early_stopping" / "model.pkl", "rb") as file:
        kept = pickle.load(file).booster_.num_trees()
    assert kept < settings["hyperparameters"]["n_estimators"]
    log = (tmp_path / "early_stopping" / "log.txt").read_text(encoding="utf-8")
    assert f"Early stopping kept {kept:,} trees of at most 2,000" in log
    assert auc_on_the_test_rows(metrics) > 0.7


def test_the_demo_random_forest_experiment_fits_every_tree_of_a_random_forest(tmp_path, churn_pd):
    settings = pipeline.read_settings(DEMO_PROJECT / "experiments" / "random_forest.yaml")

    df = churn_pd.drop_duplicates("customer_id", keep=False)

    metrics = pipeline.run_experiment(settings, df, tmp_path / "random_forest")

    with open(tmp_path / "random_forest" / "model.pkl", "rb") as file:
        model = pickle.load(file)
    assert model.get_params()["boosting_type"] == "rf"
    assert model.booster_.num_trees() == settings["hyperparameters"]["n_estimators"]
    assert auc_on_the_test_rows(metrics) > 0.7


def auc_on_the_test_rows(metrics: pd.DataFrame) -> float:
    """The AUC on the test rows of a metrics table."""
    return metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item()
