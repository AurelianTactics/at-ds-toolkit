"""The demo project's experiment runs on the customer-churn demo data and writes its record."""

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


# --- the ablations of the base file -------------------------------------------------

EXPERIMENTS = DEMO_PROJECT / "experiments"


def test_the_demo_project_has_a_base_file_and_ablations_of_it():
    ablations = [path.name for path in sorted(EXPERIMENTS.glob("*.yaml")) if "base" in pipeline.read_settings(path)]

    assert ablations == ["drop_income.yaml", "fewer_leaves.yaml"]


def test_every_demo_experiment_settings_file_resolves_to_settings_that_pass_the_check():
    for path in sorted(EXPERIMENTS.glob("*.yaml")):
        pipeline.check_experiment_settings(pipeline.resolve_experiment_settings(path))


def test_the_drop_income_ablation_is_the_base_without_income():
    base = pipeline.read_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "drop_income.yaml")

    features = [name for name in base["features"] if name != "income"]
    hypothesis = "Income adds nothing once tenure, plan and the other features are known."
    assert settings == {**base, "features": features, "hypothesis": hypothesis}


def test_the_fewer_leaves_ablation_changes_num_leaves_and_keeps_the_other_hyperparameters():
    base = pipeline.read_settings(BASE_SETTINGS)

    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "fewer_leaves.yaml")

    hyperparameters = {**base["hyperparameters"], "num_leaves": 7}
    hypothesis = "Trees of 7 leaves rank the validation rows as well as trees of 15."
    assert settings == {**base, "hyperparameters": hyperparameters, "hypothesis": hypothesis}


def test_a_demo_ablation_writes_its_resolved_settings_and_hypothesis_into_its_record(tmp_path, churn_pd):
    settings = pipeline.resolve_experiment_settings(EXPERIMENTS / "drop_income.yaml")
    # The demo data's duplicate keys stop an experiment before fitting, so their rows are left out.
    df = churn_pd.drop_duplicates("customer_id", keep=False)

    pipeline.run_experiment(settings, df, tmp_path / "drop_income")

    recorded = pipeline.read_settings(tmp_path / "drop_income" / "settings.yaml")
    assert recorded == settings
    assert recorded["hypothesis"] == "Income adds nothing once tenure, plan and the other features are known."
    assert "base" not in recorded
    assert "income" not in recorded["features"]


# --- the LightGBM experiments, whole settings files ---------------------------------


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
