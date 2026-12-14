"""The demo project's experiments run on the customer-churn demo data and write their records."""

from pathlib import Path

import pandas as pd

from at_ds_toolkit import pipeline

DEMO_PROJECT = Path(__file__).parent.parent.parent / "projects" / "customer_churn"
BASE_SETTINGS = DEMO_PROJECT / "experiments" / "base.yaml"
LOGISTIC_SETTINGS = DEMO_PROJECT / "experiments" / "logistic.yaml"


def test_the_demo_experiment_settings_file_passes_the_check():
    pipeline.check_experiment_settings(pipeline.read_settings(BASE_SETTINGS))


def test_the_demo_experiment_runs_on_the_demo_csv_and_writes_its_record(tmp_path, churn_pd):
    settings = pipeline.read_settings(BASE_SETTINGS)

    metrics = pipeline.run_experiment(settings, churn_pd, tmp_path / "base")

    record = tmp_path / "base"
    files = ["log.txt", "metrics.csv", "model.pkl", "settings.yaml", "treatment.json"]
    assert sorted(path.name for path in record.iterdir()) == files
    assert pipeline.read_settings(record / "settings.yaml") == settings
    pd.testing.assert_frame_equal(pd.read_csv(record / "metrics.csv"), metrics)
    assert metrics["n"].iloc[::2].sum() == len(churn_pd)
    assert metrics["value"].notna().all()
    # The demo data's churn follows its features, so the model ranks the test rows well above chance.
    test_auc = metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item()
    assert test_auc > 0.7


def test_the_demo_logistic_regression_settings_file_passes_the_check():
    pipeline.check_experiment_settings(pipeline.read_settings(LOGISTIC_SETTINGS))


def test_the_demo_logistic_regression_runs_on_the_demo_csv_and_writes_its_coefficients(tmp_path, churn_pd):
    settings = pipeline.read_settings(LOGISTIC_SETTINGS)

    metrics = pipeline.run_experiment(settings, churn_pd, tmp_path / "logistic")

    coefficients = pd.read_csv(tmp_path / "logistic" / "coefficients.csv")
    assert coefficients["feature"].iloc[0] == "(intercept)"
    assert "tenure_months" in coefficients["feature"].tolist()
    assert "plan=(missing)" in coefficients["feature"].tolist()
    assert metrics["value"].notna().all()
    # A sum of one term per feature cannot follow the channel and offer pair, so logistic regression ranks the test
    # rows less well than LightGBM (0.776), but still well above chance (0.699).
    test_auc = metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item()
    assert test_auc > 0.65
