"""The demo project's experiment runs on the customer-churn demo data and writes its record."""

from pathlib import Path

import pandas as pd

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
