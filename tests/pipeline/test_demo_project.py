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

    metrics = pipeline.run_experiment(settings, churn_pd, tmp_path / "base")

    record = tmp_path / "base"
    files = ["log.txt", "metrics.csv", "model.pkl", "settings.yaml", "treatment.json"]
    assert sorted(path.name for path in record.iterdir()) == files
    assert pipeline.read_settings(record / "settings.yaml") == settings
    # The plan "" is a level of its own, which pandas would read back as missing but for keep_default_na.
    written = pd.read_csv(record / "metrics.csv", keep_default_na=False, na_values={"value": [""]})
    pd.testing.assert_frame_equal(written, metrics)
    all_rows = metrics[metrics["segment"] == "(all rows)"]
    assert all_rows.drop_duplicates("row_set")["n"].sum() == len(churn_pd)
    assert all_rows["value"].notna().all()
    assert set(metrics["segment"]) == {"(all rows)", "plan", "tenure_months"}
    # The demo data's churn follows its features, so the model ranks the test rows well above chance.
    test_auc = all_rows.loc[(all_rows["row_set"] == "test") & (all_rows["metric"] == "auc"), "value"].item()
    assert test_auc > 0.7
