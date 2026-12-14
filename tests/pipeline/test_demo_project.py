"""The demo project runs on the customer-churn demo data: its pull's treatment, its features stage and an experiment."""

from pathlib import Path

import pandas as pd

from at_ds_toolkit import pipeline

DEMO_PROJECT = Path(__file__).parent.parent.parent / "projects" / "customer_churn"
PULL_SETTINGS = DEMO_PROJECT / "pull.yaml"
FEATURES_SETTINGS = DEMO_PROJECT / "features.yaml"
BASE_SETTINGS = DEMO_PROJECT / "experiments" / "base.yaml"

# The columns the demo project's feature functions add.
DEMO_FEATURES = ["channel_and_offer", "days_to_last_update"]


def test_the_demo_settings_files_pass_their_checks():
    pipeline.check_pull_settings(pipeline.read_settings(PULL_SETTINGS))
    pipeline.check_features_settings(pipeline.read_settings(FEATURES_SETTINGS))
    pipeline.check_experiment_settings(pipeline.read_settings(BASE_SETTINGS))


def test_the_demo_project_has_its_sql_file():
    sql = DEMO_PROJECT / pipeline.read_settings(PULL_SETTINGS)["sql"]

    assert "select" in sql.read_text(encoding="utf-8").lower()


def test_each_demo_stage_reads_the_table_the_stage_before_it_writes():
    pull = pipeline.read_settings(PULL_SETTINGS)
    features = pipeline.read_settings(FEATURES_SETTINGS)
    experiment = pipeline.read_settings(BASE_SETTINGS)

    assert features["read_table"] == pull["write_table"]
    assert experiment["table"] == features["write_table"]


def test_the_demo_pull_drops_the_duplicate_rows_and_reused_ids_and_treats_the_sentinels(churn_pd):
    pulled = pipeline.run_pull(pipeline.read_settings(PULL_SETTINGS), churn_pd, DEMO_PROJECT)

    # 5,000 rows, less 10 duplicate rows and the 12 rows of the 6 ids reused on different customers.
    assert len(pulled) == 4_978
    assert pulled["customer_id"].is_unique
    assert not pulled["income"].eq(-999).any()
    assert not pulled["plan"].eq("").any()
    assert sorted(pulled["referral_source"].dropna().unique()) == [
        "friend",
        "online ad",
        "partner store",
        "podcast",
        "web search",
    ]


def test_each_demo_feature_of_a_row_depends_on_that_row_only_so_nothing_is_fitted(churn_pd):
    settings = pipeline.read_settings(FEATURES_SETTINGS)

    on_all_rows = pipeline.run_features(settings, churn_pd, DEMO_PROJECT)
    on_some_rows = pipeline.run_features(settings, churn_pd.iloc[::7], DEMO_PROJECT)

    pd.testing.assert_frame_equal(on_some_rows[DEMO_FEATURES], on_all_rows[DEMO_FEATURES].iloc[::7])


def test_the_demo_project_runs_from_the_demo_csv_through_its_pull_features_and_experiment(tmp_path, churn_pd):
    settings = pipeline.read_settings(BASE_SETTINGS)

    # The demo csv stands in for the rows the pull's SQL returns.
    pulled = pipeline.run_pull(pipeline.read_settings(PULL_SETTINGS), churn_pd, DEMO_PROJECT)
    featured = pipeline.run_features(pipeline.read_settings(FEATURES_SETTINGS), pulled, DEMO_PROJECT)
    metrics = pipeline.run_experiment(settings, featured, tmp_path / "base")

    assert set(DEMO_FEATURES) <= set(settings["features"])
    record = tmp_path / "base"
    files = ["log.txt", "metrics.csv", "model.pkl", "settings.yaml", "treatment.json"]
    assert sorted(path.name for path in record.iterdir()) == files
    assert pipeline.read_settings(record / "settings.yaml") == settings
    pd.testing.assert_frame_equal(pd.read_csv(record / "metrics.csv"), metrics)
    assert metrics["n"].iloc[::2].sum() == len(pulled)
    assert metrics["value"].notna().all()
    # The demo data's churn follows its features, so the model ranks the test rows well above chance.
    test_auc = metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item()
    assert test_auc > 0.7
