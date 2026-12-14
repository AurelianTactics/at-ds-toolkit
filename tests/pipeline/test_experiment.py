"""The experiment stage assigns the row sets, applies the treatment steps, fits the model, scores every row set and writes the record."""

import copy
import json
import pickle

import pandas as pd
import pytest
import yaml

from at_ds_toolkit import pipeline

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT

# The files of a record folder.
RECORD_FILES = ["log.txt", "metrics.csv", "model.pkl", "run_facts.yaml", "settings.yaml", "treatment.json"]


def run(tmp_path, df=None, settings=None, name="record") -> pd.DataFrame:
    """Run the experiment of EXPERIMENT, or of settings, on experiment_rows(), or on df, into tmp_path / name."""
    df = experiment_rows() if df is None else df
    settings = copy.deepcopy(EXPERIMENT) if settings is None else settings
    return pipeline.run_experiment(settings, df, tmp_path / name)


def test_run_experiment_writes_the_record_files(tmp_path):
    run(tmp_path)

    assert sorted(path.name for path in (tmp_path / "record").iterdir()) == RECORD_FILES


def test_run_experiment_writes_the_resolved_settings(tmp_path):
    run(tmp_path)

    written = yaml.safe_load((tmp_path / "record" / "settings.yaml").read_text(encoding="utf-8"))
    assert written == EXPERIMENT


def test_run_experiment_returns_the_metrics_table_and_writes_it_as_csv(tmp_path):
    metrics = run(tmp_path)

    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "record" / "metrics.csv"), metrics)


def test_run_experiment_gives_every_metric_of_all_rows_of_each_row_set(tmp_path):
    df = experiment_rows()
    row_sets = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id")

    metrics = run(tmp_path, df)

    assert metrics["row_set"].tolist() == ["training"] * 8 + ["validation"] * 8 + ["test"] * 8
    metrics_names = ["auc", "gini", "ks", "log_loss", "brier_score", "average_precision", "baseline", "mean_prediction"]
    assert metrics["metric"].tolist() == metrics_names * 3
    assert set(metrics["segment"]) == {"(all rows)"}
    assert set(metrics["level"]) == {"(all rows)"}
    for row_set in ["training", "validation", "test"]:
        in_set = metrics[metrics["row_set"] == row_set]
        assert in_set["n"].tolist() == [(row_sets == row_set).sum()] * 8
        assert in_set["n_positive"].tolist() == [df.loc[row_sets == row_set, "churned"].sum()] * 8
    assert metrics["value"].notna().all()
    # The target follows the features, so the model ranks the held-out rows better than chance.
    assert metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item() > 0.6


def test_run_experiment_writes_the_values_learned_from_the_training_rows_as_treatment_json(tmp_path):
    df = experiment_rows()
    training = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "training"

    run(tmp_path, df)

    written = json.loads((tmp_path / "record" / "treatment.json").read_text(encoding="utf-8"))
    learned = pipeline.learn_categories(df.loc[training, EXPERIMENT["features"]])
    assert written == [{"step": "categories", "learned": learned}]


def test_run_experiment_learns_nothing_from_the_validation_and_test_rows(tmp_path):
    df = experiment_rows()
    held_out = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") != "training"
    changed = df.copy()
    changed.loc[held_out, "contract_type"] = "a level only the held-out rows have"
    changed.loc[held_out, "tenure_months"] = 999
    changed.loc[held_out, "churned"] = 1 - changed.loc[held_out, "churned"]

    run(tmp_path, df, name="first")
    run(tmp_path, changed, name="changed")

    first = (tmp_path / "first" / "treatment.json").read_text(encoding="utf-8")
    assert (tmp_path / "changed" / "treatment.json").read_text(encoding="utf-8") == first


def test_run_experiment_fits_lightgbm_with_the_hyperparameters_unchanged_plus_the_seed(tmp_path):
    run(tmp_path)

    with open(tmp_path / "record" / "model.pkl", "rb") as file:
        model = pickle.load(file)
    params = model.get_params()
    assert {name: params[name] for name in EXPERIMENT["hyperparameters"]} == EXPERIMENT["hyperparameters"]
    assert params["random_state"] == 7
    assert model.n_features_in_ == 2


def test_run_experiment_saves_the_model_that_gave_the_metrics(tmp_path):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"

    metrics = run(tmp_path, df)

    with open(tmp_path / "record" / "model.pkl", "rb") as file:
        model = pickle.load(file)
    learned = json.loads((tmp_path / "record" / "treatment.json").read_text(encoding="utf-8"))[0]["learned"]
    x_test = pipeline.apply_categories(df.loc[test_rows, EXPERIMENT["features"]], learned)
    predictions = pd.Series(model.predict_proba(x_test)[:, 1], index=x_test.index)
    rescored = pipeline.metrics_table(pd.Series("test", index=x_test.index), df.loc[test_rows, "churned"], predictions)
    assert rescored["value"].iloc[-8:].tolist() == metrics["value"].iloc[-8:].tolist()


def test_run_experiment_gives_the_same_metrics_for_the_same_data_and_settings(tmp_path):
    first = run(tmp_path, name="first")
    second = run(tmp_path, name="second")

    pd.testing.assert_frame_equal(first, second)


def test_run_experiment_gives_other_metrics_with_another_split_seed(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["split"]["seed"] = 12

    first = run(tmp_path, name="first")
    other = run(tmp_path, settings=settings, name="other")

    assert first["n"].tolist() != other["n"].tolist()


def test_run_experiment_writes_a_log_of_the_row_sets_the_fit_and_the_main_metric(tmp_path, capsys):
    metrics = run(tmp_path)

    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    n_training = metrics.loc[0, "n"]
    validation_auc = metrics.loc[(metrics["row_set"] == "validation") & (metrics["metric"] == "auc"), "value"].item()
    assert f"{n_training:,} training rows" in log
    assert "Fitted lightgbm" in log
    assert f"auc on the validation rows: {validation_auc:.4f}" in log
    assert capsys.readouterr().out == log


def test_run_experiment_stops_on_a_settings_fault_before_writing_a_record(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"tabel": "CHURN"}

    with pytest.raises(ValueError, match=r"^Unknown experiment setting 'tabel'\.$"):
        run(tmp_path, settings=settings)
    assert not (tmp_path / "record").exists()


def test_run_experiment_says_the_record_folder_already_holds_files(tmp_path):
    (tmp_path / "record").mkdir()
    (tmp_path / "record" / "log.txt").write_text("an earlier experiment", encoding="utf-8")

    with pytest.raises(ValueError, match=r"^Record folder .*record already holds files\.$"):
        run(tmp_path)


def test_run_experiment_says_a_feature_is_not_in_the_dataframe(tmp_path):
    with pytest.raises(ValueError, match=r"^Features not in the DataFrame: 'contract_type'\.$"):
        run(tmp_path, df=experiment_rows().drop(columns="contract_type"))


def test_run_experiment_repeats_the_metrics_for_each_level_of_each_segment_and_adds_the_thresholds(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"], "thresholds": [0.5]}

    metrics = run(tmp_path, settings=settings)

    segment = metrics[(metrics["segment"] == "contract_type") & (metrics["metric"] == "auc")]
    for row_set in ["training", "validation", "test"]:
        assert segment.loc[segment["row_set"] == row_set, "level"].tolist() == ["monthly", "yearly", "two_year"]
    assert {"precision_at_0.5", "recall_at_0.5"} <= set(metrics["metric"])
    # Each level of the training rows holds more than 30 rows of both classes, so its metrics are worked out.
    training = metrics[(metrics["segment"] == "contract_type") & (metrics["row_set"] == "training")]
    assert (training["n"] >= 30).all()
    assert training.loc[~training["metric"].str.startswith("precision"), "value"].notna().all()


def test_run_experiment_gives_missing_metrics_to_a_level_with_fewer_rows_than_min_segment_rows(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"], "min_segment_rows": 1000}

    metrics = run(tmp_path, settings=settings)

    assert metrics.loc[metrics["segment"] == "contract_type", "value"].isna().all()
    assert metrics.loc[metrics["segment"] == "(all rows)", "value"].notna().all()


def test_run_experiment_logs_the_main_metric_of_all_the_validation_rows_when_there_are_segments(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"], "main_metric": "ks"}

    metrics = run(tmp_path, settings=settings)

    is_main = (metrics["row_set"] == "validation") & (metrics["segment"] == "(all rows)") & (metrics["metric"] == "ks")
    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    assert f"ks on the validation rows: {metrics.loc[is_main, 'value'].item():.4f}" in log


def test_run_experiment_says_a_segment_is_not_in_the_dataframe(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["region"]}

    with pytest.raises(ValueError, match=r"^Column 'region' is not in the DataFrame\.$"):
        run(tmp_path, settings=settings)


def test_run_experiment_says_in_the_run_facts_when_no_git_commit_was_passed(tmp_path):
    run(tmp_path)

    facts = yaml.safe_load((tmp_path / "record" / "run_facts.yaml").read_text(encoding="utf-8"))
    assert facts["git_commit"] == "(none passed)"
