"""The experiment stage assigns the row sets, applies the treatment steps, fits the model, scores every row set and writes the record."""

import copy
import json
import pickle

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from at_ds_toolkit import pipeline

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT, LOGISTIC

# The files of a record folder.
RECORD_FILES = ["log.txt", "metrics.csv", "model.pkl", "settings.yaml", "treatment.json"]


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


def test_run_experiment_gives_auc_and_log_loss_of_all_rows_of_each_row_set(tmp_path):
    df = experiment_rows()
    row_sets = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id")

    metrics = run(tmp_path, df)

    assert metrics["row_set"].tolist() == ["training", "training", "validation", "validation", "test", "test"]
    assert metrics["metric"].tolist() == ["auc", "log_loss"] * 3
    assert set(metrics["segment"]) == {"(all rows)"}
    assert set(metrics["level"]) == {"(all rows)"}
    for row_set in ["training", "validation", "test"]:
        in_set = metrics[metrics["row_set"] == row_set]
        assert in_set["n"].tolist() == [(row_sets == row_set).sum()] * 2
        assert in_set["n_positive"].tolist() == [df.loc[row_sets == row_set, "churned"].sum()] * 2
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
    assert rescored["value"].iloc[-2:].tolist() == metrics["value"].iloc[-2:].tolist()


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
    with pytest.raises(ValueError, match=r"^Column 'contract_type' is not in the DataFrame\.$"):
        run(tmp_path, df=experiment_rows().drop(columns="contract_type"))


# --- logistic regression with impute, scale and one_hot ---------------------


def rows_with_missing_tenure() -> pd.DataFrame:
    """experiment_rows() with tenure_months missing in every tenth row, of every row set."""
    df = experiment_rows()
    df["tenure_months"] = df["tenure_months"].astype("float64")
    df.loc[df.index % 10 == 0, "tenure_months"] = np.nan
    return df


def logistic_record(tmp_path, name="record") -> dict:
    """Run LOGISTIC on rows_with_missing_tenure() into tmp_path / name, and return the metrics and the record's files."""
    metrics = run(tmp_path, rows_with_missing_tenure(), copy.deepcopy(LOGISTIC), name)
    folder = tmp_path / name
    with open(folder / "model.pkl", "rb") as file:
        model = pickle.load(file)
    return {
        "metrics": metrics,
        "model": model,
        "treatment": json.loads((folder / "treatment.json").read_text(encoding="utf-8")),
        "coefficients": pd.read_csv(folder / "coefficients.csv"),
    }


def test_run_experiment_learns_the_treatment_steps_in_the_order_the_settings_list_them(tmp_path):
    df = rows_with_missing_tenure()
    training = df.loc[pipeline.assign_row_sets(df, LOGISTIC["split"], "customer_id") == "training"]

    treatment = logistic_record(tmp_path)["treatment"]

    assert [step["step"] for step in treatment] == ["impute", "scale", "one_hot"]
    median = training["tenure_months"].median()
    assert treatment[0]["learned"] == {"tenure_months": median}
    # scale learns from the rows impute left: the missing values filled with the median.
    imputed = training["tenure_months"].fillna(median)
    assert treatment[1]["learned"] == {"tenure_months": {"mean": imputed.mean(), "std": imputed.std(ddof=0)}}
    # one_hot keeps the top 2 of treatment_settings: monthly (half the rows) and yearly (three in ten).
    assert treatment[2]["learned"] == {"contract_type": ["monthly", "yearly"]}


def test_run_experiment_learns_no_treatment_value_from_the_validation_and_test_rows(tmp_path):
    df = rows_with_missing_tenure()
    held_out = pipeline.assign_row_sets(df, LOGISTIC["split"], "customer_id") != "training"
    changed = df.copy()
    changed.loc[held_out, "contract_type"] = "a level only the held-out rows have"
    changed.loc[held_out, "tenure_months"] = 999.0
    changed.loc[held_out & (df.index % 3 == 0), "tenure_months"] = np.nan
    changed.loc[held_out, "churned"] = 1 - changed.loc[held_out, "churned"]

    run(tmp_path, df, copy.deepcopy(LOGISTIC), name="first")
    run(tmp_path, changed, copy.deepcopy(LOGISTIC), name="changed")

    first = (tmp_path / "first" / "treatment.json").read_text(encoding="utf-8")
    assert (tmp_path / "changed" / "treatment.json").read_text(encoding="utf-8") == first


def test_run_experiment_fits_logistic_regression_with_the_hyperparameters_unchanged_plus_the_seed(tmp_path):
    model = logistic_record(tmp_path)["model"]

    assert isinstance(model, LogisticRegression)
    params = model.get_params()
    assert {name: params[name] for name in LOGISTIC["hyperparameters"]} == LOGISTIC["hyperparameters"]
    assert params["random_state"] == 7
    assert list(model.feature_names_in_) == [
        "tenure_months",
        "contract_type=monthly",
        "contract_type=yearly",
        "contract_type=(other)",
        "contract_type=(missing)",
    ]


def test_run_experiment_scores_logistic_regression_better_than_chance(tmp_path):
    metrics = logistic_record(tmp_path)["metrics"]

    assert metrics["value"].notna().all()
    assert metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item() > 0.6


def test_run_experiment_writes_the_coefficients_of_logistic_regression_as_csv(tmp_path):
    record = logistic_record(tmp_path)

    model, coefficients = record["model"], record["coefficients"]
    assert coefficients.columns.tolist() == ["feature", "coefficient"]
    assert coefficients["feature"].tolist() == ["(intercept)", *model.feature_names_in_]
    assert coefficients["coefficient"].tolist() == pytest.approx([model.intercept_[0], *model.coef_[0]])
    # Shorter tenure and the monthly contract both make churn more likely.
    by_feature = coefficients.set_index("feature")["coefficient"]
    assert by_feature["tenure_months"] < 0
    assert by_feature["contract_type=monthly"] > 0


def test_run_experiment_writes_no_coefficients_for_lightgbm(tmp_path):
    run(tmp_path)

    assert not (tmp_path / "record" / "coefficients.csv").exists()


def test_run_experiment_says_logistic_regression_needs_numeric_features_after_the_treatment_steps(tmp_path):
    settings = copy.deepcopy(LOGISTIC) | {"treatment": ["impute", "scale"]}
    message = (
        r"^Logistic regression needs every feature numeric after the treatment steps, but 'contract_type' is not: "
        r"list one_hot in the treatment\.$"
    )

    with pytest.raises(ValueError, match=message):
        run(tmp_path, rows_with_missing_tenure(), settings)


def test_run_experiment_says_logistic_regression_cannot_use_missing_values_left_after_the_treatment_steps(tmp_path):
    settings = copy.deepcopy(LOGISTIC) | {"treatment": ["scale", "one_hot"]}
    message = (
        r"^Logistic regression cannot use missing values, but 'tenure_months' has 40 after the treatment steps: "
        r"list impute in the treatment\.$"
    )

    with pytest.raises(ValueError, match=message):
        run(tmp_path, rows_with_missing_tenure(), settings)
