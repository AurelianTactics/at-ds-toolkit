"""The experiment stage assigns the row sets, applies the treatment steps, fits the model, scores every row set and writes the record."""

import copy
import json
import pickle
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from at_ds_toolkit import pipeline

from data.pipeline_evaluation import DEFAULT_TOP_SHARE_METRICS, METRIC_NAMES, metrics_table
from data.pipeline_evaluation_tables import EVALUATION_FILES, LIGHTGBM_EVALUATION_FILES
from data.pipeline_experiment import DATED_EXPERIMENT_SPLIT, dated_experiment_rows, experiment_rows
from data.pipeline_runs import read_json, run
from data.pipeline_settings import EXPERIMENT, EXPERIMENT_RESOLVED, LOGISTIC

# How many metrics the metrics table gives each group of rows with no threshold named and the default top shares.
N_METRICS = len(METRIC_NAMES) + len(DEFAULT_TOP_SHARE_METRICS)

# The files of a LightGBM experiment's record folder.
RECORD_FILES = sorted(
    [
        "log.txt",
        "metrics.csv",
        "model.pkl",
        "run_facts.yaml",
        "settings.yaml",
        "treatment.json",
        *LIGHTGBM_EVALUATION_FILES,
    ]
)


def test_run_experiment_writes_the_record_files(tmp_path):
    run(tmp_path)

    assert sorted(path.name for path in (tmp_path / "record").iterdir()) == RECORD_FILES


def test_run_experiment_writes_the_settings_written_in_code_with_their_defaults_filled(tmp_path):
    run(tmp_path)

    written = yaml.safe_load((tmp_path / "record" / "settings.yaml").read_text(encoding="utf-8"))
    assert written == EXPERIMENT_RESOLVED


def test_run_experiment_writes_resolved_settings_unchanged(tmp_path):
    settings = copy.deepcopy(EXPERIMENT_RESOLVED) | {"top_shares": [0.2], "segments": ["contract_type"]}

    run(tmp_path, settings=settings)

    assert yaml.safe_load((tmp_path / "record" / "settings.yaml").read_text(encoding="utf-8")) == settings


def test_run_experiment_returns_the_metrics_table_and_writes_it_as_csv(tmp_path):
    metrics = run(tmp_path)

    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "record" / "metrics.csv"), metrics)


def test_run_experiment_gives_every_metric_of_all_rows_of_each_row_set(tmp_path):
    df = experiment_rows()
    row_sets = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id")

    metrics = run(tmp_path, df=df)

    assert metrics["row_set"].tolist() == ["training"] * N_METRICS + ["validation"] * N_METRICS + ["test"] * N_METRICS
    assert metrics["metric"].tolist() == (METRIC_NAMES + DEFAULT_TOP_SHARE_METRICS) * 3
    assert set(metrics["segment"]) == {"(all rows)"}
    assert set(metrics["level"]) == {"(all rows)"}
    for row_set in ["training", "validation", "test"]:
        in_set = metrics[metrics["row_set"] == row_set]
        assert in_set["n"].tolist() == [(row_sets == row_set).sum()] * N_METRICS
        assert in_set["n_positive"].tolist() == [df.loc[row_sets == row_set, "churned"].sum()] * N_METRICS
    assert metrics.loc[metrics["metric"].isin(METRIC_NAMES), "value"].notna().all()
    # The target follows the features, so the model ranks the held-out rows better than chance.
    assert metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item() > 0.6


def test_run_experiment_writes_the_values_learned_from_the_training_rows_as_treatment_json(tmp_path):
    df = experiment_rows()
    training = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "training"

    run(tmp_path, df=df)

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

    run(tmp_path, df=df, name="first")
    run(tmp_path, df=changed, name="changed")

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

    metrics = run(tmp_path, df=df)

    with open(tmp_path / "record" / "model.pkl", "rb") as file:
        model = pickle.load(file)
    learned = json.loads((tmp_path / "record" / "treatment.json").read_text(encoding="utf-8"))[0]["learned"]
    x_test = pipeline.apply_categories(df.loc[test_rows, EXPERIMENT["features"]], learned)
    predictions = pd.Series(model.predict_proba(x_test)[:, 1], index=x_test.index)
    rescored = metrics_table(pd.Series("test", index=x_test.index), df.loc[test_rows, "churned"], predictions)
    rescored = rescored[rescored["row_set"] == "test"]
    test_metrics = metrics[(metrics["row_set"] == "test") & metrics["metric"].isin(rescored["metric"])]
    assert rescored["value"].tolist() == test_metrics["value"].tolist()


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
    is_auc = (metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc")
    test_auc = metrics.loc[is_auc & (metrics["row_set"] == "test"), "value"].item()
    validation_auc = metrics.loc[is_auc & (metrics["row_set"] == "validation"), "value"].item()
    assert f"{n_training:,} training rows" in log
    assert "Fitted lightgbm" in log
    assert log.splitlines()[-1] == (
        f"auc on the test rows: {test_auc:.4f}, on the validation rows: {validation_auc:.4f} (the main metric)."
    )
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


# --- logistic regression with impute, scale and one_hot ---------------------


def rows_with_missing_tenure() -> pd.DataFrame:
    """experiment_rows() with tenure_months missing in every tenth row, of every row set."""
    df = experiment_rows()
    df["tenure_months"] = df["tenure_months"].astype("float64")
    df.loc[df.index % 10 == 0, "tenure_months"] = np.nan
    return df


def logistic_record(tmp_path, name="record") -> dict:
    """Run LOGISTIC on rows_with_missing_tenure() into tmp_path / name, and return the metrics and the record's files."""
    metrics = run(tmp_path, copy.deepcopy(LOGISTIC), rows_with_missing_tenure(), name)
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


def test_run_experiment_finishes_with_scale_listed_after_one_hot_and_scales_only_the_numeric_features(tmp_path):
    # With top_n 10, contract_type's three levels are all top levels, so its (other) column is 0 in every training row,
    # and its (missing) column too: the scale step must leave them alone, not stop on their lack of spread.
    settings = copy.deepcopy(LOGISTIC) | {
        "treatment": ["impute", "one_hot", "scale"],
        "treatment_settings": {"one_hot": {"top_n": 10}},
    }

    metrics = run(tmp_path, settings, rows_with_missing_tenure())

    treatment = read_json(tmp_path / "record" / "treatment.json")
    assert [step["step"] for step in treatment] == ["impute", "one_hot", "scale"]
    assert list(treatment[2]["learned"]) == ["tenure_months"]
    assert metrics.loc[metrics["metric"] == "auc", "value"].notna().all()


def test_run_experiment_learns_no_treatment_value_from_the_validation_and_test_rows(tmp_path):
    df = rows_with_missing_tenure()
    held_out = pipeline.assign_row_sets(df, LOGISTIC["split"], "customer_id") != "training"
    changed = df.copy()
    changed.loc[held_out, "contract_type"] = "a level only the held-out rows have"
    changed.loc[held_out, "tenure_months"] = 999.0
    changed.loc[held_out & (df.index % 3 == 0), "tenure_months"] = np.nan
    changed.loc[held_out, "churned"] = 1 - changed.loc[held_out, "churned"]

    run(tmp_path, copy.deepcopy(LOGISTIC), df, name="first")
    run(tmp_path, copy.deepcopy(LOGISTIC), changed, name="changed")

    first = (tmp_path / "first" / "treatment.json").read_text(encoding="utf-8")
    assert (tmp_path / "changed" / "treatment.json").read_text(encoding="utf-8") == first


def test_run_experiment_repeats_the_metrics_for_each_level_of_each_segment_and_adds_the_thresholds(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"], "thresholds": [0.5]}

    metrics = run(tmp_path, settings=settings)

    segment = metrics[(metrics["segment"] == "contract_type") & (metrics["metric"] == "auc")]
    for row_set in ["training", "validation", "test"]:
        assert segment.loc[segment["row_set"] == row_set, "level"].tolist() == ["monthly", "yearly", "two_year"]
    assert {"precision_at_0.5", "recall_at_0.5"} <= set(metrics["metric"])
    # Each level of the training rows holds more than 30 rows of both classes, so its metrics are worked out, but
    # precision at a threshold no row may reach and the metrics of a top share raised to 10 rows.
    training = metrics[(metrics["segment"] == "contract_type") & (metrics["row_set"] == "training")]
    assert (training["n"] >= 30).all()
    assert training.loc[~training["metric"].str.contains("precision|_top_"), "value"].notna().all()


def test_run_experiment_gives_missing_metrics_to_a_level_with_fewer_rows_than_min_segment_rows(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"], "min_segment_rows": 1000}

    metrics = run(tmp_path, settings=settings)

    assert metrics.loc[metrics["segment"] == "contract_type", "value"].isna().all()
    all_rows = metrics[(metrics["segment"] == "(all rows)") & ~metrics["metric"].str.contains("_top_")]
    assert all_rows["value"].notna().all()


def test_run_experiment_logs_the_main_metric_of_all_the_test_and_validation_rows_when_there_are_segments(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"], "main_metric": "ks"}

    metrics = run(tmp_path, settings=settings)

    is_main = (metrics["segment"] == "(all rows)") & (metrics["metric"] == "ks")
    test_ks, validation_ks = (
        metrics.loc[is_main & (metrics["row_set"] == r), "value"].item() for r in ["test", "validation"]
    )
    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    assert f"ks on the test rows: {test_ks:.4f}, on the validation rows: {validation_ks:.4f}" in log


def test_run_experiment_says_a_segment_is_not_in_the_dataframe(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["region"]}

    with pytest.raises(ValueError, match=r"^Column 'region' is not in the DataFrame\.$"):
        run(tmp_path, settings=settings)


def test_run_experiment_says_in_the_run_facts_when_no_git_commit_was_passed(tmp_path):
    run(tmp_path)

    facts = yaml.safe_load((tmp_path / "record" / "run_facts.yaml").read_text(encoding="utf-8"))
    assert facts["git_commit"] == "(none passed)"


# --- the woe step and the WoE and IV models ----------------------------------

# The files of the record folder of a WoE or IV model, saved as its readable tables.
WOE_RECORD_FILES = sorted(
    ["log.txt", "metrics.csv", "model.json", "run_facts.yaml", "settings.yaml", "treatment.json", *EVALUATION_FILES]
)


def woe_settings(algorithm: str = "woe", **woe) -> dict:
    """A deep copy of EXPERIMENT for the algorithm named, after the woe step with the step's settings given."""
    settings = copy.deepcopy(EXPERIMENT)
    settings.update(algorithm=algorithm, treatment=["woe"], hyperparameters={})
    settings["treatment_settings"] = {"woe": {"n_buckets": 4} | woe}
    return settings


@pytest.mark.parametrize("algorithm", ["woe", "iv"])
def test_run_experiment_saves_the_woe_and_iv_models_as_their_tables_in_model_json(tmp_path, algorithm):
    run(tmp_path, settings=woe_settings(algorithm))

    record = tmp_path / "record"
    assert sorted(path.name for path in record.iterdir()) == WOE_RECORD_FILES
    model = read_json(record / "model.json")
    learned = read_json(record / "treatment.json")[0]["learned"]
    assert list(model["features"]) == ["tenure_months", "contract_type"]
    for name, feature in model["features"].items():
        assert feature["woe"] == learned[name]["woe"]
        assert feature["iv"] == learned[name]["iv"]


def test_run_experiment_learns_the_woe_step_from_the_training_rows_with_its_settings(tmp_path):
    df = experiment_rows()
    training = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "training"

    run(tmp_path, df=df, settings=woe_settings(edges={"tenure_months": [1, 12, 72]}))

    written = read_json(tmp_path / "record" / "treatment.json")
    learned = pipeline.learn_woe(
        df.loc[training, EXPERIMENT["features"]],
        df.loc[training, "churned"],
        n_buckets=4,
        top_n=10,
        edges={"tenure_months": [1, 12, 72]},
    )
    assert written == [{"step": "woe", "learned": learned}]
    assert list(learned["tenure_months"]["woe"]) == ["(0.999, 12.0]", "(12.0, 72.0]"]


def test_run_experiment_learns_no_woe_from_the_validation_and_test_rows(tmp_path):
    df = experiment_rows()
    held_out = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") != "training"
    changed = df.copy()
    changed.loc[held_out, "contract_type"] = "a level only the held-out rows have"
    changed.loc[held_out, "churned"] = 1 - changed.loc[held_out, "churned"]

    run(tmp_path, df=df, settings=woe_settings(), name="first")
    run(tmp_path, df=changed, settings=woe_settings(), name="changed")

    for name in ["treatment.json", "model.json"]:
        first = (tmp_path / "first" / name).read_text(encoding="utf-8")
        assert (tmp_path / "changed" / name).read_text(encoding="utf-8") == first


def test_run_experiment_saves_the_woe_model_that_gave_the_metrics(tmp_path):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"

    metrics = run(tmp_path, df=df, settings=woe_settings())

    model = read_json(tmp_path / "record" / "model.json")
    learned = read_json(tmp_path / "record" / "treatment.json")[0]["learned"]
    x_test = pipeline.apply_woe(df.loc[test_rows, EXPERIMENT["features"]], learned)
    score = model["log_odds"] + sum(feature["weight"] * x_test[name] for name, feature in model["features"].items())
    predictions = 1 / (1 + np.exp(-score))
    rescored = metrics_table(pd.Series("test", index=x_test.index), df.loc[test_rows, "churned"], predictions)
    test_metrics = metrics[(metrics["row_set"] == "test") & metrics["metric"].isin(rescored["metric"])]
    assert rescored["value"].iloc[-2:].tolist() == pytest.approx(test_metrics["value"].iloc[-2:].tolist())
    # The target follows the features, so the model ranks the test rows better than chance.
    assert metrics.loc[(metrics["row_set"] == "test") & (metrics["metric"] == "auc"), "value"].item() > 0.6


def test_run_experiment_weighs_the_iv_models_features_by_their_share_of_the_iv(tmp_path):
    run(tmp_path, settings=woe_settings("iv"))

    model = read_json(tmp_path / "record" / "model.json")
    total = sum(feature["iv"] for feature in model["features"].values())
    for feature in model["features"].values():
        assert feature["weight"] == pytest.approx(feature["iv"] / total)


@pytest.mark.parametrize("algorithm", ["woe", "iv"])
def test_run_experiment_stops_the_woe_and_iv_models_without_the_woe_step(tmp_path, algorithm):
    settings = woe_settings(algorithm) | {"treatment": ["categories"]}

    message = rf"^Algorithm '{algorithm}' needs the woe treatment step, as the last step of the setting 'treatment'\.$"
    with pytest.raises(ValueError, match=message):
        run(tmp_path, settings=settings)
    assert not (tmp_path / "record").exists()


def test_run_experiment_stops_the_woe_step_on_two_levels_of_a_feature_with_the_same_text(tmp_path):
    df = experiment_rows()
    # Every row set holds both the number 1 and the text "1" as contract types.
    df["contract_type"] = [1 if number % 2 else "1" for number in range(len(df))]

    message = (
        r"^Feature 'contract_type' has two levels whose text is '1', so the woe step cannot give each its own WoE\.$"
    )
    with pytest.raises(ValueError, match=message):
        run(tmp_path, woe_settings(), df)


def test_run_experiment_logs_that_the_woe_model_did_not_use_the_hyperparameters_given(tmp_path):
    settings = woe_settings() | {"hyperparameters": {"n_estimators": 20}}

    run(tmp_path, settings=settings)

    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    assert "The woe model takes no hyperparameters: n_estimators not used." in log


def test_run_experiment_logs_nothing_of_hyperparameters_when_the_woe_model_is_given_none(tmp_path):
    run(tmp_path, settings=woe_settings())

    assert "hyperparameters" not in (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")


# --- the split by dates -----------------------------------------------------------------------------------------------


def dates_experiment(**split) -> dict:
    """A deep copy of EXPERIMENT split by the dates of signup_date, with DATED_EXPERIMENT_SPLIT changed by split."""
    settings = copy.deepcopy(EXPERIMENT)
    settings["date"] = "signup_date"
    settings["split"] = copy.deepcopy(DATED_EXPERIMENT_SPLIT) | split
    return settings


def test_run_experiment_by_dates_scores_the_rows_of_each_range_and_leaves_out_the_others(tmp_path):
    metrics = run(tmp_path, dates_experiment(), dated_experiment_rows())

    # 238 training, 61 validation and 61 test rows; the 5 rows with a missing date and the 35 in 2024 are left out.
    assert metrics["n"].tolist() == [238] * N_METRICS + [61] * N_METRICS + [61] * N_METRICS


def test_run_experiment_by_dates_logs_the_rows_of_each_range_and_the_rows_left_out(tmp_path):
    metrics = run(tmp_path, dates_experiment(), dated_experiment_rows())

    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    assert "Row sets by the dates in 'signup_date': 238 training rows (target rate" in log
    assert "61 validation rows" in log
    assert "61 test rows" in log
    assert "Rows left out of every row set: 35 outside every date range and 5 with a missing date." in log
    # Every metric is given, but the lift and capture rate of a top share raised to 10 rows, missing by rule.
    assert metrics.loc[~metrics["metric"].str.contains("_top_"), "value"].notna().all()


def test_run_experiment_by_dates_samples_the_validation_rows_from_the_training_range(tmp_path):
    df = dated_experiment_rows()
    settings = dates_experiment(validation="sample", seed=11, validation_rate=0.25)
    row_sets = pipeline.assign_row_sets(df, settings["split"], "customer_id", "signup_date")

    metrics = run(tmp_path, settings, df)

    n_validation = (row_sets == "validation").sum()
    # The 238 rows of the training range are shared between the training and the validation rows.
    assert metrics["n"].tolist() == [238 - n_validation] * N_METRICS + [n_validation] * N_METRICS + [61] * N_METRICS
    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    assert "The validation rows are a sample of the training range, by the hash of 'customer_id'." in log


def test_run_experiment_by_dates_learns_nothing_from_the_rows_left_out(tmp_path):
    df = dated_experiment_rows()
    changed = df.copy()
    changed.loc[365:, "contract_type"] = "weekly"

    run(tmp_path, dates_experiment(), df, name="first")
    run(tmp_path, dates_experiment(), changed, name="changed")

    first = (tmp_path / "first" / "treatment.json").read_text(encoding="utf-8")
    assert (tmp_path / "changed" / "treatment.json").read_text(encoding="utf-8") == first


def test_run_experiment_by_dates_says_a_range_that_holds_no_rows_leaves_its_row_set_empty(tmp_path):
    settings = dates_experiment(test=[date(2025, 1, 1), date(2025, 12, 31)])

    with pytest.raises(ValueError, match=r"^Row set 'test' has no rows\.$"):
        run(tmp_path, settings, dated_experiment_rows())


def test_run_experiment_by_dates_writes_the_rows_left_out_into_the_run_facts(tmp_path):
    run(tmp_path, dates_experiment(), dated_experiment_rows())

    facts = yaml.safe_load((tmp_path / "record" / "run_facts.yaml").read_text(encoding="utf-8"))
    # Of the table's 400 rows, 238 + 61 + 61 are in the row sets, and 35 + 5 are left out.
    assert facts["table_rows"] == 400
    assert [facts["row_sets"][row_set]["rows"] for row_set in ["training", "validation", "test"]] == [238, 61, 61]
    assert facts["rows_left_out"] == 40


def test_run_experiment_by_dates_with_a_validation_range_has_no_split_seed_in_the_run_facts(tmp_path):
    run(tmp_path, dates_experiment(), dated_experiment_rows())

    facts = yaml.safe_load((tmp_path / "record" / "run_facts.yaml").read_text(encoding="utf-8"))
    assert facts["split_seed"] is None


def test_run_experiment_by_a_random_split_leaves_no_rows_out(tmp_path):
    run(tmp_path)

    facts = yaml.safe_load((tmp_path / "record" / "run_facts.yaml").read_text(encoding="utf-8"))
    assert facts["rows_left_out"] == 0


def test_run_experiment_fits_logistic_regression_with_the_hyperparameters_unchanged_plus_the_seed(tmp_path):
    model = logistic_record(tmp_path)["model"]

    assert isinstance(model, LogisticRegression)
    params = model.get_params()
    assert {name: params[name] for name in LOGISTIC["hyperparameters"]} == LOGISTIC["hyperparameters"]
    assert params["random_state"] == 7
    assert list(model.feature_names_in_) == [
        "tenure_months",
        "contract_type_monthly",
        "contract_type_yearly",
        "contract_type__other",
        "contract_type__missing",
    ]


def test_run_experiment_scores_logistic_regression_better_than_chance(tmp_path):
    metrics = logistic_record(tmp_path)["metrics"]

    all_rows = metrics[(metrics["segment"] == "(all rows)") & (metrics["calibration"] == "before")]
    # Every metric is given, but the lift and capture rate of a top share raised to 10 rows, missing by rule.
    assert all_rows.loc[~all_rows["metric"].str.contains("_top_"), "value"].notna().all()
    assert all_rows.loc[(all_rows["row_set"] == "test") & (all_rows["metric"] == "auc"), "value"].item() > 0.6


def test_run_experiment_says_logistic_regression_used_neither_monotonic_nor_early_stopping_rounds(tmp_path):
    settings = copy.deepcopy(LOGISTIC) | {"monotonic": {"tenure_months": -1}, "early_stopping_rounds": 5}

    run(tmp_path, settings, rows_with_missing_tenure())

    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8").splitlines()
    assert "The setting 'monotonic' was not used: only lightgbm takes monotonic directions, not logistic." in log
    assert "The setting 'early_stopping_rounds' was not used: only lightgbm stops early, not logistic." in log


def test_run_experiment_writes_the_coefficients_of_logistic_regression_as_csv(tmp_path):
    record = logistic_record(tmp_path)

    model, coefficients = record["model"], record["coefficients"]
    assert coefficients.columns.tolist() == ["feature", "coefficient"]
    assert coefficients["feature"].tolist() == ["(intercept)", *model.feature_names_in_]
    assert coefficients["coefficient"].tolist() == pytest.approx([model.intercept_[0], *model.coef_[0]])
    # Shorter tenure and the monthly contract both make churn more likely.
    by_feature = coefficients.set_index("feature")["coefficient"]
    assert by_feature["tenure_months"] < 0
    assert by_feature["contract_type_monthly"] > 0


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
        run(tmp_path, settings, rows_with_missing_tenure())


def test_run_experiment_says_logistic_regression_cannot_use_missing_values_left_after_the_treatment_steps(tmp_path):
    settings = copy.deepcopy(LOGISTIC) | {"treatment": ["scale", "one_hot"]}
    message = (
        r"^Logistic regression cannot use missing values, but 'tenure_months' has 40 after the treatment steps: "
        r"list impute in the treatment\.$"
    )

    with pytest.raises(ValueError, match=message):
        run(tmp_path, settings, rows_with_missing_tenure())
