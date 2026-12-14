"""An experiment with a tune section runs its trials on the training and validation rows, then fits once more with the best hyperparameters."""

import copy
import pickle

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import evaluation

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT

# A tune section of four trials: an integer and a number hyperparameter, learning_rate also given in EXPERIMENT.
TUNE = {
    "metric": "auc",
    "trials": 4,
    "search": "random",
    "ranges": {"num_leaves": [2, 15], "learning_rate": [0.05, 0.3]},
}


def tuned(**tune) -> dict:
    """A deep copy of EXPERIMENT with the tune section TUNE, with the tune settings given replaced."""
    return copy.deepcopy(EXPERIMENT) | {"tune": copy.deepcopy(TUNE) | tune}


def run(tmp_path, settings, df=None, name="record", **tuner) -> pd.DataFrame:
    """Run the experiment of settings on experiment_rows(), or on df, into tmp_path / name, with the tuner given if any."""
    df = experiment_rows() if df is None else df
    return pipeline.run_experiment(settings, df, tmp_path / name, **tuner)


def saved_model(folder):
    """The model a record folder saved."""
    with open(folder / "model.pkl", "rb") as file:
        return pickle.load(file)


def validation_value(metrics: pd.DataFrame, metric: str) -> float:
    """A metric's value on the validation rows, from a metrics table."""
    return metrics.loc[(metrics["row_set"] == "validation") & (metrics["metric"] == metric), "value"].item()


def test_a_tuned_experiment_writes_the_table_of_trials_as_trials_csv(tmp_path):
    run(tmp_path, tuned())

    trials = pd.read_csv(tmp_path / "record" / "trials.csv")
    assert trials.columns.tolist() == ["trial", "num_leaves", "learning_rate", "score"]
    assert trials["trial"].tolist() == [1, 2, 3, 4]
    assert trials["num_leaves"].between(2, 15).all()
    assert trials["learning_rate"].between(0.05, 0.3).all()


def test_an_experiment_with_no_tune_section_writes_no_table_of_trials(tmp_path):
    run(tmp_path, copy.deepcopy(EXPERIMENT))

    assert not (tmp_path / "record" / "trials.csv").exists()


def test_a_tuned_experiment_fits_its_model_with_the_best_trial_and_the_hyperparameters_not_tuned(tmp_path):
    run(tmp_path, tuned())

    # Read back with round-trip precision, so each number is the one the trial drew.
    trials = pd.read_csv(tmp_path / "record" / "trials.csv", float_precision="round_trip")
    best = trials.loc[trials["score"].idxmax()]
    params = saved_model(tmp_path / "record").get_params()
    assert params["num_leaves"] == best["num_leaves"]
    assert params["learning_rate"] == best["learning_rate"]
    assert params["learning_rate"] != EXPERIMENT["hyperparameters"]["learning_rate"]
    assert params["n_estimators"] == EXPERIMENT["hyperparameters"]["n_estimators"]
    assert params["deterministic"] is True
    assert params["random_state"] == EXPERIMENT["seed"]


def test_each_trial_is_scored_on_the_validation_rows_so_the_best_score_is_the_models_validation_score(tmp_path):
    metrics = run(tmp_path, tuned())

    trials = pd.read_csv(tmp_path / "record" / "trials.csv")
    assert trials["score"].max() == pytest.approx(validation_value(metrics, "auc"), abs=1e-12)


def test_a_tuned_experiment_with_early_stopping_stops_early_in_each_trial_and_in_its_model(tmp_path):
    settings = tuned(metric="log_loss")
    settings["hyperparameters"]["n_estimators"] = 500
    settings["early_stopping_rounds"] = 5

    metrics = run(tmp_path, settings)

    trials = pd.read_csv(tmp_path / "record" / "trials.csv")
    # The best trial scored exactly the model's validation log loss, which only a trial that also stopped early can.
    assert trials["score"].min() == pytest.approx(validation_value(metrics, "log_loss"), abs=1e-12)
    assert saved_model(tmp_path / "record").booster_.num_trees() < 500


def test_a_tuned_experiment_gives_the_same_trials_for_the_same_settings(tmp_path):
    run(tmp_path, tuned(), name="first")
    run(tmp_path, tuned(), name="second")

    first = pd.read_csv(tmp_path / "first" / "trials.csv")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "second" / "trials.csv"), first)


def test_a_tuned_experiment_gives_other_trials_with_another_seed(tmp_path):
    other = tuned()
    other["seed"] = 8

    run(tmp_path, tuned(), name="first")
    run(tmp_path, other, name="other")

    first = pd.read_csv(tmp_path / "first" / "trials.csv")
    assert pd.read_csv(tmp_path / "other" / "trials.csv")["num_leaves"].tolist() != first["num_leaves"].tolist()


def test_changing_only_the_test_rows_leaves_the_table_of_trials_unchanged(tmp_path):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"
    changed = df.copy()
    changed.loc[test_rows, "contract_type"] = "a level only the test rows have"
    changed.loc[test_rows, "tenure_months"] = 999
    changed.loc[test_rows, "churned"] = 1 - changed.loc[test_rows, "churned"]

    run(tmp_path, tuned(), df, name="first")
    run(tmp_path, tuned(), changed, name="changed")

    first = pd.read_csv(tmp_path / "first" / "trials.csv")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "changed" / "trials.csv"), first)


def test_a_tuned_experiment_logs_the_trials_and_the_best_hyperparameters(tmp_path):
    run(tmp_path, tuned())

    trials = pd.read_csv(tmp_path / "record" / "trials.csv")
    best = trials.loc[trials["score"].idxmax()]
    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    assert (
        f"Tuned with 4 trials of random search, each scored by auc on the validation rows: the best scored "
        f"{best['score']:.4f}, with num_leaves {int(best['num_leaves'])}, learning_rate {best['learning_rate']:.4g}."
    ) in log


def test_the_tuner_is_an_argument_given_the_score_function_the_tune_settings_and_the_seed(tmp_path):
    handed = {}

    def tuner(score, ranges, trials, search, seed, higher_is_better):
        handed.update(ranges=ranges, trials=trials, search=search, seed=seed, higher_is_better=higher_is_better)
        handed["score"] = score({"num_leaves": 7, "learning_rate": 0.2})
        table = pd.DataFrame({"trial": [1], "num_leaves": [7], "learning_rate": [0.2], "score": [handed["score"]]})
        return {"num_leaves": 7, "learning_rate": 0.2}, table

    metrics = run(tmp_path, tuned(metric="log_loss", search="bayes"), tuner=tuner)

    assert {name: handed[name] for name in ["ranges", "trials", "search", "seed", "higher_is_better"]} == {
        "ranges": TUNE["ranges"],
        "trials": 4,
        "search": "bayes",
        "seed": EXPERIMENT["seed"],
        "higher_is_better": False,
    }
    # The model is fitted with the hyperparameters the tuner returned, so it scores what the trial scored.
    assert handed["score"] == pytest.approx(validation_value(metrics, "log_loss"), abs=1e-12)
    params = saved_model(tmp_path / "record").get_params()
    assert (params["num_leaves"], params["learning_rate"]) == (7, 0.2)


def test_a_tuned_experiment_with_the_plain_random_search_stops_on_a_bayesian_search(tmp_path):
    message = r"^The plain random search has no search 'bayes': only Snowflake's tuner has a Bayesian search"
    with pytest.raises(ValueError, match=message):
        run(tmp_path, tuned(search="bayes"))


def test_every_metric_but_the_baseline_and_the_mean_prediction_says_whether_a_higher_value_is_better_so_it_can_tune():
    tuning_metrics = [name for name in evaluation.METRICS if name not in ["baseline", "mean_prediction"]]

    assert list(evaluation.HIGHER_IS_BETTER) == tuning_metrics
