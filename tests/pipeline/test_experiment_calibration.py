"""An experiment with calibrate on fits a calibration on the validation rows' predictions, saves it, and scores before and after it."""

import copy
import json
import pickle

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import settings as pipeline_settings

from data.pipeline_evaluation_tables import EVALUATION_FILES
from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT, LOGISTIC, SCORECARD_EXPERIMENT

# The files of the record folder of a calibrated LightGBM experiment.
CALIBRATED_RECORD_FILES = sorted(
    [
        "calibration.json",
        "log.txt",
        "metrics.csv",
        "model.pkl",
        "run_facts.yaml",
        "settings.yaml",
        "treatment.json",
        *EVALUATION_FILES,
    ]
)


def woe_experiment(algorithm: str) -> dict:
    """A deep copy of EXPERIMENT for the WoE model or the IV model, after the woe step."""
    return copy.deepcopy(EXPERIMENT) | {
        "algorithm": algorithm,
        "treatment": ["woe"],
        "hyperparameters": {},
        "treatment_settings": {"woe": {"n_buckets": 4}},
    }


# An experiment of each algorithm the pipeline has. A test keeps its keys equal to the algorithms the settings allow,
# so an algorithm added later is calibrated here too.
EXPERIMENT_OF = {
    "lightgbm": lambda: copy.deepcopy(EXPERIMENT),
    "logistic": lambda: copy.deepcopy(LOGISTIC),
    "woe": lambda: woe_experiment("woe"),
    "iv": lambda: woe_experiment("iv"),
    "scorecard": lambda: copy.deepcopy(SCORECARD_EXPERIMENT),
}


def calibrated(method: str = "sigmoid", algorithm: str = "lightgbm") -> dict:
    """The experiment of the algorithm named, with calibrate on and the calibration method given."""
    return EXPERIMENT_OF[algorithm]() | {"calibrate": True, "calibration_method": method}


def run(tmp_path, settings, df=None, name="record") -> pd.DataFrame:
    """Run the experiment of settings on experiment_rows(), or on df, into tmp_path / name."""
    df = experiment_rows() if df is None else df
    return pipeline.run_experiment(settings, df, tmp_path / name)


def read_json(path):
    """The JSON file at path, read back."""
    return json.loads(path.read_text(encoding="utf-8"))


def value(metrics: pd.DataFrame, row_set: str, metric: str, calibration: str) -> float:
    """A metric's value on all the rows of a row set, before or after calibration, from a metrics table."""
    is_value = (
        (metrics["row_set"] == row_set)
        & (metrics["segment"] == "(all rows)")
        & (metrics["metric"] == metric)
        & (metrics["calibration"] == calibration)
    )
    return metrics.loc[is_value, "value"].item()


def lightgbm_predictions(record, df: pd.DataFrame) -> pd.Series:
    """The predictions of a LightGBM record's model for the rows of df, from its treatment.json and model.pkl."""
    learned = read_json(record / "treatment.json")[0]["learned"]
    with open(record / "model.pkl", "rb") as file:
        model = pickle.load(file)
    x = pipeline.apply_categories(df[EXPERIMENT["features"]], learned)
    return pd.Series(model.predict_proba(x)[:, 1], index=df.index)


def test_the_algorithms_calibrated_here_are_every_algorithm_the_settings_allow():
    assert list(EXPERIMENT_OF) == pipeline_settings.ALGORITHMS


def test_run_experiment_with_calibrate_on_saves_the_calibration_beside_the_model(tmp_path):
    run(tmp_path, calibrated())

    record = tmp_path / "record"
    assert sorted(path.name for path in record.iterdir()) == CALIBRATED_RECORD_FILES
    assert read_json(record / "calibration.json")["method"] == "sigmoid"


def test_run_experiment_with_calibrate_off_gives_the_metrics_before_calibration_only(tmp_path):
    metrics = run(tmp_path, copy.deepcopy(EXPERIMENT) | {"calibrate": False, "calibration_method": "isotonic"})

    assert set(metrics["calibration"]) == {"before"}
    assert not (tmp_path / "record" / "calibration.json").exists()


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_run_experiment_with_calibrate_on_gives_the_metrics_before_and_after_calibration(tmp_path, method):
    uncalibrated = run(tmp_path, copy.deepcopy(EXPERIMENT), name="uncalibrated")

    metrics = run(tmp_path, calibrated(method))

    columns = ["row_set", "segment", "level", "calibration", "metric", "value", "n", "n_positive"]
    before = metrics[metrics["calibration"] == "before"].reset_index(drop=True)
    after = metrics[metrics["calibration"] == "after"].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, uncalibrated)
    assert after.columns.tolist() == columns
    assert after[["row_set", "metric", "n", "n_positive"]].equals(before[["row_set", "metric", "n", "n_positive"]])
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "record" / "metrics.csv"), metrics)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
@pytest.mark.parametrize("algorithm", pipeline_settings.ALGORITHMS)
def test_calibration_makes_the_mean_prediction_of_the_validation_rows_their_target_rate_for_every_algorithm(
    tmp_path, algorithm, method
):
    metrics = run(tmp_path, calibrated(method, algorithm))

    baseline = value(metrics, "validation", "baseline", "after")
    assert value(metrics, "validation", "mean_prediction", "after") == pytest.approx(baseline, abs=1e-6)
    assert read_json(tmp_path / "record" / "calibration.json")["method"] == method


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_run_experiment_fits_the_calibration_on_the_models_predictions_for_the_validation_rows(tmp_path, method):
    df = experiment_rows()
    validation = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "validation"

    run(tmp_path, calibrated(method), df)

    record = tmp_path / "record"
    predictions = lightgbm_predictions(record, df[validation])
    expected = pipeline.fit_calibration(predictions, df.loc[validation, "churned"], method)
    assert read_json(record / "calibration.json") == expected


def test_run_experiment_fits_the_calibration_on_nothing_but_the_validation_rows(tmp_path):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"
    changed = df.copy()
    changed.loc[test_rows, "contract_type"] = "a level only the test rows have"
    changed.loc[test_rows, "churned"] = 1 - changed.loc[test_rows, "churned"]

    run(tmp_path, calibrated("isotonic"), df, name="first")
    run(tmp_path, calibrated("isotonic"), changed, name="changed")

    first = (tmp_path / "first" / "calibration.json").read_text(encoding="utf-8")
    assert (tmp_path / "changed" / "calibration.json").read_text(encoding="utf-8") == first


def test_the_saved_calibration_applied_after_the_saved_model_gives_the_metrics_after_calibration(tmp_path):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"

    metrics = run(tmp_path, calibrated("isotonic"), df)

    record = tmp_path / "record"
    predictions = lightgbm_predictions(record, df[test_rows])
    calibration = read_json(record / "calibration.json")
    scored = pd.Series(pipeline.apply_calibration(predictions, calibration), index=predictions.index)
    rescored = pipeline.metrics_table(pd.Series("test", index=scored.index), df.loc[test_rows, "churned"], scored)
    for metric in ["auc", "log_loss", "brier_score", "mean_prediction"]:
        assert value(rescored, "test", metric, "before") == pytest.approx(value(metrics, "test", metric, "after"))


def test_run_experiment_with_calibrate_on_and_no_method_calibrates_by_sigmoid(tmp_path):
    settings = calibrated()
    del settings["calibration_method"]

    run(tmp_path, settings)

    assert read_json(tmp_path / "record" / "calibration.json")["method"] == "sigmoid"


def test_run_experiment_logs_the_calibration_and_the_main_metric_before_it(tmp_path, capsys):
    metrics = run(tmp_path, calibrated("isotonic"))

    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    n_validation = metrics.loc[metrics["row_set"] == "validation", "n"].iloc[0]
    before = value(metrics, "validation", "auc", "before")
    assert f"Calibrated by isotonic, fitted on the model's predictions for the {n_validation:,} validation rows" in log
    assert f"auc on the validation rows: {before:.4f} (the main metric, before calibration)." in log
    assert capsys.readouterr().out == log
