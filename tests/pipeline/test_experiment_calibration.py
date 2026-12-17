"""An experiment with calibrate on wraps its fitted model in CalibratedClassifierCV, fitted on the validation rows, saves
that calibrated model as the model, and scores before (the base model) and after (the calibrated model) it."""

import copy
from pathlib import Path

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import settings as pipeline_settings
from at_ds_toolkit.pipeline.treatment import apply_treatment

from data.pipeline_evaluation import metrics_table
from data.pipeline_evaluation_tables import LIGHTGBM_EVALUATION_FILES
from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import read_json, run, saved_model
from data.pipeline_settings import EXPERIMENT, LOGISTIC

# The files of the record folder of a calibrated LightGBM experiment: the calibrated model is model.pkl, with no
# calibration.json beside it.
CALIBRATED_RECORD_FILES = sorted(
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


# An experiment of each algorithm that can be calibrated. A test keeps its keys equal to the algorithms the settings
# allow to be calibrated, so an algorithm added to them later is calibrated here too.
EXPERIMENT_OF = {
    "lightgbm": lambda: copy.deepcopy(EXPERIMENT),
    "logistic": lambda: copy.deepcopy(LOGISTIC),
}


def calibrated(method: str = "sigmoid", algorithm: str = "lightgbm") -> dict:
    """The experiment of the algorithm named, with calibrate on and the calibration method given."""
    return EXPERIMENT_OF[algorithm]() | {"calibrate": True, "calibration_method": method}


def value(metrics: pd.DataFrame, row_set: str, metric: str, calibration: str) -> float:
    """A metric's value on all the rows of a row set, before or after calibration, from a metrics table."""
    is_value = (
        (metrics["row_set"] == row_set)
        & (metrics["segment"] == "(all rows)")
        & (metrics["metric"] == metric)
        & (metrics["calibration"] == calibration)
    )
    return metrics.loc[is_value, "value"].item()


def scores(model, record: Path, df: pd.DataFrame) -> pd.Series:
    """The model's predict_proba of the positive class for the rows of df, treated by the record's treatment.json, as
    the owner scores new rows."""
    x = apply_treatment(df[EXPERIMENT["features"]], read_json(record / "treatment.json"))
    return pd.Series(model.predict_proba(x)[:, 1], index=df.index)


def row_set_of(df: pd.DataFrame, row_set: str) -> pd.Series:
    """Whether each row of df is in the row set named, as EXPERIMENT's split assigns them."""
    return pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == row_set


def test_the_algorithms_calibrated_here_are_every_algorithm_the_settings_allow_to_be_calibrated():
    assert list(EXPERIMENT_OF) == pipeline_settings.CALIBRATED_ALGORITHMS


def test_run_experiment_with_calibrate_on_saves_the_calibrated_model_as_the_model_with_no_calibration_beside_it(
    tmp_path,
):
    run(tmp_path, calibrated())

    record = tmp_path / "record"
    assert sorted(path.name for path in record.iterdir()) == CALIBRATED_RECORD_FILES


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


@pytest.mark.parametrize("algorithm", pipeline_settings.CALIBRATED_ALGORITHMS)
def test_isotonic_calibration_makes_the_mean_prediction_of_the_validation_rows_their_target_rate_exactly(
    tmp_path, algorithm
):
    df = experiment_rows()
    validation = row_set_of(df, "validation")

    run(tmp_path, calibrated("isotonic", algorithm), df)

    record = tmp_path / "record"
    mean_prediction = scores(saved_model(record), record, df[validation]).mean()
    assert mean_prediction == pytest.approx(df.loc[validation, "churned"].mean(), abs=1e-12)


@pytest.mark.parametrize("algorithm", pipeline_settings.CALIBRATED_ALGORITHMS)
def test_sigmoid_calibration_makes_the_mean_prediction_of_the_validation_rows_close_to_their_target_rate(
    tmp_path, algorithm
):
    df = experiment_rows()
    validation = row_set_of(df, "validation")

    run(tmp_path, calibrated("sigmoid", algorithm), df)

    # Platt scaling smooths the 0/1 targets a little towards each other, so the mean is near the target rate, not on it:
    # on these 97 validation rows, 0.0003 above it.
    record = tmp_path / "record"
    mean_prediction = scores(saved_model(record), record, df[validation]).mean()
    assert mean_prediction == pytest.approx(df.loc[validation, "churned"].mean(), abs=0.002)
    assert mean_prediction != pytest.approx(df.loc[validation, "churned"].mean(), abs=1e-12)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_changing_only_the_test_rows_leaves_the_calibrated_models_predictions_on_the_validation_rows_unchanged(
    tmp_path, method
):
    df = experiment_rows()
    test_rows, validation = row_set_of(df, "test"), row_set_of(df, "validation")
    changed = df.copy()
    changed.loc[test_rows, "contract_type"] = "a level only the test rows have"
    changed.loc[test_rows, "churned"] = 1 - changed.loc[test_rows, "churned"]

    run(tmp_path, calibrated(method), df, name="first")
    run(tmp_path, calibrated(method), changed, name="changed")

    first, second = tmp_path / "first", tmp_path / "changed"
    pd.testing.assert_series_equal(
        scores(saved_model(second), second, df[validation]), scores(saved_model(first), first, df[validation])
    )


@pytest.mark.parametrize(
    "algorithm, file_name", [("lightgbm", "lightgbm_importance.csv"), ("logistic", "coefficients.csv")]
)
def test_what_reads_the_base_model_is_written_for_a_calibrated_experiment_as_for_its_twin_with_calibrate_off(
    tmp_path, algorithm, file_name
):
    run(tmp_path, EXPERIMENT_OF[algorithm]() | {"calibrate": False}, name="uncalibrated")
    run(tmp_path, calibrated("isotonic", algorithm), name="calibrated")

    # LightGBM's built-in importance, with its SHAP values, and the logistic regression's coefficients.
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "calibrated" / file_name), pd.read_csv(tmp_path / "uncalibrated" / file_name)
    )


@pytest.mark.parametrize("algorithm", pipeline_settings.CALIBRATED_ALGORITHMS)
def test_the_base_model_of_the_saved_model_scores_every_row_as_the_model_of_the_experiment_with_calibrate_off(
    tmp_path, algorithm
):
    df = experiment_rows()

    run(tmp_path, EXPERIMENT_OF[algorithm]() | {"calibrate": False}, df, name="uncalibrated")
    run(tmp_path, calibrated("isotonic", algorithm), df, name="calibrated")

    uncalibrated, record = tmp_path / "uncalibrated", tmp_path / "calibrated"
    base = pipeline.base_model(saved_model(record))
    assert type(base) is type(saved_model(uncalibrated))
    pd.testing.assert_series_equal(scores(base, record, df), scores(saved_model(uncalibrated), uncalibrated, df))


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
@pytest.mark.parametrize("algorithm", pipeline_settings.CALIBRATED_ALGORITHMS)
def test_predict_proba_of_the_saved_model_on_the_treated_test_rows_gives_the_metrics_after_calibration(
    tmp_path, algorithm, method
):
    df = experiment_rows()
    test_rows = row_set_of(df, "test")

    metrics = run(tmp_path, calibrated(method, algorithm), df)

    record = tmp_path / "record"
    scored = scores(saved_model(record), record, df[test_rows])
    rescored = metrics_table(pd.Series("test", index=scored.index), df.loc[test_rows, "churned"], scored)
    for metric in ["auc", "log_loss", "brier_score", "mean_prediction"]:
        assert value(rescored, "test", metric, "before") == pytest.approx(value(metrics, "test", metric, "after"))


def test_run_experiment_with_calibrate_on_and_no_method_calibrates_by_sigmoid(tmp_path):
    settings = calibrated()
    del settings["calibration_method"]

    run(tmp_path, settings)

    assert saved_model(tmp_path / "record").method == "sigmoid"


def test_run_experiment_logs_the_calibration_and_the_main_metric_before_it(tmp_path, capsys):
    metrics = run(tmp_path, calibrated("isotonic"))

    log = (tmp_path / "record" / "log.txt").read_text(encoding="utf-8")
    n_validation = metrics.loc[metrics["row_set"] == "validation", "n"].iloc[0]
    test_before, validation_before = (value(metrics, row_set, "auc", "before") for row_set in ["test", "validation"])
    assert (
        "Calibrated by isotonic, scikit-learn's CalibratedClassifierCV around the frozen fitted model, fitted on the "
        f"{n_validation:,} validation rows: the calibrated model is the model."
    ) in log.splitlines()
    assert "The lift table of the test rows, before calibration:" in log
    assert log.splitlines()[-1] == (
        f"auc on the test rows: {test_before:.4f}, on the validation rows: {validation_before:.4f} "
        "(the main metric, before calibration)."
    )
    assert capsys.readouterr().out == log
