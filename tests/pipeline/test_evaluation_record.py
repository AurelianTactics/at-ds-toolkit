"""write_evaluation writes the whole evaluation part of an experiment's record: the metrics table, the evaluation tables
and plots, LightGBM's built-in importance, and the evaluation's log lines."""

import copy
import inspect

import pandas as pd

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import evaluation_record, plots
from at_ds_toolkit.pipeline.algorithms import fit_model, predict
from at_ds_toolkit.pipeline.evaluation_record import write_evaluation

from data.pipeline_evaluation_tables import EVALUATION_FILES, LIGHTGBM_FILES
from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT_RESOLVED

# Logistic regression on the one numeric feature of experiment_rows(), with no treatment step.
LOGISTIC = copy.deepcopy(EXPERIMENT_RESOLVED) | {
    "algorithm": "logistic",
    "features": ["tenure_months"],
    "treatment": [],
    "hyperparameters": {},
}
# LightGBM on the same feature, with the hyperparameters of EXPERIMENT.
LIGHTGBM = LOGISTIC | {"algorithm": "lightgbm", "hyperparameters": EXPERIMENT_RESOLVED["hyperparameters"]}


def evaluate(tmp_path, settings: dict) -> pd.DataFrame | None:
    """Fit the model of settings on the training rows of experiment_rows(), score every row, call write_evaluation
    into tmp_path / record, and return what it returns."""
    df = experiment_rows()
    row_sets = pipeline.assign_row_sets(df, settings["split"], settings["key"])
    y = df[settings["target"]]
    x = df[settings["features"]]
    training = row_sets == "training"
    model = fit_model(settings["algorithm"], x[training], y[training], settings["hyperparameters"], settings["seed"])
    predictions = pd.Series(predict(settings["algorithm"], model, x), index=df.index)
    folder = tmp_path / "record"
    folder.mkdir()
    return write_evaluation(folder, settings, df, row_sets, y, predictions, None, model, [])


def files_written(tmp_path) -> list[str]:
    """The files of the record at tmp_path / record, in name order."""
    return sorted(path.name for path in (tmp_path / "record").iterdir())


def log_lines(tmp_path) -> list[str]:
    """The lines of the log of the record at tmp_path / record."""
    return (tmp_path / "record" / "log.txt").read_text(encoding="utf-8").splitlines()


def test_write_evaluation_is_the_only_public_function_of_its_module():
    public = [
        name
        for name, value in vars(evaluation_record).items()
        if inspect.isfunction(value) and value.__module__ == evaluation_record.__name__ and not name.startswith("_")
    ]

    assert public == ["write_evaluation"]


def test_write_evaluation_writes_the_metrics_table_every_evaluation_table_and_plot_and_returns_the_metrics_table(
    tmp_path,
):
    metrics = evaluate(tmp_path, LOGISTIC)

    assert files_written(tmp_path) == sorted(["metrics.csv", "log.txt", *EVALUATION_FILES])
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "record" / "metrics.csv"), metrics, check_dtype=False)


def test_write_evaluation_writes_lightgbms_built_in_importance_for_lightgbm(tmp_path):
    evaluate(tmp_path, LIGHTGBM)

    assert files_written(tmp_path) == sorted(["metrics.csv", "log.txt", *EVALUATION_FILES, *LIGHTGBM_FILES])


def test_write_evaluation_logs_the_lift_table_of_the_test_rows_then_the_main_metric(tmp_path):
    metrics = evaluate(tmp_path, LOGISTIC)

    lines = log_lines(tmp_path)
    auc = metrics[(metrics["metric"] == "auc") & (metrics["segment"] == "(all rows)")].set_index("row_set")["value"]
    assert lines[0] == "The lift table of the test rows:"
    assert lines[1].split() == ["decile", "n", "n_positive", "target_rate", "lift", "lift_low", "lift_high"] + [
        "cumulative_share",
        "capture_rate",
        "cumulative_lift",
    ]
    assert 1 <= len(lines[2:-1]) <= 10
    assert all(line.split()[0] in [str(decile) for decile in range(1, 11)] for line in lines[2:-1])
    assert lines[-1] == (
        f"auc on the test rows: {auc['test']:.4f}, on the validation rows: {auc['validation']:.4f} (the main metric)."
    )


def test_an_output_that_fails_is_logged_after_the_main_metric_and_its_traceback_written(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("Made to fail.\nA second line the log leaves out.")

    monkeypatch.setattr(plots, "roc_plot", fail)

    metrics = evaluate(tmp_path, LOGISTIC)

    assert metrics is not None
    assert "roc.png" not in files_written(tmp_path)
    assert log_lines(tmp_path)[-2:] == [
        "Failed and left out: roc.png: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 1. Their tracebacks are in failed_outputs.txt.",
    ]
    assert (tmp_path / "record" / "failed_outputs.txt").read_text(encoding="utf-8").startswith("roc.png:\n")
