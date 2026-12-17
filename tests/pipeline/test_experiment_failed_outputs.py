"""An output of the evaluation that fails leaves a whole experiment running to its end, and what still stops one.

Each output failing alone, and the log lines and record files it leaves,
is tested through ``write_evaluation`` in ``test_evaluation_record.py``.
These tests run a whole experiment, or a batch, to show a failed output
stops neither. What still stops an experiment, a fault in the settings, a
check before fitting and an error in fitting, is held here too.
"""

import copy

import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline import evaluation

from data.pipeline_evaluation_tables import LIGHTGBM_EVALUATION_FILES
from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import run
from data.pipeline_settings import EXPERIMENT, EXPERIMENT_YAML


def fail(*args, **kwargs):
    """Stand in for any function of the evaluation, and raise an error of two lines."""
    raise ValueError("Made to fail.\nA second line the log leaves out.")


def log_lines(tmp_path) -> list[str]:
    """The lines of the log of the record at tmp_path / record."""
    return (tmp_path / "record" / "log.txt").read_text(encoding="utf-8").splitlines()


def evaluation_files_written(tmp_path) -> list[str]:
    """The evaluation tables and plots the record at tmp_path / record holds, in name order."""
    return sorted(path.name for path in (tmp_path / "record").iterdir() if path.name in LIGHTGBM_EVALUATION_FILES)


# --- a failed output leaves the experiment running -----------------------------


def test_an_experiment_whose_metrics_table_failed_runs_to_its_end_and_returns_no_metrics(tmp_path, monkeypatch):
    settings = copy.deepcopy(EXPERIMENT) | {"segments": ["contract_type"]}
    # Learning a segment's levels raises: no single metric fails, the metrics table as a whole does.
    monkeypatch.setattr(evaluation, "_column_levels", fail)

    metrics = run(tmp_path, settings)

    assert metrics is None
    assert not (tmp_path / "record" / "metrics.csv").exists()
    assert evaluation_files_written(tmp_path) == LIGHTGBM_EVALUATION_FILES
    assert (tmp_path / "record" / "run_facts.yaml").is_file()
    assert log_lines(tmp_path)[-3:] == [
        "auc on the test rows: missing, on the validation rows: missing (the main metric).",
        "Failed and left out: metrics.csv: ValueError: Made to fail.",
        "Outputs of the evaluation that failed and were left out: 1. Their tracebacks are in failed_outputs.txt.",
    ]


def test_a_batch_records_an_experiment_whose_metrics_table_failed_as_finished_with_the_value_missing(
    tmp_path, monkeypatch
):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (experiments / "base.yaml").write_text(EXPERIMENT_YAML, encoding="utf-8")
    monkeypatch.setattr(evaluation, "metrics_table", fail)

    table = pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    assert table["status"].tolist() == ["finished"]
    assert table["main_metric"].tolist() == ["auc"]
    assert table[["test_value", "validation_value"]].isna().all().all()
    assert table["error"].isna().all()


# --- what still stops an experiment ------------------------------------------


def test_a_fault_in_the_settings_still_stops_the_experiment(tmp_path):
    settings = copy.deepcopy(EXPERIMENT) | {"seed": "7"}

    with pytest.raises(TypeError, match="Setting 'seed' must be a whole number"):
        run(tmp_path, settings)


def test_a_failed_check_before_fitting_still_stops_the_experiment(tmp_path):
    df = experiment_rows().assign(churned=0)

    with pytest.raises(ValueError, match="single class"):
        run(tmp_path, df=df)


def test_an_error_in_fitting_still_stops_the_experiment(tmp_path):
    settings = copy.deepcopy(EXPERIMENT)
    settings["hyperparameters"]["num_leaves"] = 1

    with pytest.raises(Exception, match="num_leaves"):
        run(tmp_path, settings)
