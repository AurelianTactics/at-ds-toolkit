"""The experiment batch runs every experiment settings file of a folder, one at a time, and a failure stops none of the others."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.batch import finished_run

from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import EXPERIMENT_YAML

# An ablation of base.yaml that runs: smaller trees.
FEWER_TREES_YAML = "base: base.yaml\nhypothesis: Ten trees do as well as twenty.\nhyperparameters: {n_estimators: 10}\n"


# An ablation of base.yaml that fails the check of settings, a seed written as text. Its name sorts it first.
BAD_SEED_YAML = 'base: base.yaml\nseed: "7"\n'

# An ablation of base.yaml whose experiment raises when it reads the table: it lists a feature the table lacks.
MISSING_FEATURE_YAML = "base: base.yaml\nadd_features: [monthly_charge]\n"


def write_settings_files(folder: Path, files: dict[str, str]) -> Path:
    """Write each settings file's text into folder, by its file name, and return the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_run_batch_runs_every_settings_file_of_a_folder_the_base_file_among_them_each_into_a_folder_named_for_it(
    tmp_path,
):
    experiments = write_settings_files(
        tmp_path / "experiments", {"base.yaml": EXPERIMENT_YAML, "fewer_trees.yaml": FEWER_TREES_YAML}
    )

    pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    records = tmp_path / "records"
    assert (records / "base" / "metrics.csv").is_file()
    assert (records / "fewer_trees" / "metrics.csv").is_file()
    assert pipeline.read_settings(records / "fewer_trees" / "settings.yaml")["hyperparameters"]["n_estimators"] == 10


def test_run_batch_given_one_settings_file_runs_that_experiment_only(tmp_path):
    experiments = write_settings_files(
        tmp_path / "experiments", {"base.yaml": EXPERIMENT_YAML, "fewer_trees.yaml": FEWER_TREES_YAML}
    )

    pipeline.run_batch(experiments / "fewer_trees.yaml", experiment_rows(), tmp_path / "records")

    assert [path.name for path in (tmp_path / "records").iterdir() if path.is_dir()] == ["fewer_trees"]
    assert (tmp_path / "records" / "fewer_trees" / "metrics.csv").is_file()


def test_run_batch_passes_the_git_commit_to_each_experiment(tmp_path):
    experiments = write_settings_files(
        tmp_path / "experiments", {"base.yaml": EXPERIMENT_YAML, "fewer_trees.yaml": FEWER_TREES_YAML}
    )

    pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records", git_commit="0123abc")

    for name in ["base", "fewer_trees"]:
        facts = yaml.safe_load((tmp_path / "records" / name / "run_facts.yaml").read_text(encoding="utf-8"))
        assert facts["git_commit"] == "0123abc"


# An ablation of base.yaml that tunes num_leaves with a Bayesian search, which only a tuner given in place of the plain
# random search can run.
BAYES_TUNED_YAML = "base: base.yaml\ntune: {metric: auc, trials: 3, search: bayes, ranges: {num_leaves: [2, 15]}}\n"


def test_run_batch_passes_the_tuner_to_each_experiment(tmp_path):
    experiments = write_settings_files(
        tmp_path / "experiments", {"base.yaml": EXPERIMENT_YAML, "tuned.yaml": BAYES_TUNED_YAML}
    )
    searches = []

    def tuner(score, ranges, trials, search, seed, higher_is_better):
        searches.append(search)
        table = pd.DataFrame({"trial": [1], "num_leaves": [7], "score": [score({"num_leaves": 7})]})
        return {"num_leaves": 7}, table

    table = pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records", tuner=tuner)

    assert table["status"].tolist() == ["finished", "finished"]
    assert searches == ["bayes"]
    trials = pd.read_csv(tmp_path / "records" / "tuned" / "trials.csv")
    assert trials["num_leaves"].tolist() == [7]


def test_run_batch_stops_before_any_experiment_when_the_records_folder_already_holds_files(tmp_path):
    experiments = write_settings_files(tmp_path / "experiments", {"base.yaml": EXPERIMENT_YAML})
    records = write_settings_files(tmp_path / "records", {"batch.csv": "an earlier batch's table\n"})
    message = "Records folder .*records already holds files: give each batch a new one."

    with pytest.raises(ValueError, match=message):
        pipeline.run_batch(experiments, experiment_rows(), records)

    assert [path.name for path in records.iterdir()] == ["batch.csv"]


def test_run_batch_stops_when_the_folder_holds_no_experiment_settings_file(tmp_path):
    experiments = write_settings_files(tmp_path / "experiments", {"notes.txt": "not a settings file\n"})

    with pytest.raises(ValueError, match="Folder .*experiments holds no experiment settings file"):
        pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    assert not (tmp_path / "records").exists()


def test_run_batch_stops_when_there_is_no_settings_file_or_folder_at_the_path(tmp_path):
    with pytest.raises(ValueError, match="No settings file or folder at .*base.yaml."):
        pipeline.run_batch(tmp_path / "base.yaml", experiment_rows(), tmp_path / "records")


def test_run_batch_records_a_settings_file_that_fails_the_check_as_failed_and_runs_the_ones_after_it(tmp_path):
    experiments = write_settings_files(
        tmp_path / "experiments",
        {"a_bad_seed.yaml": BAD_SEED_YAML, "base.yaml": EXPERIMENT_YAML, "fewer_trees.yaml": FEWER_TREES_YAML},
    )

    pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    records = tmp_path / "records"
    traceback = (records / "a_bad_seed" / "traceback.txt").read_text(encoding="utf-8")
    assert traceback.startswith("Traceback (most recent call last):")
    assert traceback.rstrip().endswith("TypeError: Setting 'seed' must be a whole number, not '7'.")
    assert (records / "base" / "metrics.csv").is_file()
    assert (records / "fewer_trees" / "metrics.csv").is_file()


def test_run_batch_records_an_experiment_that_raises_with_its_traceback_beside_its_log(tmp_path):
    experiments = write_settings_files(
        tmp_path / "experiments", {"base.yaml": EXPERIMENT_YAML, "missing_feature.yaml": MISSING_FEATURE_YAML}
    )

    pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    record = tmp_path / "records" / "missing_feature"
    assert sorted(path.name for path in record.iterdir()) == ["log.txt", "traceback.txt"]
    traceback = (record / "traceback.txt").read_text(encoding="utf-8")
    assert traceback.rstrip().endswith("ValueError: Features not in the DataFrame: 'monthly_charge'.")
    log = (record / "log.txt").read_text(encoding="utf-8")
    assert log == "The experiment failed: ValueError: Features not in the DataFrame: 'monthly_charge'.\n"


# --- the closing table -------------------------------------------------------


def all_rows_auc(record: Path, row_set: str) -> float:
    """The AUC on all the rows of ``row_set``, read back from a record's metrics.csv, which rounds it to 3 decimals."""
    metrics = pd.read_csv(record / "metrics.csv")
    is_auc = (metrics["row_set"] == row_set) & (metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc")
    return metrics.loc[is_auc, "value"].item()


def test_run_batch_ends_with_a_table_of_each_experiment_in_name_order_that_shows_the_failure(tmp_path, capsys):
    experiments = write_settings_files(
        tmp_path / "experiments",
        {"fewer_trees.yaml": FEWER_TREES_YAML, "base.yaml": EXPERIMENT_YAML, "a_bad_seed.yaml": BAD_SEED_YAML},
    )

    table = pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    records = tmp_path / "records"
    expected = pd.DataFrame(
        {
            "settings_file": ["a_bad_seed.yaml", "base.yaml", "fewer_trees.yaml"],
            "status": ["failed", "finished", "finished"],
            "main_metric": [None, "auc", "auc"],
            "test_value": [
                float("nan"),
                all_rows_auc(records / "base", "test"),
                all_rows_auc(records / "fewer_trees", "test"),
            ],
            "validation_value": [
                float("nan"),
                all_rows_auc(records / "base", "validation"),
                all_rows_auc(records / "fewer_trees", "validation"),
            ],
            "error": ["TypeError: Setting 'seed' must be a whole number, not '7'.", None, None],
        }
    )
    # The closing table keeps full precision; metrics.csv is rounded to 3 decimals.
    pd.testing.assert_frame_equal(
        table.drop(columns="run_time_seconds"), expected, check_exact=False, rtol=0, atol=0.0005
    )
    # A check of settings that fails takes far less than the tenth of a second the run time is rounded to.
    assert table["run_time_seconds"].dtype == "float64"
    assert (table["run_time_seconds"] >= 0).all()
    assert table.columns.tolist().index("run_time_seconds") == 5


def test_run_batch_prints_its_closing_table_and_saves_it_as_batch_csv_in_the_records_folder(tmp_path, capsys):
    experiments = write_settings_files(
        tmp_path / "experiments", {"a_bad_seed.yaml": BAD_SEED_YAML, "base.yaml": EXPERIMENT_YAML}
    )

    table = pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    printed = capsys.readouterr().out
    assert printed.endswith(table.to_string(index=False) + "\n")
    saved = pd.read_csv(tmp_path / "records" / "batch.csv")
    # The csv reads a missing value back as NaN, where the table holds None in its text columns.
    expected = table.astype(object).where(table.notna(), float("nan"))
    pd.testing.assert_frame_equal(saved, expected, check_dtype=False)


# A whole experiment that calibrates its model.
CALIBRATED_YAML = EXPERIMENT_YAML + "calibrate: true\ncalibration_method: isotonic\n"


def test_run_batch_gives_a_calibrated_experiment_s_main_metric_the_calibrated_model_s(tmp_path):
    experiments = write_settings_files(tmp_path / "experiments", {"calibrated.yaml": CALIBRATED_YAML})

    table = pipeline.run_batch(experiments, experiment_rows(), tmp_path / "records")

    # The metrics table of a calibrated experiment is of the calibrated model, each metric once.
    metrics = pd.read_csv(tmp_path / "records" / "calibrated" / "metrics.csv")
    assert "calibration" not in metrics
    assert table["status"].tolist() == ["finished"]
    for row_set in ["test", "validation"]:
        is_main = (metrics["segment"] == "(all rows)") & (metrics["metric"] == "auc") & (metrics["row_set"] == row_set)
        # The closing table keeps full precision; metrics.csv is rounded to 3 decimals.
        assert table[f"{row_set}_value"].item() == pytest.approx(metrics.loc[is_main, "value"].item(), abs=0.0005)


# --- skip_finished: the decision to skip a settings file, given the runs of the Snowflake experiment ---------------


def run_tables(rows: list[tuple[str, str, str | None]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The runs of a Snowflake experiment as the Snowflake module reads them, from each run's name, status and hash.

    The first table is each run's name and status, as ``read_run_statuses``
    gives it; the second each run's name and settings, as
    ``read_run_settings`` gives it, with a setting beside the hash.
    """
    statuses = pd.DataFrame([(name, status) for name, status, _ in rows], columns=["run_name", "status"])
    settings = pd.DataFrame(
        [(name, "lightgbm", hash_) for name, _, hash_ in rows], columns=["run_name", "algorithm", "settings_hash"]
    )
    return statuses, settings


def test_a_settings_file_with_a_finished_run_of_the_same_hash_is_skipped_by_that_run():
    statuses, settings = run_tables(
        [("BASE_20261215_150427", "FINISHED", "aaa"), ("DROP_INCOME_20261215_151000", "FINISHED", "bbb")]
    )

    assert finished_run(statuses, settings, "experiments/base.yaml", "aaa") == "BASE_20261215_150427"
    assert finished_run(statuses, settings, "experiments/drop_income.yaml", "bbb") == "DROP_INCOME_20261215_151000"


def test_a_settings_file_whose_resolved_settings_changed_is_not_skipped():
    statuses, settings = run_tables([("BASE_20261215_150427", "FINISHED", "aaa")])

    assert finished_run(statuses, settings, "experiments/base.yaml", "changed") is None


def test_a_settings_file_whose_only_runs_failed_is_not_skipped():
    statuses, settings = run_tables(
        [("BASE_20261215_150427", "FAILED", "aaa"), ("BASE_20261215_160000", "FAILED", "aaa")]
    )

    assert finished_run(statuses, settings, "experiments/base.yaml", "aaa") is None


def test_a_finished_run_of_another_settings_file_with_the_same_hash_does_not_skip_it():
    # BASE_V2_... is a run of base_v2.yaml, not of base.yaml, though its name starts with BASE_.
    statuses, settings = run_tables(
        [("BASE_V2_20261215_150427", "FINISHED", "aaa"), ("XBASE_20261215_150427", "FINISHED", "aaa")]
    )

    assert finished_run(statuses, settings, "experiments/base.yaml", "aaa") is None


def test_of_several_finished_runs_of_the_same_hash_the_latest_is_named():
    statuses, settings = run_tables(
        [
            ("BASE_20261215_150427", "FINISHED", "aaa"),
            ("BASE_20261216_090000", "FINISHED", "aaa"),
            ("BASE_20261216_100000", "FAILED", "aaa"),
        ]
    )

    assert finished_run(statuses, settings, "experiments/base.yaml", "aaa") == "BASE_20261216_090000"


def test_a_run_with_no_settings_hash_and_an_experiment_with_no_runs_skip_nothing():
    statuses, settings = run_tables([("BASE_20261215_150427", "FAILED", None)])
    assert finished_run(statuses, settings, "base.yaml", "aaa") is None
    statuses, settings = run_tables([])
    assert finished_run(statuses, settings, "base.yaml", "aaa") is None


def test_runs_that_logged_no_settings_at_all_skip_nothing():
    # list_params gives only a run_name column when no run logged a setting, as when every settings file failed to read.
    statuses = pd.DataFrame({"run_name": ["BASE_20261215_150427"], "status": ["FAILED"]})
    settings = pd.DataFrame({"run_name": ["BASE_20261215_150427"]})

    assert finished_run(statuses, settings, "base.yaml", "aaa") is None


def test_a_finished_run_whose_settings_were_not_read_back_does_not_skip():
    statuses = pd.DataFrame({"run_name": ["BASE_20261215_150427"], "status": ["FINISHED"]})
    settings = pd.DataFrame({"run_name": ["OTHER_20261215_150427"], "settings_hash": ["aaa"]})

    assert finished_run(statuses, settings, "base.yaml", "aaa") is None


def test_a_settings_file_named_with_characters_a_run_name_cannot_hold_matches_its_runs_by_the_name_they_were_given():
    statuses, settings = run_tables([("_2026_DROP_INCOME_20261215_150427", "FINISHED", "aaa")])

    found = finished_run(statuses, settings, "experiments/2026-drop income.yaml", "aaa")

    assert found == "_2026_DROP_INCOME_20261215_150427"
