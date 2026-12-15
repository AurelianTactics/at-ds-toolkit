"""The plain rules of running a stage as a Snowflake job, shared by the job entry and the submit command.

The job entry, scripts/job_entry.py, and the submit command,
scripts/submit_job.py, both take a stage and its settings files; the job
entry also keeps a table from being replaced by mistake and checks an
end-to-end run's three settings files before its pull runs. Nothing here
imports Snowflake, so CI tests it with no connection (docs/pipeline/jobs.md).
"""

from pathlib import Path

from .settings import (
    check_experiment_settings,
    check_features_settings,
    check_pull_settings,
    read_settings,
    resolve_experiment_settings,
)

# The stages a job runs. An end-to-end run is the pull, the features stage and an experiment, in one job. The register
# stage is always a job of its own, never part of an end-to-end run or a batch.
STAGES = ["pull", "features", "experiment", "end_to_end", "register"]
# The folder of the job's directory that holds the project folder, beside the job entry.
PROJECT_DIR = "project"


def settings_count_fault(stage: str, more_settings: list[str]) -> str | None:
    """Return the one line that says ``stage`` was given the wrong number of settings files, or None when it was not.

    An end-to-end run takes three settings files, the pull's, the features
    stage's and the experiment's: one, then the two ``more_settings``. Any
    other stage takes one, with no ``more_settings``.
    """
    if stage == "end_to_end" and len(more_settings) != 2:
        return "the end_to_end stage takes three settings files: the pull's, the features' and the experiment's"
    if stage != "end_to_end" and more_settings:
        return f"the {stage} stage takes one settings file"
    return None


def check_overwrite(table: str, exists: bool, overwrite: bool) -> None:
    """Raise a ValueError, one line naming the table, when it already exists and ``overwrite`` is not true.

    The overwrite rule of the pull and the features stage: a table other
    experiments ran on is never silently replaced (ADR 0005).
    """
    if exists and not overwrite:
        raise ValueError(
            f"The table {table} already exists: give the table a new name, or set overwrite: true to replace it."
        )


def check_end_to_end_settings(project_folder: str | Path, settings_paths: list[str]) -> None:
    """Check the three settings files of an end-to-end run, and that each stage reads the table the one before writes.

    ``settings_paths`` is the pull's, the features stage's and the
    experiment's settings file, in that order, each a path in
    ``project_folder``. Each is read and checked as its stage checks it.
    A features stage that reads another table than the pull writes, or an
    experiment that reads another table than the features stage writes,
    raises a ValueError naming both tables, so a refresh never trains on an
    old table. Returns nothing.
    """
    pull_path, features_path, experiment_path = settings_paths
    pull = read_settings(Path(project_folder) / pull_path)
    check_pull_settings(pull)
    features = read_settings(Path(project_folder) / features_path)
    check_features_settings(features)
    experiment = resolve_experiment_settings(Path(project_folder) / experiment_path)
    check_experiment_settings(experiment)
    if features["read_table"] != pull["write_table"]:
        raise ValueError(
            f"The features stage reads {features['read_table']}, not {pull['write_table']}, the table the pull writes."
        )
    if experiment["table"] != features["write_table"]:
        raise ValueError(
            f"The experiment reads {experiment['table']}, not {features['write_table']}, "
            "the table the features stage writes."
        )
