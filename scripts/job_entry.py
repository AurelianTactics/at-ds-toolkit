"""The job entry: the one script a job of the training pipeline runs, inside a Snowflake ML Job.

The owner never runs it by hand: the submit command, scripts/submit_job.py,
copies it into the job's directory beside the project folder, as
``project/``, and submits that directory with the toolkit as an import. The
steps are in docs/pipeline/jobs.md.

    python job_entry.py experiment experiments/base.yaml [--git-commit SHA]
    python job_entry.py experiment experiments [--git-commit SHA] [--skip-finished]

It takes the stage to run and the path of a settings file, relative to the
project folder. It reads the project settings (``project.yaml``) for the
database, schema and Snowflake experiment, calls the Snowflake module to
read and to log, and calls the stage function between. A job has no git
repository, so the git commit is passed in by the submit command.

So far it runs one stage, the experiment. Given a folder of experiment
settings files in place of one file, it runs them as an experiment batch,
in one job; ``--skip-finished`` then skips each settings file that already
has a finished run with the same resolved settings.
"""

import argparse
import tempfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from at_ds_toolkit.pipeline import check_experiment_settings, resolve_experiment_settings, run_experiment, snowflake
from at_ds_toolkit.pipeline.batch import find_settings_files, finished_run
from at_ds_toolkit.pipeline.evaluation import main_metric_value
from at_ds_toolkit.pipeline.record import METRICS_FILE, log_line, run_name, settings_hash, write_traceback
from at_ds_toolkit.pipeline.settings import read_project_settings

# The stages a job runs.
STAGES = ["experiment"]
# The folder of the job's directory that holds the project folder, beside this script.
PROJECT_DIR = "project"


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the stage, the settings file's path in the project folder, and the git commit, from the command line."""
    parser = argparse.ArgumentParser(description="The job entry of the training pipeline, run inside a job.")
    parser.add_argument("stage", choices=STAGES, help="the stage to run")
    parser.add_argument("settings", help="the path of the settings file, relative to the project folder")
    parser.add_argument("--git-commit", default=None, help="the git commit the submit command read")
    parser.add_argument(
        "--skip-finished", action="store_true", help="in a batch, skip a settings file whose settings already finished"
    )
    return parser.parse_args(argv)


def run_experiment_job(
    session,
    project: dict,
    project_folder: str | Path,
    settings_path: str,
    git_commit: str | None,
    record_folder: str | Path,
    started: datetime | None = None,
) -> str:
    """Run the experiment of one settings file, log its record to a run, and return the run's name.

    ``project`` is the project settings, and ``settings_path`` the
    experiment settings file's path in ``project_folder``. The run is named
    by the settings file and the start time (``run_name``), ``started`` when
    given, as a batch job gives it, or else now. The settings
    are resolved and checked, the table they name is read
    (``snowflake.read_table``), and the experiment runs (``run_experiment``)
    into ``record_folder``, a new or empty folder on the job's disk, tuned by
    Snowflake's tuner (``snowflake.tuner``) when it has a ``tune`` section. The record is then logged
    to the run in the project's Snowflake experiment
    (``snowflake.log_record``), which outlives the job.

    An experiment that fails, a settings file that fails its check among
    them, has its traceback written into the record as ``traceback.txt``
    and a last log line naming the error; its record is logged too, with
    the resolved settings when they were read, and its run ends as failed.
    The error is then raised again, so the job fails.
    """
    name = run_name(settings_path, started or datetime.now(UTC))
    record_folder = Path(record_folder)
    settings = None
    try:
        settings = resolve_experiment_settings(Path(project_folder) / settings_path)
        check_experiment_settings(settings)
        df = snowflake.read_table(session, settings["table"])
        metrics = run_experiment(settings, df, record_folder, git_commit, snowflake.tuner)
    # Any error fails the experiment: its record is logged, then the error raised again.
    except Exception as error:
        write_traceback(record_folder, traceback.format_exc())
        log_line(record_folder, f"The experiment failed: {type(error).__name__}: {error}".splitlines()[0])
        snowflake.log_record(session, project["snowflake_experiment"], name, record_folder, settings, None, True)
        raise
    snowflake.log_record(session, project["snowflake_experiment"], name, record_folder, settings, metrics, False)
    return name


def run_batch_job(
    session,
    project: dict,
    project_folder: str | Path,
    settings_folder: str,
    git_commit: str | None,
    records_folder: str | Path,
    skip_finished: bool,
) -> pd.DataFrame:
    """Run an experiment batch in one job, logging each experiment to its own run as it ends; return the closing table.

    ``settings_folder`` is a folder of experiment settings files in
    ``project_folder``; its ``.yaml`` files, a base file among them, run one
    at a time, in name order (``find_settings_files``), each with
    ``run_batch_experiment`` into its own record folder in
    ``records_folder``, named for its settings file without ``.yaml``. Each
    experiment's record is logged to its run when it ends, so the runs that
    finished survive a job that is killed later. An experiment that fails
    stops none after it.

    With ``skip_finished``, the runs of the project's Snowflake experiment
    are read once, before the first experiment: their settings
    (``snowflake.read_run_settings``), which creates the Snowflake
    experiment when it is missing, then their statuses
    (``snowflake.read_run_statuses``). A settings file with a finished run
    of the same resolved settings is then skipped.

    The closing table is printed and returned, a row per settings file, in
    the order run, with the columns of the experiment batch's closing table
    (docs/pipeline/batch.md), ``status`` ``finished``, ``failed`` or
    ``skipped``, and ``run_name``: the run the experiment was logged to, or,
    when skipped, the finished run that skipped it.
    """
    project_folder = Path(project_folder)
    settings_files = find_settings_files(project_folder / settings_folder)
    statuses, run_settings = None, None
    if skip_finished:
        run_settings = snowflake.read_run_settings(session, project["snowflake_experiment"])
        statuses = snowflake.read_run_statuses(session, project["snowflake_experiment"])
    rows = []
    for number, settings_file in enumerate(settings_files, start=1):
        print(f"Experiment {number} of {len(settings_files)}: {settings_file.name}")
        settings_path = settings_file.relative_to(project_folder).as_posix()
        record_folder = Path(records_folder) / settings_file.stem
        rows.append(
            run_batch_experiment(
                session, project, project_folder, settings_path, git_commit, record_folder, statuses, run_settings
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    return table


def run_batch_experiment(
    session,
    project: dict,
    project_folder: Path,
    settings_path: str,
    git_commit: str | None,
    record_folder: Path,
    statuses: pd.DataFrame | None,
    run_settings: pd.DataFrame | None,
) -> dict:
    """Run, or skip, the experiment of one settings file of a batch job, and return its row of the closing table.

    Given ``statuses`` and ``run_settings``, the statuses and the settings
    of the runs of the project's Snowflake experiment, the settings file is
    skipped when it has a finished run with the same hash
    of resolved settings (``finished_run``), and its row names that run. A
    settings file that cannot be resolved is never skipped: it runs, and
    fails. Otherwise its experiment runs and is logged to its own run
    (``run_experiment_job``). An error fails this experiment only: its row
    holds the first line of the error, and the batch goes on.
    """
    started = datetime.now(UTC)
    timer = time.perf_counter()
    settings = resolved_settings_or_none(project_folder / settings_path)
    earlier = None
    if statuses is not None and settings is not None:
        earlier = finished_run(statuses, run_settings, settings_path, settings_hash(settings))
    row = {
        "settings_file": Path(settings_path).name,
        "status": "finished",
        "main_metric": None,
        "validation_value": float("nan"),
        "run_time_seconds": 0.0,
        "error": None,
        "run_name": run_name(settings_path, started),
    }
    if earlier is not None:
        print(f"Skipped {row['settings_file']}: its run {earlier} finished with the same resolved settings.")
        row |= {"status": "skipped", "run_name": earlier}
        return row
    try:
        run_experiment_job(session, project, project_folder, settings_path, git_commit, record_folder, started)
        metrics = pd.read_csv(record_folder / METRICS_FILE)
        row |= {"main_metric": settings["main_metric"]}
        row |= {"validation_value": main_metric_value(metrics, settings["main_metric"])}
    # Any error fails this experiment only, so every exception is caught; an interrupt still stops the batch.
    except Exception as error:  # noqa: BLE001
        row |= {"status": "failed", "error": f"{type(error).__name__}: {error}".splitlines()[0]}
    row["run_time_seconds"] = round(time.perf_counter() - timer, 1)
    return row


def resolved_settings_or_none(path: Path) -> dict | None:
    """Return the resolved settings of the experiment settings file at ``path``, or None when they cannot be resolved."""
    try:
        return resolve_experiment_settings(path)
    # A settings file that cannot be resolved is run, and its experiment fails and is logged with the error.
    except Exception:  # noqa: BLE001
        return None


def fail_when_any_failed(table: pd.DataFrame) -> None:
    """Raise a RuntimeError, so the job ends failed, when any experiment of a batch job's closing table failed."""
    failed = int((table["status"] == "failed").sum())
    if failed:
        raise RuntimeError(f"{failed} of the {len(table)} experiments of the batch failed: see the closing table.")


def main(argv: list[str] | None = None) -> None:
    """Run the stage the command line names on the settings file or folder it names, in the project beside this script.

    A folder of experiment settings files runs as an experiment batch, and
    the job then fails when any experiment of it failed, after the closing
    table.
    """
    arguments = parse_arguments(argv)
    project_folder = Path(__file__).parent / PROJECT_DIR
    project = read_project_settings(project_folder)
    session = snowflake.job_session(project["database"], project["schema"])
    is_batch = (project_folder / arguments.settings).is_dir()
    if arguments.stage == "experiment" and is_batch:
        records_folder = tempfile.mkdtemp(prefix="records_")
        table = run_batch_job(
            session,
            project,
            project_folder,
            arguments.settings,
            arguments.git_commit,
            records_folder,
            arguments.skip_finished,
        )
        fail_when_any_failed(table)
    elif arguments.stage == "experiment":
        record_folder = tempfile.mkdtemp(prefix="record_")
        run_experiment_job(session, project, project_folder, arguments.settings, arguments.git_commit, record_folder)


if __name__ == "__main__":
    main()
