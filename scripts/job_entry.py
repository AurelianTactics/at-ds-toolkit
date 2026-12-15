"""The job entry: the one script a job of the training pipeline runs, inside a Snowflake ML Job.

The owner never runs it by hand: the submit command, scripts/submit_job.py,
copies it into the job's directory beside the project folder, as
``project/``, and submits that directory with the toolkit as an import. The
steps are in docs/pipeline/jobs.md.

    python job_entry.py experiment experiments/base.yaml [--git-commit SHA]
    python job_entry.py experiment experiments [--git-commit SHA] [--skip-finished]
    python job_entry.py end_to_end pull.yaml features.yaml experiments/base.yaml [--git-commit SHA]

It takes the stage to run and the path of a settings file, relative to the
project folder; an end-to-end run takes three, the pull's, the features
stage's and the experiment's. It reads the project settings
(``project.yaml``) for the database, schema and Snowflake experiment, calls
the Snowflake module to run SQL, read, write and log, and calls the stage
function between. A job has no git repository, so the git commit is passed
in by the submit command.

It runs the pull, the features stage, the experiment, and an end-to-end
run of the three in order. Given a folder of experiment settings files in
place of one file, the experiment stage runs them as an experiment batch,
in one job; ``--skip-finished`` then skips each settings file that already
has a finished run with the same resolved settings. It also runs the
register stage, which registers one finished run's fitted model and is
always a job of its own, never part of an end-to-end run or a batch
(docs/pipeline/register.md).
"""

import argparse
import tempfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from at_ds_toolkit.pipeline import (
    check_experiment_settings,
    check_features_settings,
    check_pull_settings,
    check_register_settings,
    read_settings,
    resolve_experiment_settings,
    run_experiment,
    run_features,
    run_pull,
    snowflake,
)
from at_ds_toolkit.pipeline.batch import find_settings_files, finished_run
from at_ds_toolkit.pipeline.evaluation import main_metric_value
from at_ds_toolkit.pipeline.record import (
    CALIBRATION_FILE,
    METRICS_FILE,
    MODEL_FILE,
    SETTINGS_FILE,
    TREATMENT_FILE,
    log_line,
    run_name,
    settings_hash,
    write_traceback,
)
from at_ds_toolkit.pipeline.register import (
    check_registrable,
    check_run_finished,
    code_folder,
    read_model,
    read_treatment,
    registration_comment,
    run_status,
    sample_rows,
)
from at_ds_toolkit.pipeline.settings import read_project_settings

# The stages a job runs. An end-to-end run is the pull, the features stage and an experiment, in one job. The register
# stage is always a job of its own, never part of an end-to-end run or a batch.
STAGES = ["pull", "features", "experiment", "end_to_end", "register"]
# The folder of the job's directory that holds the project folder, beside this script.
PROJECT_DIR = "project"


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the stage, the settings file's path in the project folder, and the git commit, from the command line.

    An end-to-end run takes three settings files, the pull's, the features
    stage's and the experiment's: the first is ``settings`` and the other
    two ``more_settings``. Any other stage takes one. The wrong number
    stops with one line.
    """
    parser = argparse.ArgumentParser(description="The job entry of the training pipeline, run inside a job.")
    parser.add_argument("stage", choices=STAGES, help="the stage to run")
    parser.add_argument("settings", help="the path of the settings file, relative to the project folder")
    parser.add_argument("more_settings", nargs="*", help="end_to_end only: the features and experiment settings files")
    parser.add_argument("--git-commit", default=None, help="the git commit the submit command read")
    parser.add_argument(
        "--skip-finished", action="store_true", help="in a batch, skip a settings file whose settings already finished"
    )
    arguments = parser.parse_args(argv)
    if arguments.stage == "end_to_end" and len(arguments.more_settings) != 2:
        parser.error("the end_to_end stage takes three settings files: the pull's, the features' and the experiment's")
    if arguments.stage != "end_to_end" and arguments.more_settings:
        parser.error(f"the {arguments.stage} stage takes one settings file")
    return arguments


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


def read_back_run(session, snowflake_experiment: str, run: str, folder: Path) -> tuple[dict, object, list[Path]]:
    """Read a finished run's model back, and the files saved with it, and return its settings, model and those files.

    The run's resolved settings (``settings.yaml``) are read back first,
    and a WoE model or an IV model stops the stage (``check_registrable``)
    before anything more is read. Then the fitted model (``model.pkl``) and
    the learned treatment values (``treatment.json``) are read back, and
    the calibration (``calibration.json``) of a run that was calibrated.
    Each file is downloaded into ``folder`` (``snowflake.download_run_file``).
    The files returned are the settings, the treatment and any calibration.
    """
    settings_file = snowflake.download_run_file(session, snowflake_experiment, run, SETTINGS_FILE, folder)
    run_settings = read_settings(settings_file)
    check_registrable(run, run_settings["algorithm"])
    model = read_model(snowflake.download_run_file(session, snowflake_experiment, run, MODEL_FILE, folder))
    files = [settings_file, snowflake.download_run_file(session, snowflake_experiment, run, TREATMENT_FILE, folder)]
    if run_settings.get("calibrate", False):
        files.append(snowflake.download_run_file(session, snowflake_experiment, run, CALIBRATION_FILE, folder))
    return run_settings, model, files


def run_register_job(
    session, project: dict, project_folder: str | Path, settings_path: str, folder: str | Path
) -> None:
    """Register the fitted model of the run the register settings name in the Snowflake Model Registry, with no refit.

    ``settings_path`` is the register settings file's path in
    ``project_folder``; its settings are checked first, and a folder in its
    place stops the stage, which never runs as a batch. The run, of the
    project's Snowflake experiment, must have finished: a run that failed,
    that is not finished or that is not there stops the stage with one line
    (``check_run_finished``), its status found (``run_status``) among those
    of every run (``snowflake.read_run_statuses``). Its model and the files saved with it are read
    back (``read_back_run``) into ``folder``, a new or empty folder on the
    job's disk, and a few rows of the table the run read, treated as the
    model sees them (``sample_rows``), show the Model Registry what a row
    is. The model is registered under the settings' ``model_name`` and
    ``version_name``, with the learned treatment values and the pipeline's
    code (``code_folder``) saved with it (``snowflake.register_model``).
    """
    if (Path(project_folder) / settings_path).is_dir():
        raise ValueError(
            f"The register stage takes one settings file, not the folder {settings_path}: it never runs as a batch."
        )
    settings = read_settings(Path(project_folder) / settings_path)
    check_register_settings(settings)
    snowflake_experiment, run = project["snowflake_experiment"], settings["run"]
    statuses = snowflake.read_run_statuses(session, snowflake_experiment)
    check_run_finished(run, run_status(statuses, run), snowflake_experiment)
    run_settings, model, files = read_back_run(session, snowflake_experiment, run, Path(folder) / "run")
    rows = sample_rows(snowflake.read_table(session, run_settings["table"]), run_settings, read_treatment(files[1]))
    snowflake.register_model(
        session,
        model,
        settings["model_name"],
        settings["version_name"],
        rows,
        files,
        code_folder(Path(folder) / "code"),
        registration_comment(run, snowflake_experiment),
    )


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


def check_overwrite(table: str, exists: bool, overwrite: bool) -> None:
    """Raise a ValueError, one line naming the table, when it already exists and ``overwrite`` is not true.

    The overwrite rule of the pull and the features stage: a table other
    experiments ran on is never silently replaced (ADR 0005).
    """
    if exists and not overwrite:
        raise ValueError(
            f"The table {table} already exists: give the table a new name, or set overwrite: true to replace it."
        )


def run_pull_job(session, project_folder: str | Path, settings_path: str) -> str:
    """Run the pull of one settings file and return the name of the table it wrote.

    ``settings_path`` is the pull settings file's path in
    ``project_folder``. The settings are read and checked, and the
    overwrite rule is checked (``check_overwrite``) before the SQL runs.
    Then the SQL file they name is run (``snowflake.run_sql``), the
    treatment functions are applied to its rows (``run_pull``), and the
    result is written as the table ``write_table`` names
    (``snowflake.write_table``).
    """
    settings = read_settings(Path(project_folder) / settings_path)
    check_pull_settings(settings)
    table = settings["write_table"]
    check_overwrite(table, snowflake.table_exists(session, table), settings["overwrite"])
    sql = (Path(project_folder) / settings["sql"]).read_text(encoding="utf-8")
    df = snowflake.run_sql(session, sql)
    pulled = run_pull(settings, df, project_folder)
    snowflake.write_table(session, pulled, table)
    print(f"The pull wrote the table {table}: {len(pulled):,} rows and {pulled.shape[1]} columns.")
    return table


def run_features_job(session, project_folder: str | Path, settings_path: str) -> str:
    """Run the features stage of one settings file and return the name of the table it wrote.

    ``settings_path`` is the features settings file's path in
    ``project_folder``. The settings are read and checked, and the
    overwrite rule is checked (``check_overwrite``) before the table is
    read. Then the table ``read_table`` names is read
    (``snowflake.read_table``), the feature functions are applied to it
    (``run_features``), and the result is written as the table
    ``write_table`` names (``snowflake.write_table``).
    """
    settings = read_settings(Path(project_folder) / settings_path)
    check_features_settings(settings)
    table = settings["write_table"]
    check_overwrite(table, snowflake.table_exists(session, table), settings["overwrite"])
    df = snowflake.read_table(session, settings["read_table"])
    featured = run_features(settings, df, project_folder)
    snowflake.write_table(session, featured, table)
    print(f"The features stage wrote the table {table}: {len(featured):,} rows and {featured.shape[1]} columns.")
    return table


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


def run_end_to_end_job(
    session,
    project: dict,
    project_folder: str | Path,
    settings_paths: list[str],
    git_commit: str | None,
    record_folder: str | Path,
) -> str:
    """Run the pull, the features stage and an experiment, in that order, and return the experiment's run name.

    ``settings_paths`` is the pull's, the features stage's and the
    experiment's settings file, in that order, each a path in
    ``project_folder``. All three are checked before the pull runs
    (``check_end_to_end_settings``). Then each stage runs as it does alone
    (``run_pull_job``, ``run_features_job``, ``run_experiment_job``), and
    the first that fails stops the run: its error is raised, and no stage
    after it runs. The register stage is never part of an end-to-end run.
    """
    check_end_to_end_settings(project_folder, settings_paths)
    pull_path, features_path, experiment_path = settings_paths
    run_pull_job(session, project_folder, pull_path)
    run_features_job(session, project_folder, features_path)
    return run_experiment_job(session, project, project_folder, experiment_path, git_commit, record_folder)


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
    elif arguments.stage == "pull":
        run_pull_job(session, project_folder, arguments.settings)
    elif arguments.stage == "features":
        run_features_job(session, project_folder, arguments.settings)
    elif arguments.stage == "end_to_end":
        settings_paths = [arguments.settings, *arguments.more_settings]
        record_folder = tempfile.mkdtemp(prefix="record_")
        run_end_to_end_job(session, project, project_folder, settings_paths, arguments.git_commit, record_folder)
    elif arguments.stage == "register":
        run_register_job(session, project, project_folder, arguments.settings, tempfile.mkdtemp(prefix="register_"))


if __name__ == "__main__":
    main()
