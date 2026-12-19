"""The job entry: the one script a job of the training pipeline runs, inside a Snowflake ML Job.

The owner never runs it by hand: the submit command, scripts/submit_job.py,
copies it into the job's directory beside the project folder, as
``project/``, and submits that directory with the toolkit as an import. The
steps are in docs/pipeline/jobs.md.

    python job_entry.py experiment experiments/base.yaml --role ROLE [--git-commit SHA]
    python job_entry.py experiment experiments --role ROLE [--git-commit SHA] [--skip-finished]
    python job_entry.py end_to_end pull.yaml features.yaml experiments/base.yaml --role ROLE [--git-commit SHA]
    python job_entry.py end_to_end pull.yaml features.yaml experiments --role ROLE [--git-commit SHA]

It takes the stage to run and the path of a settings file, relative to the
project folder; an end-to-end run takes three, the pull's, the features
stage's and the experiment's, or a folder of experiment settings files,
run as an experiment batch on the one pull. It reads the project settings
(``project.yaml``) for the database, schema and Snowflake experiment, calls
the Snowflake module to run SQL, read, write and log, and calls the stage
function between. A job has no git repository, so the git commit is passed
in by the submit command, with the role it found.

Before anything is read or written, the job's session is checked
(``snowflake.job_session``): its first log lines are its role, database,
schema and secondary roles, and it stops when a secondary role is still
active, when its role is not the one passed, or when its database or schema
is not the project's.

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
from at_ds_toolkit.pipeline.batch import closing_row, find_settings_files, finished_run, main_metric_values
from at_ds_toolkit.pipeline.job_rules import (
    PROJECT_DIR,
    STAGES,
    check_end_to_end_settings,
    check_project,
    check_row_count,
    check_sql,
    check_stage_allowed,
    limited_sql,
    row_count_line,
    settings_count_fault,
    skip_finished_fault,
    table_stamp,
    table_type_for,
    writes_tables,
)
from at_ds_toolkit.pipeline.record import (
    MODEL_FILE,
    RUN_FACTS_FILE,
    SETTINGS_FILE,
    TREATMENT_FILE,
    first_line,
    log_line,
    run_name,
    settings_hash,
    write_traceback,
)
from at_ds_toolkit.pipeline.register import (
    check_registrable,
    check_run_finished,
    code_folder,
    feature_dtypes,
    read_model,
    registration_comment,
    run_status,
    signature_inputs,
)
from at_ds_toolkit.pipeline.settings import read_project_settings


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the stage, the settings file's path in the project folder, the role and the git commit, from the command line.

    An end-to-end run takes three settings files, the pull's, the features
    stage's and the experiment's: the first is ``settings`` and the other
    two ``more_settings``; the experiment's may be a folder. Any other stage
    takes one. The wrong number stops with one line
    (``settings_count_fault``), and so does ``--skip-finished`` given to any
    stage but the experiment, an end-to-end run among them
    (``skip_finished_fault``).
    """
    parser = argparse.ArgumentParser(description="The job entry of the training pipeline, run inside a job.")
    parser.add_argument("stage", choices=STAGES, help="the stage to run")
    parser.add_argument("settings", help="the path of the settings file, relative to the project folder")
    parser.add_argument("more_settings", nargs="*", help="end_to_end only: the features and experiment settings files")
    parser.add_argument("--role", required=True, help="the role the submit command found, which the job's must be")
    parser.add_argument("--git-commit", default=None, help="the git commit the submit command read")
    parser.add_argument(
        "--skip-finished", action="store_true", help="in a batch, skip a settings file whose settings already finished"
    )
    arguments = parser.parse_args(argv)
    fault = settings_count_fault(arguments.stage, arguments.more_settings) or skip_finished_fault(
        arguments.stage, arguments.skip_finished
    )
    if fault is not None:
        parser.error(fault)
    return arguments


def run_experiment_job(
    session,
    project: dict,
    project_folder: str | Path,
    settings_path: str,
    git_commit: str | None,
    record_folder: str | Path,
    started: datetime | None = None,
    rows: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Run the experiment of one settings file, log its record to a run, and return its metrics table.

    The metrics table is the one held in memory, at full precision, not
    ``metrics.csv``, which is rounded; it is None when the metrics table
    failed.

    ``project`` is the project settings, and ``settings_path`` the
    experiment settings file's path in ``project_folder``. The run is named
    by the settings file and the start time (``run_name``), ``started`` when
    given, as a batch job gives it, or else now. The settings are
    resolved (``resolve_experiment_settings``: laid over their base file,
    checked and given every default), the table they name is read
    (``snowflake.read_table``), or, given ``rows``, as an end-to-end run
    under ``keep_rows: none`` hands them on, a copy of those rows is used
    and no table is read, so an experiment of a batch cannot change the rows
    the next one sees. Then the experiment runs (``run_experiment``)
    into ``record_folder``, a new or empty folder on the job's disk, tuned by
    Snowflake's tuner (``snowflake.tuner``) when it has a ``tune`` section. The record is then logged
    to the run in the project's Snowflake experiment
    (``snowflake.log_record``), which outlives the job. An experiment whose
    metrics table failed still finishes, and its run gets no metrics.

    An experiment that fails, a settings file that fails its check among
    them, has its traceback written into the record as ``traceback.txt``
    and a last log line naming the error; its record is logged too, with
    the resolved settings when they were resolved, so with none for a
    settings file that failed its check, and its run ends as failed. The
    error is then raised again, so the job fails. The settings logged, the
    record's and those hashed to skip a settings file in a batch are the
    same resolved settings.
    """
    name = run_name(settings_path, started or datetime.now(UTC))
    record_folder = Path(record_folder)
    snowflake_experiment = project["snowflake_experiment"]
    settings = None
    try:
        settings = resolve_experiment_settings(Path(project_folder) / settings_path)
        if rows is None:
            df = snowflake.read_table(session, project["database"], project["schema"], settings["table"])
        else:
            df = rows.copy()
        metrics = run_experiment(settings, df, record_folder, git_commit, snowflake.tuner)
    # Any error fails the experiment: its record is logged, then the error raised again.
    except Exception as error:
        write_traceback(record_folder, traceback.format_exc())
        log_line(record_folder, f"The experiment failed: {first_line(error)}")
        snowflake.log_record(
            session, snowflake_experiment, name, record_folder, settings=settings, metrics=None, failed=True
        )
        raise
    snowflake.log_record(
        session, snowflake_experiment, name, record_folder, settings=settings, metrics=metrics, failed=False
    )
    return metrics


def read_back_run(
    session, snowflake_experiment: str, run: str, folder: Path
) -> tuple[list[tuple[str, str]], object, dict[str, Path]]:
    """Read a finished run's model back, and the files saved with it, and return its signature's inputs, model and
    those files.

    The run's resolved settings (``settings.yaml``) are read back first,
    and a WoE model or an IV model stops the stage (``check_registrable``)
    before anything more is read. Then its run facts (``run_facts.yaml``):
    a run whose run facts hold no dtypes of its features stops the stage
    (``feature_dtypes``), and the others give the inputs of the model's
    signature (``signature_inputs``). Then the fitted model (``model.pkl``) and the
    learned treatment values (``treatment.json``) are read back; a
    calibrated run's model is its calibrated model, with no other file.
    Each file is downloaded into ``folder`` (``snowflake.download_run_file``).
    The files returned map each file's name, such as ``treatment.json``, to
    its path: the settings, then the treatment.
    """
    settings_file = snowflake.download_run_file(session, snowflake_experiment, run, SETTINGS_FILE, folder)
    run_settings = read_settings(settings_file)
    check_registrable(run, run_settings["algorithm"])
    run_facts = read_settings(snowflake.download_run_file(session, snowflake_experiment, run, RUN_FACTS_FILE, folder))
    inputs = signature_inputs(feature_dtypes(run, run_facts))
    model = read_model(snowflake.download_run_file(session, snowflake_experiment, run, MODEL_FILE, folder))
    files = {SETTINGS_FILE: settings_file}
    files[TREATMENT_FILE] = snowflake.download_run_file(session, snowflake_experiment, run, TREATMENT_FILE, folder)
    return inputs, model, files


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
    of every run (``snowflake.read_run_statuses``). Its model, its
    signature's inputs and the files saved with it are read back (``read_back_run``)
    into ``folder``, a new or empty folder on the job's disk; no table is
    read. The model is registered under the settings' ``model_name`` and
    ``version_name``, given its signature and no row, with the learned
    treatment values and the pipeline's code (``code_folder``) saved with
    it (``snowflake.register_model``).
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
    inputs, model, files = read_back_run(session, snowflake_experiment, run, Path(folder) / "run")
    snowflake.register_model(
        session,
        model,
        settings["model_name"],
        settings["version_name"],
        inputs,
        list(files.values()),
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
    rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run an experiment batch in one job, logging each experiment to its own run as it ends; return the closing table.

    ``settings_folder`` is a folder of experiment settings files in
    ``project_folder``; its ``.yaml`` files, a base file among them, run one
    at a time, in name order (``find_settings_files``), each with
    ``run_batch_experiment`` into its own record folder in
    ``records_folder``, named for its settings file without ``.yaml``.
    Given ``rows``, as an end-to-end run under ``keep_rows: none`` hands
    them on, each experiment runs on them and reads no table. Each
    experiment's record is logged to its run when it ends, so the runs that
    finished survive a job that is killed later. An experiment that fails
    stops none after it.

    With ``skip_finished``, the runs of the project's Snowflake experiment
    are read once, before the first experiment: their settings
    (``snowflake.read_run_settings``) and their statuses
    (``snowflake.read_run_statuses``), each creating the Snowflake
    experiment when it is missing. A settings file with a finished run of
    the same resolved settings, by the hash of the settings with every
    default filled (ADR 0007), is then skipped.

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
    closing_rows = []
    for number, settings_file in enumerate(settings_files, start=1):
        print(f"Experiment {number} of {len(settings_files)}: {settings_file.name}")
        settings_path = settings_file.relative_to(project_folder).as_posix()
        record_folder = Path(records_folder) / settings_file.stem
        closing_rows.append(
            run_batch_experiment(
                session, project, project_folder, settings_path, git_commit, record_folder, statuses, run_settings, rows
            )
        )
    table = pd.DataFrame(closing_rows)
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
    rows: pd.DataFrame | None = None,
) -> dict:
    """Run, or skip, the experiment of one settings file of a batch job, and return its row of the closing table.

    Given ``statuses`` and ``run_settings``, the statuses and the settings
    of the runs of the project's Snowflake experiment, the settings file is
    skipped when it has a finished run with the same hash of resolved
    settings (``finished_run``), and its row names that run
    (``skipped_row``). A settings file that cannot be resolved, one that
    fails its check among them, is never skipped: it runs, and fails.
    Otherwise its experiment runs and is logged to its own run
    (``batch_experiment_row``), on ``rows`` when given.
    """
    settings = resolved_settings_or_none(project_folder / settings_path)
    earlier = None
    if statuses is not None and settings is not None:
        earlier = finished_run(statuses, run_settings, settings_path, settings_hash(settings))
    if earlier is not None:
        return skipped_row(settings_path, earlier)
    return batch_experiment_row(
        session, project, project_folder, settings_path, git_commit, record_folder, settings, rows
    )


def skipped_row(settings_path: str, earlier: str) -> dict:
    """Print that the settings file was skipped, and return its row of a batch job's closing table, naming ``earlier``.

    ``earlier`` is the finished run of the same resolved settings that
    skipped it.
    """
    print(f"Skipped {Path(settings_path).name}: its run {earlier} finished with the same resolved settings.")
    return closing_row(settings_path, "skipped") | {"run_name": earlier}


def batch_experiment_row(
    session,
    project: dict,
    project_folder: Path,
    settings_path: str,
    git_commit: str | None,
    record_folder: Path,
    settings: dict | None,
    rows: pd.DataFrame | None = None,
) -> dict:
    """Run the experiment of one settings file of a batch job, log it to its own run, and return its closing row.

    The experiment runs and is logged as one settings file runs alone
    (``run_experiment_job``), on ``rows`` when given, as an end-to-end run
    under ``keep_rows: none`` hands them on. ``settings`` is its resolved settings, or None
    when they could not be resolved, as then the experiment fails. The row
    gives the main metric on all the test rows and on all the validation
    rows, read from the metrics table the experiment returns
    (``main_metric_values``), at full precision, not from the rounded
    ``metrics.csv``; both are missing when the metrics table failed. It
    gives the run's name too. An error fails this experiment only: its row
    holds the first line of the error, and the batch goes on.
    """
    started = datetime.now(UTC)
    timer = time.perf_counter()
    main_metric, test_value, validation_value, error = None, float("nan"), float("nan"), None
    try:
        metrics = run_experiment_job(
            session, project, project_folder, settings_path, git_commit, record_folder, started, rows
        )
        main_metric = settings["main_metric"]
        test_value, validation_value = main_metric_values(metrics, main_metric)
    # Any error fails this experiment only, so every exception is caught; an interrupt still stops the batch.
    except Exception as caught:  # noqa: BLE001
        error = first_line(caught)
    status = "finished" if error is None else "failed"
    run_time_seconds = round(time.perf_counter() - timer, 1)
    row = closing_row(settings_path, status, main_metric, test_value, validation_value, run_time_seconds, error)
    return row | {"run_name": run_name(settings_path, started)}


def resolved_settings_or_none(path: Path) -> dict | None:
    """Return the resolved settings of the experiment settings file at ``path``, or None when they cannot be resolved,
    as when the file fails its check."""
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


def run_pull_job(
    session, project: dict, project_folder: str | Path, settings_path: str, git_commit: str | None
) -> pd.DataFrame:
    """Run the pull of one settings file, write its table, unless ``keep_rows`` is ``none``, and return its rows.

    ``project`` is the project settings, whose ``database`` and ``schema``
    every table call names. ``settings_path`` is the pull settings file's
    path in ``project_folder``. The settings are read and checked, and
    whether the table ``write_table`` names may be written, with the table
    stamp the pull gives it (``table_stamp``: the project's Snowflake
    experiment, ``pull``, the settings file and ``git_commit``), is checked
    (``snowflake.table_write_decision``) before the SQL runs; under
    ``keep_rows: none`` nothing is written, so nothing is checked. The SQL file they
    name is read and held to the SQL rule again (``check_sql``), every table
    it reads named in full in the project's ``source_database`` or
    ``database``. Only then is it wrapped with a limit (``limited_sql``):
    ``max_rows + 1`` rows, or ``limit_rows`` when the settings give it, and
    run (``snowflake.run_sql``). A result of more than ``max_rows`` rows
    stops the pull before any treatment function runs
    (``check_row_count``), and the row count is printed against
    ``max_rows``, with a subset said to be one (``row_count_line``). Then
    the treatment functions are applied to its rows (``run_pull``), and the
    result is written as that table, with that stamp, which records
    ``limit_rows`` for a subset (``snowflake.write_table``, which checks
    again). The table is transient under ``keep_rows: tables`` and
    temporary, with no stamp, under ``temporary_tables`` (``table_type_for``).
    Under ``none`` no table is written: the rows are only returned, for an
    end-to-end run to hand on to the features stage.
    """
    settings = read_settings(Path(project_folder) / settings_path)
    check_pull_settings(settings)
    database, schema, table = project["database"], project["schema"], settings["write_table"]
    max_rows, limit_rows = settings["max_rows"], settings.get("limit_rows")
    stamp = table_stamp(project["snowflake_experiment"], "pull", settings_path, git_commit, limit_rows)
    writes = writes_tables(project["keep_rows"])
    if writes:
        table_type = table_type_for(project["keep_rows"])
        snowflake.table_write_decision(session, database, schema, table, stamp, settings["overwrite"], table_type)
    sql = (Path(project_folder) / settings["sql"]).read_text(encoding="utf-8")
    check_sql(sql, project["source_database"], database)
    df = snowflake.run_sql(session, limited_sql(sql, max_rows, limit_rows))
    check_row_count(len(df), max_rows)
    print(row_count_line(len(df), max_rows, limit_rows))
    pulled = run_pull(settings, df, project_folder)
    if writes:
        snowflake.write_table(session, pulled, database, schema, table, stamp, settings["overwrite"], table_type)
        print(f"The pull wrote the table {table}: {len(pulled):,} rows and {pulled.shape[1]} columns.")
    else:
        print(
            f"The pull handed on {len(pulled):,} rows and {pulled.shape[1]} columns to the features stage, "
            "writing no table."
        )
    return pulled


def run_features_job(
    session,
    project: dict,
    project_folder: str | Path,
    settings_path: str,
    git_commit: str | None,
    rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run the features stage of one settings file, write its table, unless ``keep_rows`` is ``none``, and return its
    rows.

    ``project`` is the project settings, whose ``database`` and ``schema``
    every table call names. ``settings_path`` is the features settings
    file's path in ``project_folder``. The settings are read and checked,
    and whether the table ``write_table`` names may be written, with the
    table stamp the stage gives it (``table_stamp``: the project's
    Snowflake experiment, ``features``, the settings file and
    ``git_commit``, and the ``limit_rows`` the table stamp of its
    ``read_table`` records, so a table made from a subset pull says it is
    one), is checked (``snowflake.table_write_decision``) before the
    table is read. A pull's temporary table has no stamp, and neither has
    the features stage's, so only a kept table carries ``limit_rows`` on. Then the table ``read_table`` names is read
    (``snowflake.read_table``), the feature functions are applied to it
    (``run_features``), and the result is written as that table, with that
    stamp (``snowflake.write_table``, which checks again), of the type
    ``keep_rows`` gives it, as the pull's is (``table_type_for``).

    Under ``keep_rows: none`` the stage is given ``rows``, the rows the
    pull handed on in an end-to-end run, in place of its ``read_table``:
    no table is read or written, so nothing is checked, and the featured
    rows are only returned, for the experiments.
    """
    settings = read_settings(Path(project_folder) / settings_path)
    check_features_settings(settings)
    if not writes_tables(project["keep_rows"]):
        featured = run_features(settings, rows, project_folder)
        print(
            f"The features stage handed on {len(featured):,} rows and {featured.shape[1]} columns to the experiments, "
            "writing no table."
        )
        return featured
    database, schema, table = project["database"], project["schema"], settings["write_table"]
    pull_stamp = snowflake.read_table_stamp(session, database, schema, settings["read_table"])
    limit_rows = None if pull_stamp is None else pull_stamp.get("limit_rows")
    stamp = table_stamp(project["snowflake_experiment"], "features", settings_path, git_commit, limit_rows)
    table_type = table_type_for(project["keep_rows"])
    snowflake.table_write_decision(session, database, schema, table, stamp, settings["overwrite"], table_type)
    df = snowflake.read_table(session, database, schema, settings["read_table"])
    featured = run_features(settings, df, project_folder)
    snowflake.write_table(session, featured, database, schema, table, stamp, settings["overwrite"], table_type)
    print(f"The features stage wrote the table {table}: {len(featured):,} rows and {featured.shape[1]} columns.")
    return featured


def run_end_to_end_job(
    session,
    project: dict,
    project_folder: str | Path,
    settings_paths: list[str],
    git_commit: str | None,
    record_folder: str | Path,
) -> pd.DataFrame | None:
    """Run the pull, the features stage and an experiment or an experiment batch, in that order; return the
    experiment's metrics table, or the batch's closing table.

    The metrics table is the one ``run_experiment_job`` returns, at full
    precision; it is None when the metrics table failed.

    ``settings_paths`` is the pull's, the features stage's and the
    experiment's settings file, in that order, each a path in
    ``project_folder``. The third may be a folder of experiment settings
    files, so that a whole experiment batch shares one pull. Every settings
    file is checked before the pull runs, each experiment's resolved and
    held to read the table the features stage writes
    (``check_end_to_end_settings``). Then each stage runs as it does alone
    (``run_pull_job``, ``run_features_job``, ``run_experiment_job``), and
    the first that fails stops the run: its error is raised, and no stage
    after it runs. A folder runs as the experiment batch job runs it
    (``run_batch_job``), into ``record_folder``, a record folder for each
    experiment, never skipping one, as a try always pulls: one at a time,
    in name order, a failure stopping none, each record logged as its
    experiment ends, and the closing table printed at the end; then the run
    fails when any experiment failed (``fail_when_any_failed``). The
    register stage is never part of an end-to-end run.

    How the rows move depends on ``keep_rows``. Under ``tables`` and
    ``temporary_tables`` each stage reads the table the stage before wrote,
    so the experiments see the rows, and the dtypes, Snowflake gives back.
    Under ``none`` no table is written or read: the pull's rows are handed
    to the features stage, and the features stage's to each experiment, in
    the job's memory, with the dtypes pandas gave them. The table names
    stay in the settings files, and are still checked to match.
    """
    check_end_to_end_settings(project_folder, settings_paths)
    pull_path, features_path, experiment_path = settings_paths
    in_memory = not writes_tables(project["keep_rows"])
    pulled = run_pull_job(session, project, project_folder, pull_path, git_commit)
    featured = run_features_job(
        session, project, project_folder, features_path, git_commit, rows=pulled if in_memory else None
    )
    rows = featured if in_memory else None
    if (Path(project_folder) / experiment_path).is_dir():
        table = run_batch_job(
            session, project, project_folder, experiment_path, git_commit, record_folder, skip_finished=False, rows=rows
        )
        fail_when_any_failed(table)
        return table
    return run_experiment_job(session, project, project_folder, experiment_path, git_commit, record_folder, rows=rows)


def main(argv: list[str] | None = None) -> None:
    """Run the stage the command line names on the settings file or folder it names, in the project beside this script.

    Every job rule is run on the project folder first (``check_project``),
    before anything is read or written, and a fault stops the job. Then a
    stage ``keep_rows`` does not allow stops it, before its session starts
    (``check_stage_allowed``): under ``temporary_tables`` and ``none`` only
    an end-to-end run and the register stage run. A folder
    of experiment settings files runs as an experiment batch, and the job
    then fails when any experiment of it failed, after the closing table.
    """
    arguments = parse_arguments(argv)
    project_folder = Path(__file__).parent / PROJECT_DIR
    check_project(project_folder)
    project = read_project_settings(project_folder)
    check_stage_allowed(project["keep_rows"], arguments.stage)
    session = snowflake.job_session(project["database"], project["schema"], arguments.role)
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
        run_pull_job(session, project, project_folder, arguments.settings, arguments.git_commit)
    elif arguments.stage == "features":
        run_features_job(session, project, project_folder, arguments.settings, arguments.git_commit)
    elif arguments.stage == "end_to_end":
        settings_paths = [arguments.settings, *arguments.more_settings]
        record_folder = tempfile.mkdtemp(prefix="record_")
        run_end_to_end_job(session, project, project_folder, settings_paths, arguments.git_commit, record_folder)
    elif arguments.stage == "register":
        run_register_job(session, project, project_folder, arguments.settings, tempfile.mkdtemp(prefix="register_"))


if __name__ == "__main__":
    main()
