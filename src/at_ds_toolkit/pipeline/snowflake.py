"""The Snowflake module: every Snowflake call of the training pipeline, as plain functions (ADR 0005).

No other module of the pipeline imports Snowflake: the rest take and return
DataFrames and local paths, so leaving Snowflake means rewriting this one
module. Each call here is one the proving job proved in the owner's account
(docs/pipeline/proving-job.md), made the same way. CI has no connection, so
nothing here is run by the tests; the owner proves it by running a job
(docs/pipeline/jobs.md).

Two callers use it: the submit command, on the owner's machine, connects
and submits a job; the job entry, inside the job, reads a table and logs a
record to a run, and for the register stage reads a run's status and files
back and registers a model, calls the proving job did not prove, written as
snowflake-ml-python 2.10.0's own source makes them (docs/pipeline/register.md).
"""

import json
from pathlib import Path

import pandas as pd
from snowflake.ml import jobs
from snowflake.ml.experiment import ExperimentTracking
from snowflake.ml.registry import Registry
from snowflake.snowpark import Session

import at_ds_toolkit

from .record import all_rows_metrics, flatten_settings, settings_hash

# The folder of a run the record folder's files are logged under, as in record/metrics.csv.
RECORD_ARTIFACT_PATH = "record"
# The name the hash of the resolved settings is logged under, beside the settings.
SETTINGS_HASH_NAME = "settings_hash"
# The status a failed experiment's run ends with.
FAILED = "FAILED"


def connect(connection: str | None, database: str, schema: str) -> Session:
    """Return a session from the owner's own Snowflake connection file, working in ``database`` and ``schema``.

    The connection is the one named ``connection`` in the connection file
    (``~/.snowflake/connections.toml``), or its default one when None, so
    no account and no credential is ever in a settings file. Run on the
    owner's machine.
    """
    if connection is None:
        session = Session.builder.create()
    else:
        session = Session.builder.config("connection_name", connection).create()
    session.use_database(database)
    session.use_schema(schema)
    return session


def job_session(database: str, schema: str) -> Session:
    """Return the session a job runs with, working in ``database`` and ``schema``. Run inside a job."""
    session = Session.builder.getOrCreate()
    session.use_database(database)
    session.use_schema(schema)
    return session


def read_table(session: Session, name: str) -> pd.DataFrame:
    """Read the table ``name``, in the session's database and schema, into a pandas DataFrame and return it."""
    return session.table(name).to_pandas()


def log_record(
    session: Session,
    snowflake_experiment: str,
    run_name: str,
    record_folder: str | Path,
    settings: dict | None,
    metrics: pd.DataFrame | None,
    failed: bool,
) -> None:
    """Log an experiment's record to the run ``run_name`` of the Snowflake experiment ``snowflake_experiment``.

    The Snowflake experiment, which holds one project, is created when it is
    missing. The run is logged:

    - the resolved settings, flattened to dotted names (``flatten_settings``),
      and their hash under ``settings_hash`` (``settings_hash``), unless
      ``settings`` is None, as when the settings file could not be read;
    - the metrics of all the rows of each row set (``all_rows_metrics``),
      unless ``metrics`` is None, as when the experiment failed;
    - every file of ``record_folder``, under ``record``.

    The run then ends as finished, or with ``failed`` as failed.
    """
    tracking = ExperimentTracking(session)
    tracking.set_experiment(snowflake_experiment)
    tracking.start_run(run_name)
    if settings is not None:
        tracking.log_params(flatten_settings(settings) | {SETTINGS_HASH_NAME: settings_hash(settings)})
    if metrics is not None:
        tracking.log_metrics(all_rows_metrics(metrics))
    tracking.log_artifact(str(record_folder), artifact_path=RECORD_ARTIFACT_PATH)
    if failed:
        tracking.end_run(status=FAILED)
    else:
        tracking.end_run()
    status = "failed" if failed else "finished"
    print(f"Logged the record to the run {run_name} of the Snowflake experiment {snowflake_experiment}, {status}.")


def submit_job(
    session: Session, directory: str | Path, entrypoint: str, args: list[str], project: dict, name: str
) -> jobs.MLJob:
    """Submit the folder ``directory`` as a job that runs its script ``entrypoint`` with ``args``, and return the job.

    ``project`` is the project settings: the job runs on its
    ``compute_pool``, in its ``database`` and ``schema``, on the runtime its
    ``runtime`` names, and the directory is uploaded to its
    ``snowflake_stage``, created when it is missing. The toolkit is uploaded
    with it as an import, so the job imports it. The job is named ``name``,
    to which Snowflake adds a unique suffix. Run on the owner's machine.
    """
    return jobs.submit_directory(
        str(directory),
        project["compute_pool"],
        entrypoint=entrypoint,
        stage_name=project["snowflake_stage"],
        args=args,
        session=session,
        database=project["database"],
        schema=project["schema"],
        imports=[at_ds_toolkit],
        runtime_environment=project["runtime"],
        name=name,
    )


def run_status(session: Session, snowflake_experiment: str, run_name: str) -> str | None:
    """Return the status of the run ``run_name`` of the Snowflake experiment ``snowflake_experiment``, or None.

    The status is Snowflake's, such as ``FINISHED`` or ``FAILED``; None
    means the Snowflake experiment holds no run of that name. A run's name
    is read in upper case, as Snowflake reads a plain name. The runs are
    listed with ``SHOW RUNS``, as snowflake-ml-python 2.10.0 itself reads a
    run's status, each run's status in the JSON of its ``metadata`` column.
    The proving job did not prove this call.
    """
    rows = session.sql(f"SHOW RUNS IN EXPERIMENT {snowflake_experiment}").collect()
    for row in rows:
        if row["name"] == run_name.upper():
            return json.loads(row["metadata"])["status"]
    return None


def download_run_file(
    session: Session, snowflake_experiment: str, run_name: str, file_name: str, folder: str | Path
) -> Path:
    """Download the record's file ``file_name`` logged to the run ``run_name`` into ``folder``, and return its path.

    The file is the one logged under ``record``, as in ``record/model.pkl``,
    downloaded as the proving job's fact 4 downloaded a file back. A file
    the run does not hold raises a FileNotFoundError naming it.
    """
    tracking = ExperimentTracking(session)
    tracking.set_experiment(snowflake_experiment)
    tracking.download_artifacts(run_name, artifact_path=f"{RECORD_ARTIFACT_PATH}/{file_name}", target_path=str(folder))
    found = sorted(Path(folder).rglob(file_name))
    if not found:
        raise FileNotFoundError(f"The run {run_name} holds no file {RECORD_ARTIFACT_PATH}/{file_name}.")
    print(f"Read {RECORD_ARTIFACT_PATH}/{file_name} back from the run {run_name}.")
    return found[0]


def register_model(
    session: Session,
    model,
    model_name: str,
    version_name: str,
    sample_rows: pd.DataFrame,
    files: list[str | Path],
    code_folder: str | Path,
    comment: str,
) -> None:
    """Register ``model`` in the Snowflake Model Registry as the version ``version_name`` of the model ``model_name``.

    The Model Registry is the one in the session's database and schema.
    ``sample_rows``, a few rows as the model sees them, show it the columns
    and dtypes the model takes. Each of ``files``, such as the learned
    treatment values (``treatment.json``), is saved with the model under
    ``record``, and ``code_folder``, the pipeline's code, is saved with it
    as code. The proving job did not prove this call.
    """
    registry = Registry(session)
    registry.log_model(
        model,
        model_name=model_name,
        version_name=version_name,
        comment=comment,
        sample_input_data=sample_rows,
        user_files={RECORD_ARTIFACT_PATH: [str(file) for file in files]},
        code_paths=[str(code_folder)],
    )
    print(f"Registered the model as version {version_name} of {model_name} in the Snowflake Model Registry.")
