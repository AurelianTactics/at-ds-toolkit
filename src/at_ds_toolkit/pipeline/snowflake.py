"""The Snowflake module: every Snowflake call of the training pipeline, as plain functions (ADR 0005).

No other module of the pipeline imports Snowflake: the rest take and return
DataFrames and local paths, so leaving Snowflake means rewriting this one
module. Each call here is one the proving job proved in the owner's account
(docs/pipeline/proving-job.md), made the same way, but for ``run_sql`` and
``table_exists``, which the pull job proves. CI has no connection, so
nothing here is run by the tests; the owner proves it by running a job
(docs/pipeline/jobs.md).

Two callers use it: the submit command, on the owner's machine, connects
and submits a job; the job entry, inside the job, runs the pull's SQL,
checks that a table exists, reads and writes tables, tunes with Snowflake's
tuner and logs a record to a run.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from snowflake.ml import jobs
from snowflake.ml.experiment import ExperimentTracking
from snowflake.snowpark import Session

import at_ds_toolkit

from .record import all_rows_metrics, flatten_settings, settings_hash
from .tuning import TUNER_SCORE, tuner_outputs, tuner_search_space, tuner_trial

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


def run_sql(session: Session, sql: str) -> pd.DataFrame:
    """Run the query ``sql``, one select statement, in the session's database and schema, and return its rows."""
    return session.sql(sql).to_pandas()


def write_table(session: Session, df: pd.DataFrame, name: str) -> None:
    """Write ``df`` as the table ``name``, in the session's database and schema, replacing a table of that name.

    Written as the proving job's fact 2 wrote its table, so the column names
    keep their case and a date column stays a date. Whether a table of that
    name may be replaced is the caller's to check first (``table_exists``).
    """
    session.write_pandas(df, name, auto_create_table=True, overwrite=True, use_logical_type=True)


def table_exists(session: Session, name: str) -> bool:
    """Return whether the table ``name`` exists in the session's database and schema.

    The name is matched exactly, as ``write_table`` writes it: a name in
    capitals, such as ``CUSTOMER_CHURN``, is the table Snowflake shows.
    """
    query = "select count(*) from information_schema.tables where table_schema = current_schema() and table_name = ?"
    return session.sql(query, params=[name]).collect()[0][0] > 0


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


def tuner(
    score: Callable[[dict], float],
    ranges: dict,
    trials: int,
    search: str,
    seed: int,
    higher_is_better: bool,
) -> tuple[dict, pd.DataFrame]:
    """Run ``trials`` trials of Snowflake's tuner, and return the best hyperparameters and the table of trials.

    It takes and returns what the plain random search (``random_search``)
    does, so either can tune an experiment. The search space comes from
    ``ranges`` (``tuner_search_space``): with ``search`` ``random``,
    Snowflake's random search, seeded with ``seed``, draws a range of two
    integers as integers and any other evenly; with ``search`` ``bayes``,
    Snowflake's Bayesian search, which takes no seed, draws every range
    evenly, and a hyperparameter whose range is two integers is rounded
    inside the trial (``tuner_trial``). Each trial hands its hyperparameters
    to ``score`` and reports the score it returns, with the trial's
    hyperparameters as its model, because the tuner opens the best trial's
    model when the trials end; the pipeline makes the final fit itself. The
    best hyperparameters and the table of trials come from the tuner's
    results (``tuner_outputs``), with the plain random search's columns.
    Run inside a job: the tuner ships only in the runtime image.
    """
    # Snowflake's tuner ships only in the runtime image, not in snowflake-ml-python, so it is imported here.
    from snowflake.ml.modeling import tune
    from snowflake.ml.modeling.tune.search import BayesOpt, RandomSearch

    search_space = {}
    for name, (sampling, low, high) in tuner_search_space(ranges, search).items():
        if sampling == "randint":
            search_space[name] = tune.randint(low, high)
        else:
            search_space[name] = tune.uniform(low, high)
    if search == "random":
        search_alg = RandomSearch(random_state=seed)
    else:
        search_alg = BayesOpt()

    def train_func() -> None:
        context = tune.get_tuner_context()
        trial = tuner_trial(context.get_hyper_params(), ranges)
        context.report(metrics={TUNER_SCORE: float(score(trial))}, model=trial)

    # Each trial fits in its own process, not through a distributed Snowflake trainer, so uses_snowflake_trainer is
    # False, as in the proving job.
    config = tune.TunerConfig(
        metric=TUNER_SCORE,
        mode="max" if higher_is_better else "min",
        search_alg=search_alg,
        num_trials=trials,
        uses_snowflake_trainer=False,
    )
    results = tune.Tuner(train_func, search_space, config).run()
    return tuner_outputs(results.results, ranges, higher_is_better)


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
