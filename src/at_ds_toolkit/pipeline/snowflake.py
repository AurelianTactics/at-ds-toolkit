"""The Snowflake module: every Snowflake call of the training pipeline, as plain functions (ADR 0005).

No other module of the pipeline imports Snowflake: the rest take and return
DataFrames and local paths, so leaving Snowflake means rewriting this one
module. Each call here is one the proving job proved in the owner's account
(docs/pipeline/proving-job.md), made the same way, but for ``run_sql`` and
``table_exists``, which the pull job proves. CI has no connection, so
nothing here is run by the tests; the owner proves it by running a job
(docs/pipeline/jobs.md).

Two callers use it: the submit command, on the user's machine, connects,
decides each table a job writes, and submits a job; the job entry, inside the job, runs the pull's SQL,
checks that a table exists, reads and writes tables, tunes with Snowflake's
tuner, logs a record to a run, and reads the runs' statuses and settings
back for ``--skip-finished``. The owner also calls it from a notebook to
read the runs back into the comparison table; the proving job did not
prove reading a run's settings, metrics and status back
(docs/pipeline/comparison.md). For the register stage, the job entry reads
a run's file back and registers a model; registering was not proved either
(docs/pipeline/register.md). The list_tables command reads the schema's
tables and the runs' settings with statements that read and create nothing
(docs/pipeline/jobs.md, "List the tables the pipeline wrote"). The
check_grants command, and the submit command before every job, read the
session's warehouse and the grants of its role, and create nothing either.

Every session is checked as it starts (``check_session``, called by
``connect`` and ``job_session``), and every read, write and check that a
table exists names its database and schema, so none relies on the
session's current ones (docs/pipeline/jobs.md, "The session check").

``write_table`` decides itself whether a table may be written, from the
table stamp the table carries (``table_write_decision``), and sets the new
stamp as the table's comment after it writes; reading and setting a
table's comment are not yet proven in the account (docs/pipeline/jobs.md,
"The table stamp").
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from snowflake.ml import jobs
from snowflake.ml.experiment import ExperimentTracking
from snowflake.ml.model.model_signature import DataType, FeatureSpec, ModelSignature
from snowflake.ml.registry import Registry
from snowflake.snowpark import Session

import at_ds_toolkit

from .comparison import comparison_table
from .job_rules import read_stamp, stamp_text, write_decision
from .record import FAILED_STATUS, SETTINGS_HASH_NAME, all_rows_metrics, flatten_settings, settings_hash
from .tuning import TUNER_SCORE, tuner_outputs, tuner_search_space, tuner_trial

# The folder of a run the record folder's files are logged under, as in record/metrics.csv.
RECORD_ARTIFACT_PATH = "record"
# The statement that switches the session's secondary roles off, so only its primary role's grants count.
NO_SECONDARY_ROLES = "USE SECONDARY ROLES NONE"
# The query that reads what the session runs as and where: its role, database, schema, secondary roles and warehouse.
SESSION_QUERY = (
    "select current_role(), current_database(), current_schema(), current_secondary_roles(), current_warehouse()"
)


def check_session(session: Session) -> dict:
    """Switch the session's secondary roles off, then print and return its role, database, schema and secondary roles.

    Run by ``connect`` and ``job_session``, so these are a job's first log
    lines. It runs ``USE SECONDARY ROLES NONE``, then reads the four, and
    the session's warehouse, in one query (``SESSION_QUERY``). The
    secondary roles are the ``roles`` of the JSON Snowflake's
    ``CURRENT_SECONDARY_ROLES()`` gives, comma-separated, or empty text when
    none is active. Returns a dict of ``role``, ``database``, ``schema``,
    ``secondary_roles`` and ``warehouse``, None when it has none; the
    warehouse is not printed. Raises a ValueError, after the lines are
    printed, when a secondary role is still active, as its grants would add
    to what the session's role may do.
    """
    session.sql(NO_SECONDARY_ROLES).collect()
    role, database, schema, secondary, warehouse = session.sql(SESSION_QUERY).collect()[0]
    found = {
        "role": role,
        "database": database,
        "schema": schema,
        "secondary_roles": json.loads(secondary)["roles"],
        "warehouse": warehouse,
    }
    print(f"Role: {role}")
    print(f"Database: {database}")
    print(f"Schema: {schema}")
    print(f"Secondary roles: {found['secondary_roles'] or 'none'}")
    if found["secondary_roles"]:
        raise ValueError(
            f"A secondary role is still active, {found['secondary_roles']}: "
            f"the session must run as the role {role} alone, and USE SECONDARY ROLES NONE did not switch it off."
        )
    return found


def connect(connection: str | None, database: str, schema: str) -> Session:
    """Return a session from the user's own Snowflake connection file, checked, working in ``database`` and ``schema``.

    The connection is the one named ``connection`` in the connection file
    (``~/.snowflake/connections.toml``), or its default one when None, so
    no account and no credential is ever in a settings file. The session is
    checked first (``check_session``), which prints its role, database,
    schema and secondary roles and raises when a secondary role is still
    active. Then a ValueError is raised when the connection's own database
    is not ``database``, the project's: the connection file and
    ``project.yaml`` must name the same data science database, so a
    ``project.yaml`` pointed at another database stops before anything is
    uploaded. Run on the user's machine.
    """
    if connection is None:
        session = Session.builder.create()
    else:
        session = Session.builder.config("connection_name", connection).create()
    found = check_session(session)
    if found["database"] != database:
        raise ValueError(
            f"The connection's database is {found['database']}, not {database}, the project's database: "
            "the connection file and project.yaml must name the same data science database."
        )
    session.use_schema(schema)
    return session


def current_role_and_warehouse(session: Session) -> tuple[str, str | None]:
    """Return the session's role and warehouse, as the session check reads them, in one statement (``SESSION_QUERY``).

    The submit command passes the role to the job; it and the check_grants
    command pass both to the grant check. The warehouse is the one a pull's
    SQL runs on, or None when the session has none.
    """
    row = session.sql(SESSION_QUERY).collect()[0]
    return row[0], row[4]


def role_grants(session: Session, role: str) -> list[dict]:
    """Return the grants of the role ``role``, each a row of ``SHOW GRANTS TO ROLE`` as a dict of its columns.

    The role is the session's own, as the caller read it
    (``current_role_and_warehouse``), named as a quoted identifier: in
    double quotes, each double quote in it doubled. It sends one statement,
    the ``SHOW``, which reads. Each dict has Snowflake's columns, such as
    ``privilege``, ``granted_on`` and ``name``, which the grant check reads
    (``job_rules.grant_lines``). The check_grants command calls it, and so
    does the submit command, before every job. Not yet proven in the
    account: the shape of a row for a compute pool, a Snowflake experiment
    and a model.
    """
    quoted = '"' + role.replace('"', '""') + '"'
    rows = session.sql(f"SHOW GRANTS TO ROLE {quoted}").collect()
    return [row.as_dict() for row in rows]


def job_session(database: str, schema: str, role: str) -> Session:
    """Return the session a job runs with, checked: its role ``role``, its database ``database``, its schema ``schema``.

    The session is used as Snowflake starts it, in the database and schema
    the job was submitted to, never moved. It is checked first
    (``check_session``), which prints the job's first log lines and raises
    when a secondary role is still active. Then a ValueError naming the
    first that differs is raised when its role is not ``role``, the one the
    submit command found, or its database or schema is not the project's.
    Run inside a job.
    """
    session = Session.builder.getOrCreate()
    found = check_session(session)
    if found["role"] != role:
        raise ValueError(f"The job's role is {found['role']}, not {role}, the role the submit command found.")
    if found["database"] != database:
        raise ValueError(f"The job's database is {found['database']}, not {database}, the project's.")
    if found["schema"] != schema:
        raise ValueError(f"The job's schema is {found['schema']}, not {schema}, the project's.")
    return session


def read_table(session: Session, database: str, schema: str, name: str) -> pd.DataFrame:
    """Read the table ``name``, in the database ``database`` and schema ``schema``, into a pandas DataFrame; return it.

    The table is named in full, so the read never relies on the session's
    current database or schema.
    """
    return session.table([database, schema, name]).to_pandas()


def run_sql(session: Session, sql: str) -> pd.DataFrame:
    """Run the query ``sql``, one select statement that names each table in full, and return its rows."""
    return session.sql(sql).to_pandas()


def write_table(
    session: Session,
    df: pd.DataFrame,
    database: str,
    schema: str,
    name: str,
    stamp: dict,
    overwrite: bool,
    table_type: str,
) -> None:
    """Write ``df`` as the table ``name``, in the database ``database`` and schema ``schema``, of the type
    ``table_type``, and set its table stamp unless it is temporary.

    Whether the table may be written is decided first, here, so no caller
    can forget it (``table_write_decision``): a table that exists is replaced
    only when its table stamp names the same project, stage and settings
    file as ``stamp`` (``table_stamp``) and ``overwrite`` is true; any
    other raises a ValueError, one line naming the table and the reason,
    and the table is left as it was; a temporary table is refused when any
    table of its name exists. The database and schema are passed
    with the write, so it never relies on the session's current ones.
    ``table_type`` is passed to ``write_pandas``: ``transient`` for a kept
    table, under ``keep_rows: tables``, or ``temporary`` under
    ``temporary_tables``, a table Snowflake removes when the job's session
    ends (``table_type_for`` of the job rules). Not yet proven in the account.
    Written as the proving job's fact 2 wrote its table, so the column
    names keep their case and a date column stays a date. Then ``stamp``,
    with the time written, is set as the table's comment in a second
    statement (``set_table_stamp``), as ``write_pandas`` takes no comment.
    A temporary table gets no table stamp, as it is never listed nor
    replaced.
    """
    decision = table_write_decision(session, database, schema, name, stamp, overwrite, table_type)
    session.write_pandas(
        df,
        name,
        database=database,
        schema=schema,
        auto_create_table=True,
        overwrite=decision == "replace",
        table_type=table_type,
        use_logical_type=True,
    )
    if table_type != "temporary":
        set_table_stamp(session, database, schema, name, stamp_text(stamp, datetime.now(UTC)))


def table_write_decision(
    session: Session, database: str, schema: str, name: str, stamp: dict, overwrite: bool, table_type: str
) -> str:
    """Return the decision for writing the table ``name`` with the table stamp ``stamp``, of the type ``table_type``:
    ``write`` or ``replace``, or raise.

    Whether the table exists (``table_exists``) and its table stamp
    (``read_table_stamp``) are read, and the job rules decide
    (``write_decision``): a ValueError, one line naming the table and the
    reason, when it may not. ``write_table`` calls it; the pull and the
    features stage call it before they read, so they stop early; and the
    submit command calls it before its approval prompt.
    """
    exists = table_exists(session, database, schema, name)
    existing_stamp = read_table_stamp(session, database, schema, name) if exists else None
    return write_decision(name, exists, existing_stamp, stamp, overwrite, table_type)


def read_table_stamp(session: Session, database: str, schema: str, name: str) -> dict | None:
    """Return the table stamp of the table ``name``, in ``database`` and ``schema``, or None when it has none.

    The stamp is the table's comment, read from ``database``'s own
    ``information_schema.tables`` with the schema and the name bound as
    parameters, as ``table_exists`` counts it, and read as a stamp
    (``read_stamp``): a dict of its project, stage, settings file, git
    commit and the time written, as ``2026-12-18T14:05:09+00:00``. A table
    with no comment, or a comment that is not a stamp, and a table that does
    not exist, give None. Not yet proven in the account.
    """
    query = f"select comment from {database}.information_schema.tables where table_schema = ? and table_name = ?"
    rows = session.sql(query, params=[schema, name]).collect()
    return read_stamp(rows[0][0]) if rows else None


def set_table_stamp(session: Session, database: str, schema: str, name: str, text: str) -> None:
    """Set ``text``, a table stamp as ``stamp_text`` writes it, as the comment of the table ``name``.

    A comment cannot be bound as a parameter, so the text is written into
    the statement as quoted text, each quote doubled and each backslash
    doubled, and the table is named in full: the database, schema and name
    are plain names, as the settings checks hold them. Not yet proven in
    the account: that the role may set a comment on a table it wrote.
    """
    quoted = text.replace("\\", "\\\\").replace("'", "''")
    session.sql(f"ALTER TABLE {database}.{schema}.{name} SET COMMENT = '{quoted}'").collect()


def table_exists(session: Session, database: str, schema: str, name: str) -> bool:
    """Return whether the table ``name`` exists in the database ``database`` and schema ``schema``.

    The count is of ``database``'s own ``information_schema.tables``, with
    the schema and the name bound as parameters; a database cannot be
    bound, so it is written into the query, and must be a plain name, as
    the project settings' ``database`` is. The names are matched exactly,
    as ``write_table`` writes them: a name in capitals, such as
    ``CUSTOMER_CHURN``, is the table Snowflake shows.
    """
    query = f"select count(*) from {database}.information_schema.tables where table_schema = ? and table_name = ?"
    return session.sql(query, params=[schema, name]).collect()[0][0] > 0


def table_row_count(session: Session, database: str, schema: str, name: str) -> int:
    """Return the rows of the table ``name``, in the database ``database`` and schema ``schema``, which must exist.

    The count is the ``row_count`` of ``database``'s own
    ``information_schema.tables``, which Snowflake keeps, so no row of the
    table is read; the schema and the name are bound as parameters, as
    ``table_exists`` binds them. The submit command's approval prompt
    gives it for a table a job would replace. Not yet proven in the account.
    """
    query = f"select row_count from {database}.information_schema.tables where table_schema = ? and table_name = ?"
    return session.sql(query, params=[schema, name]).collect()[0][0]


def read_schema_tables(session: Session, database: str, schema: str) -> pd.DataFrame:
    """Return every table of the schema ``schema``, in the database ``database``: a row per table, with its
    ``table_name``, ``comment``, ``created`` and ``row_count``.

    One query of ``database``'s own ``information_schema.tables``, with the
    schema bound as a parameter, as ``table_exists`` counts a table; only its
    base tables, the type a transient table is too, so no view. No row of a
    table is read. The list_tables command calls it. Not yet proven in the
    account.
    """
    query = (
        f"select table_name, comment, created, row_count from {database}.information_schema.tables "
        "where table_schema = ? and table_type = 'BASE TABLE'"
    )
    rows = session.sql(query, params=[schema]).collect()
    return pd.DataFrame([tuple(row) for row in rows], columns=["table_name", "comment", "created", "row_count"])


def show_run_settings(session: Session, database: str, schema: str, snowflake_experiment: str) -> pd.DataFrame:
    """Return the settings logged to each run of the Snowflake experiment ``snowflake_experiment``, as
    ``read_run_settings`` does, creating nothing.

    A row per run that logged a setting: its ``run_name``, then one column
    per setting by its dotted name, each as text. ``read_run_settings``
    creates the Snowflake experiment when it is missing; this sends only
    ``SHOW`` statements, for the list_tables command, which changes nothing:
    ``SHOW EXPERIMENTS`` first, and a Snowflake experiment that does not
    exist gives no run; then ``SHOW RUN PARAMETERS``, as snowflake-ml-python
    reads them, whose rows give each setting's run, name and value. Not yet
    proven in the account.
    """
    experiments = session.sql(f"SHOW EXPERIMENTS LIKE '{snowflake_experiment}' IN SCHEMA {database}.{schema}").collect()
    if not any(row["name"] == snowflake_experiment for row in experiments):
        return pd.DataFrame(columns=["run_name"], dtype=object)
    query = f"SHOW RUN PARAMETERS IN EXPERIMENT {database}.{schema}.{snowflake_experiment}"
    rows = [(row["run_name"], row["name"], row["value"]) for row in session.sql(query).collect()]
    if not rows:
        return pd.DataFrame(columns=["run_name"], dtype=object)
    # A setting a run gives twice keeps its last value, as snowflake-ml-python keeps it.
    settings = pd.DataFrame(rows, columns=["run_name", "name", "value"]).drop_duplicates(
        ["run_name", "name"], keep="last"
    )
    table = settings.pivot(index="run_name", columns="name", values="value").reset_index()
    table.columns.name = None
    return table


def experiment_tracking(session: Session, snowflake_experiment: str) -> ExperimentTracking:
    """Return Snowflake's experiment tracking, working in the Snowflake experiment ``snowflake_experiment``.

    The Snowflake experiment is created when it is missing, with no run.
    """
    tracking = ExperimentTracking(session)
    tracking.set_experiment(snowflake_experiment)
    return tracking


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

    The run then ends as finished, or with ``failed`` as failed. A log call
    that raises ends the run as failed before its error is raised again:
    the tracking holds one active run for the whole job, so a run left
    running would stop every later run of a batch job at its start.
    """
    tracking = experiment_tracking(session, snowflake_experiment)
    tracking.start_run(run_name)
    try:
        log_to_run(tracking, record_folder, settings, metrics)
    except Exception:
        tracking.end_run(status=FAILED_STATUS)
        raise
    if failed:
        tracking.end_run(status=FAILED_STATUS)
    else:
        tracking.end_run()
    status = "failed" if failed else "finished"
    print(f"Logged the record to the run {run_name} of the Snowflake experiment {snowflake_experiment}, {status}.")


def log_to_run(
    tracking: ExperimentTracking, record_folder: str | Path, settings: dict | None, metrics: pd.DataFrame | None
) -> None:
    """Log the settings, unless None, the metrics, unless None, and the files of ``record_folder`` to the active run.

    As ``log_record`` says: the settings flattened, with their hash; the
    metrics of all the rows of each row set; the files under ``record``.
    """
    if settings is not None:
        tracking.log_params(flatten_settings(settings) | {SETTINGS_HASH_NAME: settings_hash(settings)})
    if metrics is not None:
        tracking.log_metrics(all_rows_metrics(metrics))
    tracking.log_artifact(str(record_folder), artifact_path=RECORD_ARTIFACT_PATH)


def read_run_statuses(session: Session, snowflake_experiment: str) -> pd.DataFrame:
    """Return each run of the Snowflake experiment ``snowflake_experiment``: its ``run_name`` and ``status``.

    The status is as Snowflake writes it: ``RUNNING``, ``FINISHED`` or
    ``FAILED``, among others. snowflake-ml-python has no public call for a
    run's status, so it is read from ``SHOW RUNS``, as the library reads it.
    ``SHOW RUNS`` fails on a Snowflake experiment that does not exist, so
    the Snowflake experiment is created first when it is missing
    (``experiment_tracking``), and a new one gives no run. Both columns are
    text, with no run too.
    """
    experiment_tracking(session, snowflake_experiment)
    rows = session.sql(f"SHOW RUNS IN EXPERIMENT {snowflake_experiment}").collect()
    return pd.DataFrame(
        {
            "run_name": [row["name"] for row in rows],
            "status": [json.loads(row["metadata"])["status"] for row in rows],
        },
        columns=["run_name", "status"],
        dtype=object,
    )


def read_run_settings(session: Session, snowflake_experiment: str) -> pd.DataFrame:
    """Return the settings logged to each run of the Snowflake experiment ``snowflake_experiment``.

    A row per run: its ``run_name``, then one column per setting by its
    dotted name, as ``log_record`` logged them, each read back as text. A
    setting a run did not log is missing. The Snowflake experiment is
    created when it is missing, with no run.
    """
    return experiment_tracking(session, snowflake_experiment).list_params().to_pandas()


def read_run_metrics(session: Session, snowflake_experiment: str) -> pd.DataFrame:
    """Return the metrics logged to each run of the Snowflake experiment ``snowflake_experiment``.

    A row per run: its ``run_name``, then one column per metric, named by
    metric and row set as ``log_record`` logged them, such as
    ``auc_validation``. A metric a run did not log, as a failed run logs
    none, is missing. The Snowflake experiment is created when it is
    missing, with no run.
    """
    return experiment_tracking(session, snowflake_experiment).list_metrics().to_pandas()


def read_comparison_table(session: Session, snowflake_experiment: str, main_metric: str | None = None) -> pd.DataFrame:
    """Read every run of the Snowflake experiment ``snowflake_experiment`` and return the comparison table.

    One row per run, best first by the main metric on the test rows,
    as ``comparison_table`` builds it from the runs' statuses, settings and
    metrics; ``main_metric`` is passed to it. Call it from a notebook on the
    owner's machine, with a session from ``connect``.
    """
    runs = read_run_statuses(session, snowflake_experiment)
    settings = read_run_settings(session, snowflake_experiment)
    metrics = read_run_metrics(session, snowflake_experiment)
    return comparison_table(runs, settings, metrics, main_metric)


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

    Each trial runs in a Ray worker process, which cannot import the
    toolkit: a job imports it from a zip file, in the job's own process
    only. So the toolkit's code is pickled whole into each trial
    (``pickle_toolkit_by_value``), not named for the worker to import.
    """
    # Snowflake's tuner ships only in the runtime image, not in snowflake-ml-python, so it is imported here.
    from snowflake.ml.modeling import tune

    pickle_toolkit_by_value()

    def train_func() -> None:
        context = tune.get_tuner_context()
        trial = tuner_trial(context.get_hyper_params(), ranges)
        context.report(metrics={TUNER_SCORE: float(score(trial))}, model=trial)

    # Each trial fits in its own process, not through a distributed Snowflake trainer, so uses_snowflake_trainer is
    # False, as in the proving job.
    config = tune.TunerConfig(
        metric=TUNER_SCORE,
        mode="max" if higher_is_better else "min",
        search_alg=tuner_search_algorithm(search, seed),
        num_trials=trials,
        uses_snowflake_trainer=False,
    )
    results = tune.Tuner(train_func, tuner_sampled_space(ranges, search), config).run()
    return tuner_outputs(results.results, ranges, higher_is_better)


def pickle_toolkit_by_value() -> None:
    """Make Ray pickle the toolkit's functions whole, with their code, rather than by the name of their module.

    Ray pickles each trial's function to run it in a worker process. A
    function pickled by name is imported again in the worker, and a worker
    cannot import the toolkit, so every trial would fail with
    ``No module named 'at_ds_toolkit'``. Pickled whole, it needs no import.
    Nothing in the toolkit imports the toolkit inside a function, which
    would still fail in the worker. Run inside a job.
    """
    # Ray ships only in the runtime image, not in snowflake-ml-python, so it is imported here.
    from ray import cloudpickle

    cloudpickle.register_pickle_by_value(at_ds_toolkit)


def tuner_sampled_space(ranges: dict, search: str) -> dict:
    """Return the search space Snowflake's tuner draws from: each range as ``tune.randint`` or ``tune.uniform``.

    Which one each range takes, and with what values, comes from
    ``tuner_search_space``. Run inside a job.
    """
    # Snowflake's tuner ships only in the runtime image, not in snowflake-ml-python, so it is imported here.
    from snowflake.ml.modeling import tune

    search_space = {}
    for name, (sampling, low, high) in tuner_search_space(ranges, search).items():
        if sampling == "randint":
            search_space[name] = tune.randint(low, high)
        else:
            search_space[name] = tune.uniform(low, high)
    return search_space


def tuner_search_algorithm(search: str, seed: int):
    """Return the search Snowflake's tuner runs: for ``search`` ``random``, its random search, else its Bayesian search.

    The random search is seeded with ``seed``; the Bayesian search takes no
    seed. Run inside a job.
    """
    # Snowflake's tuner ships only in the runtime image, not in snowflake-ml-python, so it is imported here.
    from snowflake.ml.modeling.tune.search import BayesOpt, RandomSearch

    if search == "random":
        return RandomSearch(random_state=seed)
    return BayesOpt()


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


def download_run_file(
    session: Session, snowflake_experiment: str, run_name: str, file_name: str, folder: str | Path
) -> Path:
    """Download the record's file ``file_name`` logged to the run ``run_name`` into ``folder``, and return its path.

    The file is the one logged under ``record``, as in ``record/model.pkl``,
    downloaded as the proving job's fact 4 downloaded a file back. A file
    the run does not hold raises a FileNotFoundError naming it.
    """
    tracking = experiment_tracking(session, snowflake_experiment)
    tracking.download_artifacts(run_name, artifact_path=f"{RECORD_ARTIFACT_PATH}/{file_name}", target_path=str(folder))
    found = sorted(Path(folder).rglob(file_name))
    if not found:
        raise FileNotFoundError(f"The run {run_name} holds no file {RECORD_ARTIFACT_PATH}/{file_name}.")
    print(f"Read {RECORD_ARTIFACT_PATH}/{file_name} back from the run {run_name}.")
    return found[0]


def function_signatures(inputs: list[tuple[str, str]]) -> dict[str, ModelSignature]:
    """Return a dict of a snowflake-ml-python ``ModelSignature`` for each function a model is registered with, by the
    function's name, ``predict`` and ``predict_proba``.

    ``inputs`` is each feature's name with its type, such as
    ``("tenure_months", "int64")``, as the register stage builds it
    (``register.signature_inputs``); each type is the name of a
    snowflake-ml-python ``DataType``, in lower case. The outputs are those
    snowflake-ml-python infers from a classifier's predictions: the class
    for ``predict``, and the chance of each of the two classes, decimals,
    for ``predict_proba``. The class is always an INT64, 0 or 1: the
    target check lets a target hold only 0/1 or True/False
    (``checks.check_table``), and the experiment fits the model
    on the target as 0/1 integers.
    """
    features = [FeatureSpec(name=name, dtype=DataType[dtype.upper()]) for name, dtype in inputs]
    chances = [FeatureSpec(name=f"output_feature_{index}", dtype=DataType.DOUBLE) for index in range(2)]
    classes = [FeatureSpec(name="output_feature_0", dtype=DataType.INT64)]
    return {
        "predict": ModelSignature(inputs=features, outputs=classes),
        "predict_proba": ModelSignature(inputs=features, outputs=chances),
    }


def register_model(
    session: Session,
    model,
    model_name: str,
    version_name: str,
    inputs: list[tuple[str, str]],
    files: list[str | Path],
    code_folder: str | Path,
    comment: str,
) -> None:
    """Register ``model`` in the Snowflake Model Registry as the version ``version_name`` of the model ``model_name``.

    The Model Registry is the one in the session's database and schema.
    ``inputs``, each feature's name with its type, tells it the columns
    the model takes (``function_signatures``); it is given no row, so the
    registered model holds none (ADR 0009). Each of ``files``, such as the
    learned treatment values (``treatment.json``), is saved with the model
    under ``record``, and ``code_folder``, the pipeline's code, is saved
    with it as code. The proving job did not prove this call.
    """
    registry = Registry(session)
    registry.log_model(
        model,
        model_name=model_name,
        version_name=version_name,
        comment=comment,
        signatures=function_signatures(inputs),
        user_files={RECORD_ARTIFACT_PATH: [str(file) for file in files]},
        code_paths=[str(code_folder)],
    )
    print(f"Registered the model as version {version_name} of {model_name} in the Snowflake Model Registry.")
