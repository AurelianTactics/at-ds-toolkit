"""Stand-ins for a Snowpark session and snowflake-ml-python's ExperimentTracking, for tests with no connection.

A test puts ``StandInTracking`` in place of ``ExperimentTracking`` in the
Snowflake module (``monkeypatch.setattr(snowflake, "ExperimentTracking",
StandInTracking)``) and hands the Snowflake module's own functions a
``StandInSession``, so they run as written, with no connection. The
stand-ins behave as snowflake-ml-python 2.10.0's source and Snowflake do in
what these tests check:

- the tracking holds one active run for the whole job, kept here on the
  session: ``start_run`` while a run is active raises, as the real one does
  ("A run is already active");
- ``set_experiment`` creates the Snowflake experiment when it is missing;
- ``SHOW RUNS IN EXPERIMENT`` on a Snowflake experiment that does not exist
  raises, as Snowflake does;
- ``end_run`` with no status ends the run ``FINISHED``;
- ``USE SECONDARY ROLES NONE`` switches the secondary roles off, unless
  the session is made to keep them, and the session query reads the role,
  database, schema and secondary roles, the last as Snowflake's
  ``CURRENT_SECONDARY_ROLES()`` gives them, as JSON (not yet proven in the
  account, docs/pipeline/jobs.md);
- a table is kept by its database, schema and name: ``write_pandas`` and
  ``table`` with no database or schema work in the session's own;
- ``write_pandas`` with ``overwrite`` makes the table anew, with no
  comment and with the ``table_type`` it is given, such as ``transient``
  or ``temporary``, and without it adds its rows to a table that exists;
- ``ALTER TABLE ... SET COMMENT = '...'`` sets a table's comment, its text
  written with two quotes for a quote and two backslashes for a backslash,
  and the query of ``information_schema.tables`` for a table's comment
  reads it back, with no row for a table that does not exist (not yet
  proven in the account, docs/pipeline/jobs.md);
- the query of ``information_schema.tables`` for a table's ``row_count``
  gives its rows, with no row for a table that does not exist (not yet
  proven in the account);
- the query of ``information_schema.tables`` for every table of a schema
  gives each one's name, comment, creation time (``CREATED`` for every
  table) and rows; ``SHOW EXPERIMENTS LIKE`` gives each Snowflake experiment
  of that name that exists, and ``SHOW RUN PARAMETERS IN EXPERIMENT`` each
  setting of each run, as its ``run_name``, ``name`` and ``value``, and
  fails on one that does not exist (not yet proven in the account);
- ``SHOW GRANTS TO ROLE`` on the session's role gives its grants, each a
  row as Snowpark gives it, read with ``as_dict()``, and the query of
  ``current_warehouse()`` gives the session's warehouse, or None when it
  has none (not yet proven in the account).

Every statement sent with ``sql``, and each ``use schema``, is kept in
``statements``, in order.
"""

import json
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
from snowflake.snowpark import Row

# The start of the query that reads a Snowflake experiment's runs and their statuses.
SHOW_RUNS = "SHOW RUNS IN EXPERIMENT "
# The statement that switches the session's secondary roles off.
NO_SECONDARY_ROLES = "USE SECONDARY ROLES NONE"
# What marks the query that reads the session's role, database, schema and secondary roles.
SESSION_QUERY_MARK = "current_secondary_roles()"
# The database a count of information_schema.tables is in, as in AT_DS_TOOLKIT.information_schema.tables.
TABLES_COUNT = re.compile(r"from (\w+)\.information_schema\.tables", re.IGNORECASE)
# The statement that sets a table's comment: its database, schema and name, and the comment's text as written in SQL.
SET_COMMENT = re.compile(r"ALTER TABLE (\w+)\.(\w+)\.(\w+) SET COMMENT = '(.*)'", re.DOTALL)
# The start of the query that reads a table's comment from its database's information_schema.tables.
COMMENT_QUERY = "select comment from "
# The start of the query that reads a table's rows from its database's information_schema.tables.
ROW_COUNT_QUERY = "select row_count from "
# The start of the query that reads every table of a schema from its database's information_schema.tables.
SCHEMA_TABLES_QUERY = "select table_name, comment, created, row_count from "
# The time every table of the stand-in session was created, as the query of a schema's tables gives it.
CREATED = datetime(2026, 12, 1, 9, 30, 0, tzinfo=UTC)
# The statement that shows the Snowflake experiments of a name in a schema, and the one that shows the settings of the
# runs of a Snowflake experiment named in full.
SHOW_EXPERIMENTS = re.compile(r"SHOW EXPERIMENTS LIKE '(\w+)' IN SCHEMA (\w+)\.(\w+)")
SHOW_RUN_PARAMETERS = re.compile(r"SHOW RUN PARAMETERS IN EXPERIMENT (\w+)\.(\w+)\.(\w+)")
# The statement that shows the grants of a role, and the query that reads the session's warehouse.
SHOW_GRANTS = re.compile(r"SHOW GRANTS TO ROLE (\w+)")
WAREHOUSE_QUERY = "select current_warehouse()"


class StandInSession:
    """A stand-in session that keeps its role, database and schema, its tables, and the Snowflake experiments.

    ``role``, ``database`` and ``schema`` are the session's own.
    ``secondary_roles`` is the secondary roles active, comma-separated, or
    empty text for none: a user's are active until switched off, so the
    default has one. With ``keeps_secondary_roles``, ``USE SECONDARY ROLES
    NONE`` leaves them active. ``tables`` maps each table's database,
    schema and name to its rows, ``comments`` maps it to its comment,
    or None when it has none, and ``table_types`` to the ``table_type``
    ``write_pandas`` made it with, empty text for a permanent table. ``runs`` maps each Snowflake experiment
    that exists to its runs, each run's name to its status, such as
    ``FINISHED``. ``params`` maps a Snowflake experiment to the settings
    of its runs, each run's name to its settings by dotted name, as a test
    gives them; ``log_params`` keeps none. ``active`` is the Snowflake experiment and the name of
    the active run, or None. ``raise_in`` names a log call of the tracking,
    such as ``"log_metrics"``, that raises the first time it is called, or
    None. ``grants`` is the rows of ``SHOW GRANTS TO ROLE`` for the
    session's role, each a dict of its columns, and ``warehouse`` the
    session's warehouse, or None for none.
    """

    def __init__(
        self,
        raise_in: str | None = None,
        role: str = "AT_DS_TOOLKIT_ROLE",
        database: str = "AT_DS_TOOLKIT",
        schema: str = "PIPELINE",
        secondary_roles: str = "ANALYST",
        keeps_secondary_roles: bool = False,
        grants: list[dict] | None = None,
        warehouse: str | None = "AT_DS_TOOLKIT_WH",
    ):
        self.role = role
        self.database = database
        self.schema = schema
        self.secondary_roles = secondary_roles
        self.keeps_secondary_roles = keeps_secondary_roles
        self.statements = []
        self.tables = {}
        self.comments = {}
        self.table_types = {}
        self.runs = {}
        self.params = {}
        self.active = None
        self.raise_in = raise_in
        self.grants = grants or []
        self.warehouse = warehouse

    def sql(self, query: str, params: list | None = None):
        """Keep the statement, and run it: switch secondary roles off, read the session, set or read a table's comment,
        read a table's rows, count a table, show runs, show the role's grants or read the warehouse."""
        self.statements.append(query)
        if query == NO_SECONDARY_ROLES:
            if not self.keeps_secondary_roles:
                self.secondary_roles = ""
            rows = []
        elif SESSION_QUERY_MARK in query:
            secondary = json.dumps({"roles": self.secondary_roles, "value": ""})
            rows = [(self.role, self.database, self.schema, secondary)]
        elif SET_COMMENT.fullmatch(query):
            database, schema, name, text = SET_COMMENT.fullmatch(query).groups()
            if (database, schema, name) not in self.tables:
                raise RuntimeError(f"SQL compilation error: Table '{database}.{schema}.{name}' does not exist.")
            self.comments[(database, schema, name)] = text.replace("''", "'").replace("\\\\", "\\")
            rows = []
        elif query.startswith(COMMENT_QUERY):
            key = (TABLES_COUNT.search(query).group(1), *params)
            rows = [(self.comments.get(key),)] if key in self.tables else []
        elif query.startswith(ROW_COUNT_QUERY):
            key = (TABLES_COUNT.search(query).group(1), *params)
            rows = [(len(self.tables[key]),)] if key in self.tables else []
        elif query.startswith(SCHEMA_TABLES_QUERY):
            schema_key = (TABLES_COUNT.search(query).group(1), *params)
            in_schema = [key for key in self.tables if key[:2] == schema_key]
            rows = [(key[2], self.comments.get(key), CREATED, len(self.tables[key])) for key in in_schema]
        elif SHOW_GRANTS.fullmatch(query):
            role = SHOW_GRANTS.fullmatch(query).group(1)
            if role != self.role:
                raise RuntimeError(f"SQL compilation error: Role '{role}' does not exist or not authorized.")
            rows = [Row(**row) for row in self.grants]
        elif query == WAREHOUSE_QUERY:
            rows = [(self.warehouse,)]
        elif SHOW_EXPERIMENTS.fullmatch(query):
            name = SHOW_EXPERIMENTS.fullmatch(query).group(1)
            rows = [{"name": name}] if name in self.runs else []
        elif SHOW_RUN_PARAMETERS.fullmatch(query):
            experiment = SHOW_RUN_PARAMETERS.fullmatch(query).group(3)
            if experiment not in self.runs:
                raise RuntimeError(
                    f"SQL compilation error: Experiment '{experiment}' does not exist or not authorized."
                )
            params_of = self.params.get(experiment, {})
            rows = [
                {"run_name": run, "name": name, "value": value}
                for run, settings in params_of.items()
                for name, value in settings.items()
            ]
        elif TABLES_COUNT.search(query):
            schema, name = params
            rows = [(int((TABLES_COUNT.search(query).group(1), schema, name) in self.tables),)]
        else:
            rows = self._show_runs(query)
        return SimpleNamespace(collect=lambda: rows)

    def _show_runs(self, query: str) -> list[dict]:
        """Run ``SHOW RUNS IN EXPERIMENT``: each run's ``name`` and its ``metadata``, the status as JSON."""
        experiment = query.removeprefix(SHOW_RUNS)
        if experiment not in self.runs:
            raise RuntimeError(f"SQL compilation error: Experiment '{experiment}' does not exist or not authorized.")
        runs = self.runs[experiment]
        return [{"name": name, "metadata": json.dumps({"status": status})} for name, status in runs.items()]

    def use_schema(self, schema: str) -> None:
        """Keep ``use schema``, and work in the schema ``schema`` of the session's database."""
        self.statements.append(f"use schema {schema}")
        self.schema = schema

    def write_pandas(
        self,
        df,
        table_name: str,
        *,
        database: str | None = None,
        schema: str | None = None,
        overwrite: bool = False,
        table_type: str = "",
        **options,
    ):
        """Keep ``df`` as the table ``table_name``, in ``database`` and ``schema``, or the session's own when None.

        With ``overwrite``, or when the table does not exist, the table is
        made anew, with no comment and of the type ``table_type``; otherwise
        the rows are added to it.
        """
        key = (database or self.database, schema or self.schema, table_name)
        if overwrite or key not in self.tables:
            self.tables[key] = df.copy()
            self.comments[key] = None
            self.table_types[key] = table_type
        else:
            self.tables[key] = pd.concat([self.tables[key], df], ignore_index=True)

    def table(self, name):
        """The table ``name``, given as its database, schema and name, or as its name in the session's schema."""
        key = tuple(name) if isinstance(name, list | tuple) else (self.database, self.schema, name)
        if key not in self.tables:
            raise RuntimeError(f"SQL compilation error: Object '{'.'.join(key)}' does not exist or not authorized.")
        df = self.tables[key]
        return SimpleNamespace(to_pandas=lambda: df.copy())


class StandInTracking:
    """A stand-in for ExperimentTracking, made from a ``StandInSession`` as the real one is made from a session."""

    def __init__(self, session: StandInSession):
        self.session = session
        self.experiment = None

    def set_experiment(self, name: str) -> None:
        """Work in the Snowflake experiment ``name``, created when it is missing."""
        self.session.runs.setdefault(name, {})
        self.experiment = name

    def start_run(self, run_name: str) -> None:
        """Start the run ``run_name``, RUNNING; raise when a run is already active."""
        if self.session.active is not None:
            raise RuntimeError("A run is already active. Please end the current run before starting a new one.")
        self.session.active = (self.experiment, run_name)
        self.session.runs[self.experiment][run_name] = "RUNNING"

    def end_run(self, status: str | None = None) -> None:
        """End the active run with ``status``, or ``FINISHED`` when None."""
        experiment, run_name = self.session.active
        self.session.runs[experiment][run_name] = status or "FINISHED"
        self.session.active = None

    def log_params(self, params: dict) -> None:
        """Log nothing, but raise when the session says so."""
        self._raise_if_asked("log_params")

    def log_metrics(self, metrics: dict) -> None:
        """Log nothing, but raise when the session says so."""
        self._raise_if_asked("log_metrics")

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        """Log nothing, but raise when the session says so."""
        self._raise_if_asked("log_artifact")

    def list_params(self):
        """Each run's ``run_name``, then its settings the session's ``params`` gives, by dotted name, as text."""
        params = self.session.params.get(self.experiment, {})
        rows = [{"run_name": run} | params.get(run, {}) for run in self.session.runs[self.experiment]]
        table = pd.DataFrame(rows, columns=["run_name"]) if not rows else pd.DataFrame(rows).astype(object)
        return SimpleNamespace(to_pandas=lambda: table)

    def list_metrics(self):
        """Each run's ``run_name``, with no metric logged."""
        return self._runs_table()

    def _runs_table(self):
        """A table with each run's ``run_name``, read with ``to_pandas()`` as the real one's is."""
        table = pd.DataFrame({"run_name": list(self.session.runs[self.experiment])}, dtype=object)
        return SimpleNamespace(to_pandas=lambda: table)

    def _raise_if_asked(self, call: str) -> None:
        """Raise a RuntimeError the first time ``call`` is the log call the session names."""
        if self.session.raise_in == call:
            self.session.raise_in = None
            raise RuntimeError(f"{call} failed.")


def stand_in_session_class(session: StandInSession):
    """A stand-in for Snowpark's ``Session`` class, whose builder hands out ``session``.

    A test puts it in place of ``Session`` in the Snowflake module
    (``monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))``),
    so ``connect`` and ``job_session`` run as written. The builder's
    ``config`` is kept in ``session.config``.
    """
    session.config = {}

    class Builder:
        def config(self, key: str, value: str):
            session.config[key] = value
            return self

        def create(self):
            return session

        def getOrCreate(self):
            return session

    return SimpleNamespace(builder=Builder())
