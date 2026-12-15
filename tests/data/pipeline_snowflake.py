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
- ``end_run`` with no status ends the run ``FINISHED``.
"""

import json
from types import SimpleNamespace

import pandas as pd

# The start of the query that reads a Snowflake experiment's runs and their statuses.
SHOW_RUNS = "SHOW RUNS IN EXPERIMENT "


class StandInSession:
    """A stand-in session that keeps the Snowflake experiments and their runs.

    ``runs`` maps each Snowflake experiment that exists to its runs, each
    run's name to its status, such as ``FINISHED``. ``active`` is the
    Snowflake experiment and the name of the active run, or None.
    ``raise_in`` names a log call of the tracking, such as
    ``"log_metrics"``, that raises the first time it is called, or None.
    """

    def __init__(self, raise_in: str | None = None):
        self.runs = {}
        self.active = None
        self.raise_in = raise_in

    def sql(self, query: str):
        """Run ``SHOW RUNS IN EXPERIMENT``: each run's ``name`` and its ``metadata``, the status as JSON."""
        experiment = query.removeprefix(SHOW_RUNS)
        if experiment not in self.runs:
            raise RuntimeError(f"SQL compilation error: Experiment '{experiment}' does not exist or not authorized.")
        runs = self.runs[experiment]
        rows = [{"name": name, "metadata": json.dumps({"status": status})} for name, status in runs.items()]
        return SimpleNamespace(collect=lambda: rows)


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
        """Each run's ``run_name``, with no setting logged."""
        return self._runs_table()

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
