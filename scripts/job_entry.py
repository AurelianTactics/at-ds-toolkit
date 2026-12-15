"""The job entry: the one script a job of the training pipeline runs, inside a Snowflake ML Job.

The owner never runs it by hand: the submit command, scripts/submit_job.py,
copies it into the job's directory beside the project folder, as
``project/``, and submits that directory with the toolkit as an import. The
steps are in docs/pipeline/jobs.md.

    python job_entry.py experiment experiments/base.yaml [--git-commit SHA]

It takes the stage to run and the path of a settings file, relative to the
project folder. It reads the project settings (``project.yaml``) for the
database, schema and Snowflake experiment, calls the Snowflake module to
read and to log, and calls the stage function between. A job has no git
repository, so the git commit is passed in by the submit command.

So far it runs one stage, the experiment.
"""

import argparse
import tempfile
import traceback
from datetime import UTC, datetime
from pathlib import Path

from at_ds_toolkit.pipeline import check_experiment_settings, resolve_experiment_settings, run_experiment, snowflake
from at_ds_toolkit.pipeline.record import log_line, run_name, write_traceback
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
    return parser.parse_args(argv)


def run_experiment_job(
    session,
    project: dict,
    project_folder: str | Path,
    settings_path: str,
    git_commit: str | None,
    record_folder: str | Path,
) -> str:
    """Run the experiment of one settings file, log its record to a run, and return the run's name.

    ``project`` is the project settings, and ``settings_path`` the
    experiment settings file's path in ``project_folder``. The run is named
    by the settings file and the start time (``run_name``). The settings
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
    started = datetime.now(UTC)
    name = run_name(settings_path, started)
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


def main(argv: list[str] | None = None) -> None:
    """Run the stage the command line names on the settings file it names, in the project beside this script."""
    arguments = parse_arguments(argv)
    project_folder = Path(__file__).parent / PROJECT_DIR
    project = read_project_settings(project_folder)
    session = snowflake.job_session(project["database"], project["schema"])
    if arguments.stage == "experiment":
        record_folder = tempfile.mkdtemp(prefix="record_")
        run_experiment_job(session, project, project_folder, arguments.settings, arguments.git_commit, record_folder)


if __name__ == "__main__":
    main()
