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

So far it runs two stages: the experiment, and the register stage, which
registers one finished run's fitted model and is always a job of its own
(docs/pipeline/register.md).
"""

import argparse
import tempfile
import traceback
from datetime import UTC, datetime
from pathlib import Path

from at_ds_toolkit.pipeline import (
    check_experiment_settings,
    check_register_settings,
    read_settings,
    resolve_experiment_settings,
    run_experiment,
    snowflake,
)
from at_ds_toolkit.pipeline.record import (
    CALIBRATION_FILE,
    MODEL_FILE,
    SETTINGS_FILE,
    TREATMENT_FILE,
    log_line,
    run_name,
    write_traceback,
)
from at_ds_toolkit.pipeline.register import (
    check_registrable,
    check_run_finished,
    code_folder,
    read_model,
    read_treatment,
    registration_comment,
    sample_rows,
)
from at_ds_toolkit.pipeline.settings import read_project_settings

# The stages a job runs. The register stage is always a job of its own, never part of another.
STAGES = ["experiment", "register"]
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
    into ``record_folder``, a new or empty folder on the job's disk. The record is then logged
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
        metrics = run_experiment(settings, df, record_folder, git_commit)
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
    ``project_folder``; its settings are checked first. The run, of the
    project's Snowflake experiment, must have finished: a run that failed,
    that is not finished or that is not there stops the stage with one line
    (``check_run_finished``). Its model and the files saved with it are read
    back (``read_back_run``) into ``folder``, a new or empty folder on the
    job's disk, and a few rows of the table the run read, treated as the
    model sees them (``sample_rows``), show the Model Registry what a row
    is. The model is registered under the settings' ``model_name`` and
    ``version_name``, with the learned treatment values and the pipeline's
    code (``code_folder``) saved with it (``snowflake.register_model``).
    """
    settings = read_settings(Path(project_folder) / settings_path)
    check_register_settings(settings)
    snowflake_experiment, run = project["snowflake_experiment"], settings["run"]
    check_run_finished(run, snowflake.run_status(session, snowflake_experiment, run), snowflake_experiment)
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


def main(argv: list[str] | None = None) -> None:
    """Run the stage the command line names on the settings file it names, in the project beside this script."""
    arguments = parse_arguments(argv)
    project_folder = Path(__file__).parent / PROJECT_DIR
    project = read_project_settings(project_folder)
    session = snowflake.job_session(project["database"], project["schema"])
    if arguments.stage == "experiment":
        record_folder = tempfile.mkdtemp(prefix="record_")
        run_experiment_job(session, project, project_folder, arguments.settings, arguments.git_commit, record_folder)
    elif arguments.stage == "register":
        run_register_job(session, project, project_folder, arguments.settings, tempfile.mkdtemp(prefix="register_"))


if __name__ == "__main__":
    main()
