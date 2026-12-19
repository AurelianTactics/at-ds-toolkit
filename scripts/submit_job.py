"""Submit a stage of a project to Snowflake as a job, wait for it, and print its log.

    uv run python scripts/submit_job.py PROJECT_FOLDER STAGE SETTINGS [--connection NAME] [--skip-finished]
    uv run python scripts/submit_job.py projects/customer_churn experiment experiments/base.yaml
    uv run python scripts/submit_job.py projects/customer_churn experiment experiments --skip-finished
    uv run python scripts/submit_job.py projects/customer_churn end_to_end pull.yaml features.yaml experiments/base.yaml

Run from the repo root. ``SETTINGS`` is the path of
the settings file in the project folder; an end-to-end run is given three,
the pull's, the features stage's and the experiment's. The experiment stage
may be given a folder of experiment settings files instead, which runs as an
experiment batch in one job; ``--skip-finished``, given only with such a
folder, skips each settings file that already has a finished run with the
same resolved settings. The project settings file,
``project.yaml`` in the project folder, names the database and schema, the
compute pool, the Snowflake stage the job's code is uploaded to, and the
runtime. The connection comes from the owner's own Snowflake connection
file (the connection named by ``--connection``, or the default one), so no
account and no credential is in a settings file.

The command first runs every job rule on the project folder, with no
connection (``check_project``), and stops at a fault. It then checks that
each settings file is in the project folder, and reads the project folder's
git commit. It then connects, which checks the session
(``snowflake.connect``): it prints the role, database, schema and secondary
roles, and stops when a secondary role is still active or the connection's
database is not the project's. It decides each table the job writes, as
``write_table`` will (``replaced_tables``), and stops at one the job may
not write, with the one-line reason. It prints the approval prompt's lines, the
role and each table the job reads and writes (``approval_lines``), and,
before a job that writes a kept table or registers a model, waits for the
user to type a name (``approval_name``, ``ask_for_name``): any other
answer, or no terminal on standard input, stops it before anything is
uploaded, and no argument skips it. It builds the job's directory: the job
entry, scripts/job_entry.py, beside the project folder's ``.sql``, ``.py``,
``.yaml`` and ``.yml`` files, in their folders, and prints each other file
of the project folder it left out, such as a csv or a notebook. It
submits that directory, with the toolkit as an import, passing the job
entry the stage, the settings path, the role it found and the git commit;
then it waits for the job, prints its log, and ends with its status. The
steps are in docs/pipeline/jobs.md.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from at_ds_toolkit.pipeline import snowflake
from at_ds_toolkit.pipeline.job_rules import (
    PROJECT_DIR,
    STAGES,
    approval_lines,
    approval_name,
    check_project,
    settings_count_fault,
    table_writes,
)
from at_ds_toolkit.pipeline.settings import read_project_settings, read_settings

# The job entry, copied into the job's directory under this name, beside the project folder copied into PROJECT_DIR.
JOB_ENTRY = Path(__file__).parent / "job_entry.py"
ENTRYPOINT = "job_entry.py"
# The only files of the project folder the job's directory holds: the job reads SQL, Python and settings files only.
UPLOADED_EXTENSIONS = (".sql", ".py", ".yaml", ".yml")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the project folder, the stage, the settings file's path in the project folder, and the connection.

    An end-to-end run takes three settings files, the pull's, the features
    stage's and the experiment's: the first is ``settings`` and the other
    two ``more_settings``. Any other stage takes one. The wrong number
    stops with one line (``settings_count_fault``), as in the job entry.
    """
    parser = argparse.ArgumentParser(description="Submit a stage of a project to Snowflake as a job.")
    parser.add_argument("project", help="the project folder")
    parser.add_argument("stage", choices=STAGES, help="the stage to run")
    parser.add_argument("settings", help="the path of the settings file, relative to the project folder")
    parser.add_argument("more_settings", nargs="*", help="end_to_end only: the features and experiment settings files")
    parser.add_argument("--connection", default=None, help="the connection of the connection file to use")
    parser.add_argument(
        "--skip-finished", action="store_true", help="in a batch, skip a settings file whose settings already finished"
    )
    arguments = parser.parse_args(argv)
    fault = settings_count_fault(arguments.stage, arguments.more_settings)
    if fault is not None:
        parser.error(fault)
    if arguments.skip_finished and arguments.stage != "experiment":
        parser.error("--skip-finished is for the experiment stage, given a folder of settings files")
    return arguments


def check_settings_path(project_folder: str | Path, settings: str | Path) -> None:
    """Raise a ValueError naming the settings path when it is neither a file nor a folder of the project folder."""
    if not (Path(project_folder) / settings).exists():
        raise ValueError(
            f"No settings file or folder {Path(settings).as_posix()} in the project folder {project_folder}."
        )


def check_skip_finished(project_folder: str | Path, settings: str | Path, skip_finished: bool) -> None:
    """Raise a ValueError when ``--skip-finished`` is given with one settings file, not a folder of them."""
    if skip_finished and not (Path(project_folder) / settings).is_dir():
        raise ValueError(
            f"--skip-finished skips settings files of a batch: give a folder of settings files, not {settings}."
        )


def read_git_commit(project_folder: str | Path) -> str | None:
    """Return the git commit the project folder is at, or None, with a line saying so, when it is not in git."""
    result = subprocess.run(
        ["git", "-C", str(project_folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        print(f"The project folder {project_folder} is not in a git repository: the job is passed no git commit.")
        return None
    return result.stdout.strip()


def job_arguments(
    stage: str,
    settings: str | Path,
    role: str,
    git_commit: str | None,
    more_settings: list[str | Path] = (),
    skip_finished: bool = False,
) -> list[str]:
    """Return the arguments the job entry is passed: the stage, the settings paths, the role, the git commit.

    The settings paths are passed with forward slashes. ``more_settings``
    is an end-to-end run's features and experiment settings files, passed
    after ``settings``, the pull's. ``role`` is the role the submit command
    found, which the job checks its own against. ``--skip-finished`` is
    passed last when ``skip_finished`` is true.
    """
    arguments = [stage, Path(settings).as_posix()] + [Path(path).as_posix() for path in more_settings]
    arguments += ["--role", role]
    if git_commit is not None:
        arguments += ["--git-commit", git_commit]
    if skip_finished:
        arguments += ["--skip-finished"]
    return arguments


def replaced_tables(session, writes: list[dict]) -> dict:
    """Decide each table the job writes, as ``write_table`` will, and return each one it replaces, with its stamp's time
    written and its rows; raise, before any prompt, at a table it may not write.

    ``writes`` is each table, named in full, with the table stamp its stage
    gives it and its ``overwrite`` (``table_writes``). Each is decided by
    the same decision ``write_table`` makes (``snowflake.table_write_decision``):
    a table it may not write raises that decision's ValueError, one line
    naming the table and the reason, so the submit command stops before it
    prompts. A table to be replaced is mapped to the ``written`` of its
    table stamp (``snowflake.read_table_stamp``) and its ``rows``, as
    Snowflake counts them (``snowflake.table_row_count``); a new table is
    left out. The approval prompt's lines say each one returned is
    replaced (``approval_lines``).
    """
    replaced = {}
    for write in writes:
        database, schema, name = write["table"].split(".")
        decision = snowflake.table_write_decision(session, database, schema, name, write["stamp"], write["overwrite"])
        if decision == "replace":
            stamp = snowflake.read_table_stamp(session, database, schema, name)
            rows = snowflake.table_row_count(session, database, schema, name)
            replaced[write["table"]] = {"written": stamp["written"], "rows": rows}
    return replaced


def run_table(session, project: dict, project_folder: str | Path, settings_path: str) -> str | None:
    """Return the table the register settings' run read, by its name in the run's settings, or None when none is found.

    The run's settings are those logged to it in the project's Snowflake
    experiment (``snowflake.read_run_settings``), which creates the
    Snowflake experiment when it is missing, with no run; its ``table`` is
    the table it read. A run that is not there, or that logged no
    ``table``, as a run whose settings failed their check, gives None.
    """
    run = read_settings(Path(project_folder) / settings_path)["run"]
    settings = snowflake.read_run_settings(session, project["snowflake_experiment"])
    if "table" not in settings.columns:
        return None
    tables = settings.loc[settings["run_name"] == run, "table"].dropna()
    return str(tables.iloc[0]) if len(tables) else None


def ask_for_name(name: str) -> None:
    """Wait for the user to type ``name``, and raise a ValueError, so nothing is uploaded, at any other answer.

    The answer is compared exactly: no case, space or other name is let
    through. With no terminal on standard input, as when it is a pipe or a
    file, a ValueError is raised before anything is read, so a job that
    needs the typed name cannot be started unattended. Nothing skips it.
    """
    if not sys.stdin.isatty():
        raise ValueError(
            f"The job waits for {name} to be typed, and standard input is not a terminal: "
            "run the submit command in a terminal and type the name there. The job is not submitted."
        )
    answer = input(f"Type {name} to submit the job, or anything else to stop: ")
    if answer != name:
        raise ValueError(f"The answer was {answer!r}, not {name}: the job is not submitted.")


def job_directory(project_folder: str | Path, directory: str | Path) -> None:
    """Build the job's directory in ``directory``: the job entry, beside the project folder's ``.sql``, ``.py``,
    ``.yaml`` and ``.yml`` files, in their folders, under ``project``; print each other file of the project folder.

    Any other file, such as a csv or a notebook, is left out, so a data file
    left in the project folder never reaches the Snowflake stage, and one
    line names it, by its path in the project folder. Python's caches and
    hidden files and folders, such as ``.git``, are left out and not named.
    """
    shutil.copyfile(JOB_ENTRY, Path(directory) / ENTRYPOINT)
    project_folder = Path(project_folder)
    for path in sorted(project_folder.rglob("*"), key=lambda path: path.relative_to(project_folder).as_posix()):
        relative = path.relative_to(project_folder)
        if path.is_dir() or any(part == "__pycache__" or part.startswith(".") for part in relative.parts):
            continue
        if path.suffix.lower() not in UPLOADED_EXTENSIONS:
            print(f"Left out of the upload, as not a .sql, .py, .yaml or .yml file: {relative.as_posix()}")
            continue
        copy = Path(directory) / PROJECT_DIR / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)


def main(argv: list[str] | None = None) -> None:
    """Submit the stage the command line names as a job, wait for it to end, and print its log and its status."""
    arguments = parse_arguments(argv)
    check_project(arguments.project)
    project = read_project_settings(arguments.project)
    for settings in [arguments.settings, *arguments.more_settings]:
        check_settings_path(arguments.project, settings)
    check_skip_finished(arguments.project, arguments.settings, arguments.skip_finished)
    git_commit = read_git_commit(arguments.project)
    session = snowflake.connect(arguments.connection, project["database"], project["schema"])
    role = snowflake.current_role(session)
    settings_paths = [arguments.settings, *arguments.more_settings]
    writes = table_writes(arguments.project, project, arguments.stage, settings_paths, git_commit)
    replaced = replaced_tables(session, writes)
    read_by_run = None
    if arguments.stage == "register":
        read_by_run = run_table(session, project, arguments.project, arguments.settings)
    lines = approval_lines(arguments.project, project, arguments.stage, settings_paths, role, replaced, read_by_run)
    for line in lines:
        print(line)
    name = approval_name(arguments.project, project, arguments.stage, settings_paths)
    if name is not None:
        ask_for_name(name)
    args = job_arguments(
        arguments.stage, arguments.settings, role, git_commit, arguments.more_settings, arguments.skip_finished
    )
    with tempfile.TemporaryDirectory() as directory:
        job_directory(arguments.project, directory)
        job = snowflake.submit_job(session, directory, ENTRYPOINT, args, project, f"PIPELINE_{arguments.stage.upper()}")
    print(
        f"Submitted the {arguments.stage} stage as job {job.id} on runtime {project['runtime']}; waiting for it to end."
    )
    status = job.wait()
    print(job.get_logs())
    print(f"Job {job.id} ended with status {status}.")


if __name__ == "__main__":
    main()
