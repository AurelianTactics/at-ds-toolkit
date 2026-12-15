"""Submit a stage of a project to Snowflake as a job, wait for it, and print its log.

    uv run python scripts/submit_job.py PROJECT_FOLDER STAGE SETTINGS [--connection NAME]
    uv run python scripts/submit_job.py projects/customer_churn experiment experiments/base.yaml

Run on the owner's machine, from the repo root. ``SETTINGS`` is the path of
the settings file in the project folder. The project settings file,
``project.yaml`` in the project folder, names the database and schema, the
compute pool, the Snowflake stage the job's code is uploaded to, and the
runtime. The connection comes from the owner's own Snowflake connection
file (the connection named by ``--connection``, or the default one), so no
account and no credential is in a settings file.

The command checks the project settings and that the settings file is in
the project folder, reads the project folder's git commit, and builds the
job's directory: the job entry, scripts/job_entry.py, beside a copy of the
project folder. It submits that directory, with the toolkit as an import,
passing the job entry the stage, the settings path and the git commit; then
it waits for the job, prints its log, and ends with its status. The steps
are in docs/pipeline/jobs.md.
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from at_ds_toolkit.pipeline import snowflake
from at_ds_toolkit.pipeline.settings import read_project_settings

# The stages a job runs: those the job entry runs.
STAGES = ["experiment", "register"]
# The job entry, copied into the job's directory under this name, and the folder the project folder is copied into.
JOB_ENTRY = Path(__file__).parent / "job_entry.py"
ENTRYPOINT = "job_entry.py"
PROJECT_DIR = "project"
# What of the project folder is not copied: Python's caches, and hidden files and folders such as .git.
NOT_COPIED = shutil.ignore_patterns("__pycache__", ".*")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the project folder, the stage, the settings file's path in the project folder, and the connection."""
    parser = argparse.ArgumentParser(description="Submit a stage of a project to Snowflake as a job.")
    parser.add_argument("project", help="the project folder")
    parser.add_argument("stage", choices=STAGES, help="the stage to run")
    parser.add_argument("settings", help="the path of the settings file, relative to the project folder")
    parser.add_argument("--connection", default=None, help="the connection of the connection file to use")
    return parser.parse_args(argv)


def check_settings_path(project_folder: str | Path, settings: str | Path) -> None:
    """Raise a ValueError naming the settings file when it is not a file of the project folder."""
    if not (Path(project_folder) / settings).is_file():
        raise ValueError(f"No settings file {Path(settings).as_posix()} in the project folder {project_folder}.")


def read_git_commit(project_folder: str | Path) -> str | None:
    """Return the git commit the project folder is at, or None, with a line saying so, when it is not in git."""
    result = subprocess.run(
        ["git", "-C", str(project_folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        print(f"The project folder {project_folder} is not in a git repository: the job is passed no git commit.")
        return None
    return result.stdout.strip()


def job_arguments(stage: str, settings: str | Path, git_commit: str | None) -> list[str]:
    """Return the arguments the job entry is passed: the stage, the settings path with forward slashes, the git commit."""
    arguments = [stage, Path(settings).as_posix()]
    if git_commit is not None:
        arguments += ["--git-commit", git_commit]
    return arguments


def job_directory(project_folder: str | Path, directory: str | Path) -> None:
    """Build the job's directory in ``directory``: the job entry, beside a copy of the project folder as ``project``.

    Python's caches and hidden files and folders, such as ``.git``, are
    not copied.
    """
    shutil.copyfile(JOB_ENTRY, Path(directory) / ENTRYPOINT)
    shutil.copytree(project_folder, Path(directory) / PROJECT_DIR, ignore=NOT_COPIED)


def main(argv: list[str] | None = None) -> None:
    """Submit the stage the command line names as a job, wait for it to end, and print its log and its status."""
    arguments = parse_arguments(argv)
    project = read_project_settings(arguments.project)
    check_settings_path(arguments.project, arguments.settings)
    git_commit = read_git_commit(arguments.project)
    session = snowflake.connect(arguments.connection, project["database"], project["schema"])
    args = job_arguments(arguments.stage, arguments.settings, git_commit)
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
