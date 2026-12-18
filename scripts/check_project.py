"""Run every job rule on a project folder, with no connection, and print each fault found.

    uv run python scripts/check_project.py PROJECT_FOLDER
    uv run python scripts/check_project.py projects/customer_churn

Run from the repo root. It prints each fault as one line, starting with the
file at fault, then how many were found, and fails; with none, it prints
that nothing was found. The rules are those the submit command and the job
entry run before anything else (``project_faults``), so a project that
passes here passes there. The rules are in docs/pipeline/jobs.md.
"""

import argparse
import sys

from at_ds_toolkit.pipeline.job_rules import project_faults


def main(argv: list[str] | None = None) -> None:
    """Print each fault of the project folder the command line names, and exit with 1 when there is one."""
    parser = argparse.ArgumentParser(description="Run every job rule on a project folder, with no connection.")
    parser.add_argument("project", help="the project folder")
    arguments = parser.parse_args(argv)
    faults = project_faults(arguments.project)
    if not faults:
        print(f"No fault found in the project folder {arguments.project}.")
        return
    for fault in faults:
        print(fault)
    print(f"Faults found in the project folder {arguments.project}: {len(faults)}.")
    sys.exit(1)


if __name__ == "__main__":
    main()
