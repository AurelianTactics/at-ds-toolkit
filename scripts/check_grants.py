"""Check the grants of the role a project's jobs run as: each grant missing, and each grant beyond the list.

    uv run python scripts/check_grants.py PROJECT_FOLDER [--connection NAME]
    uv run python scripts/check_grants.py projects/customer_churn --connection at_ds_toolkit

Run from the repo root, on the user's machine, after the tech team has run
the grants script, scripts/snowflake_role_grants.sql. It runs every job
rule on the project folder first (``check_project``), then connects with
the user's own Snowflake connection file, which checks the session
(``snowflake.connect``). It reads the session's role and warehouse in one
statement (``snowflake.current_role_and_warehouse``), works out what the
project needs from the project settings, the warehouse and the tables of
the pull's SQL (``project_needs``), reads the grants of the role in one
more (``snowflake.role_grants``), and prints the lines ``grant_lines`` builds:
one for each grant the project needs that the role lacks, then one for
each grant the role holds beyond the list. It ends with one line that sums
them up, and fails when there is any.

It changes nothing in Snowflake: past the session check's own statements,
it sends only statements that read. The steps are in docs/pipeline/jobs.md.
"""

import argparse
import sys

from at_ds_toolkit.pipeline import snowflake
from at_ds_toolkit.pipeline.job_rules import check_project, grant_count, grant_lines, project_needs
from at_ds_toolkit.pipeline.settings import read_project_settings


def main(argv: list[str] | None = None) -> None:
    """Print the grant lines of the project folder the command line names, and exit with 1 when there is one."""
    parser = argparse.ArgumentParser(description="Check the grants of the role a project's jobs run as.")
    parser.add_argument("project", help="the project folder")
    parser.add_argument("--connection", help="the connection of the connection file, when not the default one")
    arguments = parser.parse_args(argv)
    check_project(arguments.project)
    project = read_project_settings(arguments.project)
    session = snowflake.connect(arguments.connection, project["database"], project["schema"])
    role, warehouse = snowflake.current_role_and_warehouse(session)
    needs = project_needs(arguments.project, warehouse)
    missing, beyond = grant_lines(snowflake.role_grants(session, role), needs)
    for line in missing + beyond:
        print(line)
    if not missing and not beyond:
        print(f"The role {role} holds what the project needs, and nothing more.")
        return
    print(f"The role {role}: {grant_count(len(missing))} missing, {grant_count(len(beyond))} beyond the list.")
    sys.exit(1)


if __name__ == "__main__":
    main()
