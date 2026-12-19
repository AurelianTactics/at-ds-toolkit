"""List the tables of a project's schema the pipeline wrote, and print the statements that would drop them.

    uv run python scripts/list_tables.py PROJECT_FOLDER [--connection NAME]
    uv run python scripts/list_tables.py projects/customer_churn --connection at_ds_toolkit

Run from the repo root, on the user's machine. It reads the project
settings, ``project.yaml`` in the project folder, and connects with the
user's own Snowflake connection file, which checks the session
(``snowflake.connect``). Then it reads the schema's tables, with their
comments, creation times and row counts (``snowflake.read_schema_tables``),
and the settings of each run of the project's Snowflake experiment
(``snowflake.show_run_settings``), and prints the lines
``table_list_lines`` builds: one line per table with the project's table
stamp, its stage, settings file, time written, rows, whether it is a
subset, and how many runs read it; the tables with another project's stamp
and with none, apart; then a ``DROP TABLE`` statement for each table with
the project's stamp, named in full, for the user to run by hand.

It changes nothing in Snowflake: past the session check's own statements,
it sends only statements that read, and drops nothing itself. The steps
are in docs/pipeline/jobs.md.
"""

import argparse

from at_ds_toolkit.pipeline import snowflake
from at_ds_toolkit.pipeline.settings import read_project_settings
from at_ds_toolkit.pipeline.table_list import table_list_lines


def main(argv: list[str] | None = None) -> None:
    """Print the lines of list_tables for the project folder the command line names."""
    parser = argparse.ArgumentParser(description="List the tables of a project's schema the pipeline wrote.")
    parser.add_argument("project", help="the project folder")
    parser.add_argument("--connection", help="the connection of the connection file, when not the default one")
    arguments = parser.parse_args(argv)
    project = read_project_settings(arguments.project)
    database, schema = project["database"], project["schema"]
    session = snowflake.connect(arguments.connection, database, schema)
    tables = snowflake.read_schema_tables(session, database, schema)
    run_settings = snowflake.show_run_settings(session, database, schema, project["snowflake_experiment"])
    for line in table_list_lines(tables, run_settings, project):
        print(line)


if __name__ == "__main__":
    main()
