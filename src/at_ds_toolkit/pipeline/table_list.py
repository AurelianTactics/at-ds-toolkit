"""The lines of list_tables: the tables of a project's schema the pipeline wrote, and the statements that would drop them.

The list_tables command, scripts/list_tables.py, reads the schema's tables,
with their comments, creation times and row counts, and the runs' settings
of the project's Snowflake experiment, through the Snowflake module; the
plain function here builds the lines from them, with no connection, so CI
tests it on hand-built rows and runs (docs/pipeline/jobs.md, "List the
tables the pipeline wrote").
"""

import re

import pandas as pd

from .job_rules import read_stamp

# A table name a statement may give unquoted, as Snowflake reads it: a letter or an underscore, then capitals, digits,
# underscores and dollar signs. Not job_rules.PLAIN_SQL_NAME, which allows lower case, as Snowflake reads a pull's SQL
# in upper case, while a name read back from the schema is the table's own and in lower case needs quotes; nor
# settings.UPPER_CASE_NAME, which leaves out the dollar sign, as a settings file's table name may not have one.
PLAIN_UPPER_NAME = r"[A-Z_][A-Z0-9_$]*"


def table_list_lines(tables: pd.DataFrame, run_settings: pd.DataFrame, project: dict) -> list[str]:
    """Return the lines list_tables prints for the schema's ``tables`` and the runs' settings ``run_settings``.

    ``tables`` has a row per table of the schema: ``table_name``,
    ``comment``, ``created`` and ``row_count``. ``run_settings`` has a row
    per run of the project's Snowflake experiment, its ``run_name`` and a
    column per setting by its dotted name, as ``read_run_settings`` and
    ``show_run_settings`` give them. ``project`` is the project settings.

    The lines are, in table name order: a heading, then a line per table
    whose table stamp names the project's Snowflake experiment; a heading,
    then a line per table with another project's stamp; a heading, then a
    line per table with no stamp; then a ``DROP TABLE`` statement, named in
    full, for each table of the first group, or one line that there is none.
    """
    database, schema, experiment = project["database"], project["schema"], project["snowflake_experiment"]
    stamped, other_projects, unstamped, drops = [], [], [], []
    for table in tables.sort_values("table_name").itertuples():
        stamp = read_stamp(table.comment)
        if stamp is None:
            unstamped.append(f"{table.table_name}: created {created_text(table.created)}, {table.row_count:,} rows.")
        elif stamp["project"] != experiment:
            other_projects.append(f"{table.table_name}: the project {stamp['project']}.")
        else:
            runs = runs_reading(run_settings, table.table_name)
            stamped.append(stamped_line(table.table_name, stamp, table.row_count, runs))
            drops.append(f"DROP TABLE {database}.{schema}.{sql_name(table.table_name)};")
    if drops:
        drops.insert(
            0, f"The statements that would drop the tables the pipeline wrote for {experiment}, to run by hand:"
        )
    else:
        drops.append(f"No table the pipeline wrote for {experiment} to drop.")
    return [
        f"Tables of {database}.{schema} the pipeline wrote, by their table stamp ({len(stamped)}):",
        *stamped,
        f"Tables of {database}.{schema} with the table stamp of another project, not counted here ({len(other_projects)}):",
        *other_projects,
        f"Tables of {database}.{schema} with no table stamp ({len(unstamped)}):",
        *unstamped,
        *drops,
    ]


def sql_name(name: str) -> str:
    """Return the table name ``name`` as a statement names it: as it is when it is a plain upper-case name, as
    ``CUSTOMER_CHURN``, else in double quotes, each double quote doubled, so the statement names that table and no
    other."""
    if re.fullmatch(PLAIN_UPPER_NAME, name):
        return name
    return '"' + name.replace('"', '""') + '"'


def created_text(created) -> str:
    """Return a table's creation time as a table stamp gives its time written, as ``2026-12-01T09:30:00+00:00``."""
    return pd.Timestamp(created).isoformat(timespec="seconds")


def stamped_line(name: str, stamp: dict, rows: int, runs: int) -> str:
    """Return the line of a table with a table stamp: its name, stage, settings file, time written, rows, whether it
    is a subset, and how many runs read it."""
    subset = f"a subset of {stamp['limit_rows']:,} rows" if stamp.get("limit_rows") is not None else "not a subset"
    return (
        f"{name}: the {stamp['stage']} stage, settings file {stamp['settings_file']}, written {stamp['written']}, "
        f"{rows:,} rows, {subset}, read by {runs} {'run' if runs == 1 else 'runs'}."
    )


def runs_reading(run_settings: pd.DataFrame, name: str) -> int:
    """Return how many runs' ``table`` setting is ``name``; a run that logged no ``table`` reads none."""
    if "table" not in run_settings.columns:
        return 0
    return int((run_settings["table"] == name).sum())
