"""The lines of list_tables: the tables a project's schema holds, from hand-built table rows and runs.

The Snowflake module reads the schema's tables, with their comments,
creation times and row counts, and the runs' settings; the plain function
tested here builds the lines from them, with no connection. The runs'
settings are built as tests/pipeline/test_comparison.py builds them: a row
per run, a column per setting by its dotted name, each as text.
"""

from datetime import UTC, datetime

import pandas as pd

from at_ds_toolkit.pipeline.job_rules import stamp_text, table_stamp
from at_ds_toolkit.pipeline.table_list import table_list_lines

PROJECT = {"database": "AT_DS_TOOLKIT", "schema": "PIPELINE", "snowflake_experiment": "CUSTOMER_CHURN"}
WRITTEN = datetime(2026, 12, 18, 14, 5, 9, tzinfo=UTC)
CREATED = datetime(2026, 12, 1, 9, 30, 0, tzinfo=UTC)


def stamp(stage: str, settings_file: str, limit_rows: int | None = None, project: str = "CUSTOMER_CHURN") -> str:
    """The comment of a table the pipeline wrote, as write_table sets it."""
    return stamp_text(table_stamp(project, stage, settings_file, "3eabaf9", limit_rows), WRITTEN)


def tables(*rows: tuple) -> pd.DataFrame:
    """The schema's tables as the Snowflake module reads them: name, comment, creation time and rows."""
    return pd.DataFrame(rows, columns=["table_name", "comment", "created", "row_count"])


def runs(**tables_read: str | None) -> pd.DataFrame:
    """The runs' settings, a row per run, with the table each run read, as text."""
    return pd.DataFrame(
        {
            "run_name": list(tables_read),
            "algorithm": ["lightgbm"] * len(tables_read),
            "table": list(tables_read.values()),
        }
    )


def test_a_stamped_table_has_one_line_with_its_stage_settings_file_time_rows_subset_and_runs():
    schema = tables(("CUSTOMER_CHURN_FEATURES_V1", stamp("features", "features.yaml"), CREATED, 4978))
    read = runs(
        BASE_20261218_150000="CUSTOMER_CHURN_FEATURES_V1",
        DROP_INCOME_20261218_151000="CUSTOMER_CHURN_FEATURES_V1",
        OLD_20261201_100000="CUSTOMER_CHURN_FEATURES_V0",
    )

    lines = table_list_lines(schema, read, PROJECT)

    assert (
        "CUSTOMER_CHURN_FEATURES_V1: the features stage, settings file features.yaml, "
        "written 2026-12-18T14:05:09+00:00, 4,978 rows, not a subset, read by 2 runs."
    ) in lines


def test_a_table_whose_stamp_has_limit_rows_is_a_subset_of_that_many_rows():
    schema = tables(("CUSTOMER_CHURN_TRY", stamp("pull", "pull_try.yaml", limit_rows=1000), CREATED, 1000))

    lines = table_list_lines(schema, runs(), PROJECT)

    assert (
        "CUSTOMER_CHURN_TRY: the pull stage, settings file pull_try.yaml, "
        "written 2026-12-18T14:05:09+00:00, 1,000 rows, a subset of 1,000 rows, read by 0 runs."
    ) in lines


def test_the_tables_with_no_stamp_are_listed_apart_with_when_they_were_created_and_their_rows():
    schema = tables(
        ("CUSTOMER_CHURN", stamp("pull", "pull.yaml"), CREATED, 4978),
        ("BY_HAND", "made by hand", CREATED, 12),
        ("NO_COMMENT", None, CREATED, 3),
    )

    lines = table_list_lines(schema, runs(), PROJECT)

    apart = lines[lines.index("Tables of AT_DS_TOOLKIT.PIPELINE with no table stamp (2):") :]
    assert apart[1:3] == [
        "BY_HAND: created 2026-12-01T09:30:00+00:00, 12 rows.",
        "NO_COMMENT: created 2026-12-01T09:30:00+00:00, 3 rows.",
    ]
    assert not any(line.startswith("CUSTOMER_CHURN") for line in apart)


def test_the_lines_end_with_a_drop_statement_for_each_table_the_project_wrote_named_in_full():
    schema = tables(
        ("CUSTOMER_CHURN_FEATURES_V1", stamp("features", "features.yaml"), CREATED, 4978),
        ("CUSTOMER_CHURN_RAW", None, CREATED, 5000),
        ("CUSTOMER_CHURN", stamp("pull", "pull.yaml"), CREATED, 4978),
        ("LOAN_DEFAULT", stamp("pull", "pull.yaml", project="LOAN_DEFAULT"), CREATED, 800),
    )
    read = runs(BASE_20261218_150000="CUSTOMER_CHURN_FEATURES_V1", TYPO_20261218_152000=None)

    lines = table_list_lines(schema, read, PROJECT)

    assert lines == [
        "Tables of AT_DS_TOOLKIT.PIPELINE the pipeline wrote, by their table stamp (2):",
        (
            "CUSTOMER_CHURN: the pull stage, settings file pull.yaml, "
            "written 2026-12-18T14:05:09+00:00, 4,978 rows, not a subset, read by 0 runs."
        ),
        (
            "CUSTOMER_CHURN_FEATURES_V1: the features stage, settings file features.yaml, "
            "written 2026-12-18T14:05:09+00:00, 4,978 rows, not a subset, read by 1 run."
        ),
        "Tables of AT_DS_TOOLKIT.PIPELINE with the table stamp of another project, not counted here (1):",
        "LOAN_DEFAULT: the project LOAN_DEFAULT.",
        "Tables of AT_DS_TOOLKIT.PIPELINE with no table stamp (1):",
        "CUSTOMER_CHURN_RAW: created 2026-12-01T09:30:00+00:00, 5,000 rows.",
        "The statements that would drop the tables the pipeline wrote for CUSTOMER_CHURN, to run by hand:",
        "DROP TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN;",
        "DROP TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1;",
    ]


def test_a_table_name_that_is_not_a_plain_upper_case_name_is_quoted_in_its_drop_statement():
    schema = tables(("customer_churn", stamp("pull", "pull.yaml"), CREATED, 10))

    lines = table_list_lines(schema, runs(), PROJECT)

    assert lines[-1] == 'DROP TABLE AT_DS_TOOLKIT.PIPELINE."customer_churn";'


def test_a_schema_with_no_table_has_every_heading_and_no_drop_statement():
    lines = table_list_lines(tables(), runs(), PROJECT)

    assert lines == [
        "Tables of AT_DS_TOOLKIT.PIPELINE the pipeline wrote, by their table stamp (0):",
        "Tables of AT_DS_TOOLKIT.PIPELINE with the table stamp of another project, not counted here (0):",
        "Tables of AT_DS_TOOLKIT.PIPELINE with no table stamp (0):",
        "No table the pipeline wrote for CUSTOMER_CHURN to drop.",
    ]
