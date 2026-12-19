"""The list_tables command, run on the demo project against a stand-in session, with no connection.

The lines themselves are tested through the plain function that builds
them (tests/pipeline/test_table_list.py). These run the command as the user
does, with the Snowflake module's own reads running on the stand-in session
(tests/data/pipeline_snowflake.py), which keeps every statement sent: the
command prints the lines for the tables and runs the stand-in holds, and
sends only statements that read.
"""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from at_ds_toolkit.pipeline import snowflake
from at_ds_toolkit.pipeline.job_rules import stamp_text, table_stamp

from data.pipeline_runs import load_script
from data.pipeline_snowflake import StandInSession, stand_in_session_class

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"

list_tables = load_script(REPO_DIR / "scripts" / "list_tables.py")

WRITTEN = datetime(2026, 12, 18, 14, 5, 9, tzinfo=UTC)
# The statements the session check sends as the session starts, which change no object of Snowflake.
SESSION_STATEMENTS = ["USE SECONDARY ROLES NONE", "use schema PIPELINE"]


def demo_schema(session: StandInSession) -> None:
    """Give the stand-in session the demo's three tables: the loaded csv, unstamped here, and the two the pipeline
    wrote, and two runs of the demo experiment, one of which read the features table."""
    rows = pd.DataFrame({"customer_id": [1, 2, 3]})
    for name in ["CUSTOMER_CHURN_RAW", "CUSTOMER_CHURN", "CUSTOMER_CHURN_FEATURES_V1"]:
        session.tables[("AT_DS_TOOLKIT", "PIPELINE", name)] = rows
    for name, stage, settings_file in [
        ("CUSTOMER_CHURN", "pull", "pull.yaml"),
        ("CUSTOMER_CHURN_FEATURES_V1", "features", "features.yaml"),
    ]:
        stamp = table_stamp("CUSTOMER_CHURN", stage, settings_file, "3eabaf9")
        session.comments[("AT_DS_TOOLKIT", "PIPELINE", name)] = stamp_text(stamp, WRITTEN)
    session.runs["CUSTOMER_CHURN"] = {"BASE_20261218_150000": "FINISHED", "TYPO_20261218_152000": "FAILED"}
    session.params["CUSTOMER_CHURN"] = {"BASE_20261218_150000": {"table": "CUSTOMER_CHURN_FEATURES_V1", "seed": "7"}}


def test_the_command_prints_each_table_and_the_drop_statements(monkeypatch, capsys):
    session = StandInSession()
    demo_schema(session)
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    list_tables.main([str(DEMO_PROJECT), "--connection", "at_ds_toolkit"])

    out = capsys.readouterr().out
    assert session.config == {"connection_name": "at_ds_toolkit"}
    assert out.endswith(
        "Tables of AT_DS_TOOLKIT.PIPELINE the pipeline wrote, by their table stamp (2):\n"
        "CUSTOMER_CHURN: the pull stage, settings file pull.yaml, "
        "written 2026-12-18T14:05:09+00:00, 3 rows, not a subset, read by 0 runs.\n"
        "CUSTOMER_CHURN_FEATURES_V1: the features stage, settings file features.yaml, "
        "written 2026-12-18T14:05:09+00:00, 3 rows, not a subset, read by 1 run.\n"
        "Tables of AT_DS_TOOLKIT.PIPELINE with the table stamp of another project, not counted here (0):\n"
        "Tables of AT_DS_TOOLKIT.PIPELINE with no table stamp (1):\n"
        "CUSTOMER_CHURN_RAW: created 2026-12-01T09:30:00+00:00, 3 rows.\n"
        "The statements that would drop the tables the pipeline wrote for CUSTOMER_CHURN, to run by hand:\n"
        "DROP TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN;\n"
        "DROP TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_FEATURES_V1;\n"
    )


def test_the_command_sends_only_statements_that_read(monkeypatch):
    session = StandInSession()
    demo_schema(session)
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    list_tables.main([str(DEMO_PROJECT)])

    sent = [statement for statement in session.statements if statement not in SESSION_STATEMENTS]
    assert sent
    assert [statement for statement in sent if statement.split()[0].lower() not in ["select", "show"]] == []


def test_a_snowflake_experiment_that_does_not_exist_gives_no_run_and_is_not_created(monkeypatch, capsys):
    session = StandInSession()
    demo_schema(session)
    del session.runs["CUSTOMER_CHURN"]
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    list_tables.main([str(DEMO_PROJECT)])

    out = capsys.readouterr().out
    assert "written 2026-12-18T14:05:09+00:00, 3 rows, not a subset, read by 0 runs.\n" in out
    assert "read by 1 run" not in out
    assert "CUSTOMER_CHURN" not in session.runs
