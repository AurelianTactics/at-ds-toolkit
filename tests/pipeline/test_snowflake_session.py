"""The session check of the Snowflake module, and the names every read and write passes, with no connection.

CI has no connection (ADR 0005), so the Snowflake module's own functions
are handed the stand-in session of ``tests/data/pipeline_snowflake.py``,
which records each statement sent and answers as Snowflake does in what
these tests check. Which role and secondary roles a real job's session has
is proved in the account (docs/pipeline/jobs.md).
"""

import pandas as pd
import pytest

from at_ds_toolkit.pipeline import snowflake

from data.pipeline_snowflake import StandInSession, stand_in_session_class

# --- the session check ----------------------------------------------------------


def test_the_session_check_switches_secondary_roles_off_then_reads_the_role_database_schema_and_secondary_roles(
    capsys,
):
    session = StandInSession(role="DS_ROLE", database="AT_DS_TOOLKIT", schema="PIPELINE", secondary_roles="ANALYST")

    found = snowflake.check_session(session)

    assert session.statements == ["USE SECONDARY ROLES NONE", snowflake.SESSION_QUERY]
    assert found == {"role": "DS_ROLE", "database": "AT_DS_TOOLKIT", "schema": "PIPELINE", "secondary_roles": ""}
    assert capsys.readouterr().out.splitlines() == [
        "Role: DS_ROLE",
        "Database: AT_DS_TOOLKIT",
        "Schema: PIPELINE",
        "Secondary roles: none",
    ]


def test_the_session_check_raises_when_a_secondary_role_is_still_active(capsys):
    session = StandInSession(secondary_roles="ANALYST,LOADER", keeps_secondary_roles=True)

    with pytest.raises(ValueError, match=r"^A secondary role is still active, ANALYST,LOADER: "):
        snowflake.check_session(session)

    # The lines are printed before the refusal, so the log shows what the session found.
    assert "Secondary roles: ANALYST,LOADER" in capsys.readouterr().out


# --- connect, on the user's machine -----------------------------------------------


def test_connect_checks_the_session_then_works_in_the_projects_schema(monkeypatch, capsys):
    session = StandInSession(database="AT_DS_TOOLKIT", schema="PUBLIC")
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    connected = snowflake.connect("at_ds_toolkit", "AT_DS_TOOLKIT", "PIPELINE")

    assert connected is session
    assert session.statements == ["USE SECONDARY ROLES NONE", snowflake.SESSION_QUERY, "use schema PIPELINE"]
    assert "Database: AT_DS_TOOLKIT" in capsys.readouterr().out


def test_connect_raises_when_the_connections_own_database_is_not_the_projects(monkeypatch):
    session = StandInSession(database="OTHER_DATABASE")
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError, match=r"^The connection's database is OTHER_DATABASE, not AT_DS_TOOLKIT, "):
        snowflake.connect(None, "AT_DS_TOOLKIT", "PIPELINE")

    assert session.statements == ["USE SECONDARY ROLES NONE", snowflake.SESSION_QUERY]


def test_connect_raises_when_a_secondary_role_is_still_active(monkeypatch):
    session = StandInSession(keeps_secondary_roles=True)
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError, match=r"^A secondary role is still active"):
        snowflake.connect(None, "AT_DS_TOOLKIT", "PIPELINE")


# --- job_session, inside a job --------------------------------------------------------


def test_a_jobs_session_is_checked_and_used_as_it_is_when_its_role_database_and_schema_are_the_expected_ones(
    monkeypatch,
):
    session = StandInSession(role="DS_ROLE", database="AT_DS_TOOLKIT", schema="PIPELINE")
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    assert snowflake.job_session("AT_DS_TOOLKIT", "PIPELINE", "DS_ROLE") is session
    assert session.statements == ["USE SECONDARY ROLES NONE", snowflake.SESSION_QUERY]


@pytest.mark.parametrize(
    ("found", "message"),
    [
        ({"role": "OTHER_ROLE"}, "The job's role is OTHER_ROLE, not DS_ROLE, the role the submit command found."),
        ({"database": "OTHER_DATABASE"}, "The job's database is OTHER_DATABASE, not AT_DS_TOOLKIT, the project's."),
        ({"schema": "OTHER_SCHEMA"}, "The job's schema is OTHER_SCHEMA, not PIPELINE, the project's."),
    ],
)
def test_a_job_refuses_to_start_when_its_role_database_or_schema_differs(monkeypatch, found, message):
    session = StandInSession(**({"role": "DS_ROLE", "database": "AT_DS_TOOLKIT", "schema": "PIPELINE"} | found))
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError) as refused:
        snowflake.job_session("AT_DS_TOOLKIT", "PIPELINE", "DS_ROLE")

    assert str(refused.value) == message


# --- the table calls name their database and schema -----------------------------------


def test_a_table_is_written_read_and_found_in_the_database_and_schema_named_not_the_sessions(monkeypatch):
    session = StandInSession(database="AT_DS_TOOLKIT", schema="PUBLIC")
    df = pd.DataFrame({"customer_id": [1, 2]})

    snowflake.write_table(session, df, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")

    assert list(session.tables) == [("AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")]
    assert snowflake.table_exists(session, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")
    assert not snowflake.table_exists(session, "AT_DS_TOOLKIT", "PUBLIC", "CUSTOMER_CHURN")
    assert snowflake.read_table(session, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN").equals(df)


def test_table_exists_names_the_database_in_its_query(monkeypatch):
    session = StandInSession(database="AT_DS_TOOLKIT")

    assert not snowflake.table_exists(session, "OTHER_DATABASE", "PIPELINE", "CUSTOMER_CHURN")

    assert session.statements[-1].startswith("select count(*) from OTHER_DATABASE.information_schema.tables ")
