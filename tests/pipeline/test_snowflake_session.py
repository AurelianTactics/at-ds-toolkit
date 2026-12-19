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
    assert found == {
        "role": "DS_ROLE",
        "database": "AT_DS_TOOLKIT",
        "schema": "PIPELINE",
        "secondary_roles": "",
        "warehouse": "AT_DS_TOOLKIT_WH",
    }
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


# --- the session's role and warehouse, and the role's grants ------------------------


def test_the_role_and_warehouse_are_read_in_one_statement_the_session_query():
    session = StandInSession(role="DS_ROLE", warehouse="DS_WH")

    assert snowflake.current_role_and_warehouse(session) == ("DS_ROLE", "DS_WH")
    assert session.statements == [snowflake.SESSION_QUERY]


def test_the_role_and_warehouse_of_a_session_with_no_warehouse():
    assert snowflake.current_role_and_warehouse(StandInSession(warehouse=None)) == ("AT_DS_TOOLKIT_ROLE", None)


def test_the_roles_grants_are_read_in_one_statement_with_the_role_quoted_as_an_identifier():
    row = {"privilege": "USAGE", "granted_on": "DATABASE", "name": "AT_DS_TOOLKIT"}
    session = StandInSession(role='DS "ROLE"', grants=[row])

    assert snowflake.role_grants(session, 'DS "ROLE"') == [row]
    assert session.statements == ['SHOW GRANTS TO ROLE "DS ""ROLE"""']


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

    snowflake.write_table(
        session, df, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN", STAMP, overwrite=False, table_type="transient"
    )

    assert list(session.tables) == [("AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")]
    assert snowflake.table_exists(session, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")
    assert not snowflake.table_exists(session, "AT_DS_TOOLKIT", "PUBLIC", "CUSTOMER_CHURN")
    assert snowflake.read_table(session, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN").equals(df)


def test_table_exists_names_the_database_in_its_query(monkeypatch):
    session = StandInSession(database="AT_DS_TOOLKIT")

    assert not snowflake.table_exists(session, "OTHER_DATABASE", "PIPELINE", "CUSTOMER_CHURN")

    assert session.statements[-1].startswith("select count(*) from OTHER_DATABASE.information_schema.tables ")


def test_a_tables_rows_are_counted_from_its_databases_information_schema():
    session = StandInSession(database="AT_DS_TOOLKIT", schema="PUBLIC")
    df = pd.DataFrame({"customer_id": [1, 2, 3]})
    snowflake.write_table(
        session, df, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN", STAMP, overwrite=False, table_type="transient"
    )

    assert snowflake.table_row_count(session, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN") == 3

    assert session.statements[-1].startswith("select row_count from AT_DS_TOOLKIT.information_schema.tables ")


# --- the table stamp -------------------------------------------------------------------

# The table stamp a pull of the demo project gives the table it writes.
STAMP = {"project": "CUSTOMER_CHURN", "stage": "pull", "settings_file": "pull.yaml", "git_commit": "abc123"}


def test_after_a_write_the_table_stamp_is_set_as_the_tables_comment_in_a_second_statement():
    session = StandInSession()
    df = pd.DataFrame({"customer_id": [1, 2]})

    snowflake.write_table(
        session, df, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN", STAMP, overwrite=False, table_type="transient"
    )

    stamp_statement = session.statements[-1]
    assert stamp_statement.startswith("ALTER TABLE AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN SET COMMENT = '{")
    stamp = snowflake.read_table_stamp(session, "AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")
    assert stamp.items() >= STAMP.items()
    assert set(stamp) == {"project", "stage", "settings_file", "git_commit", "written"}
    assert "\n" not in session.comments[("AT_DS_TOOLKIT", "PIPELINE", "CUSTOMER_CHURN")]


def test_a_table_is_written_as_the_table_type_given_and_a_temporary_table_gets_no_table_stamp():
    session = StandInSession()
    df = pd.DataFrame({"a": [1]})

    snowflake.write_table(
        session, df, "AT_DS_TOOLKIT", "PIPELINE", "KEPT", STAMP, overwrite=False, table_type="transient"
    )
    snowflake.write_table(
        session, df, "AT_DS_TOOLKIT", "PIPELINE", "TRY", STAMP, overwrite=False, table_type="temporary"
    )

    assert session.table_types[("AT_DS_TOOLKIT", "PIPELINE", "KEPT")] == "transient"
    assert session.table_types[("AT_DS_TOOLKIT", "PIPELINE", "TRY")] == "temporary"
    assert snowflake.read_table_stamp(session, "AT_DS_TOOLKIT", "PIPELINE", "KEPT")["stage"] == "pull"
    assert snowflake.read_table_stamp(session, "AT_DS_TOOLKIT", "PIPELINE", "TRY") is None
    assert not any(statement.startswith("ALTER TABLE AT_DS_TOOLKIT.PIPELINE.TRY") for statement in session.statements)


def test_the_stamps_statement_escapes_quotes_and_backslashes_so_the_comment_reads_back_as_written():
    session = StandInSession()
    stamp = STAMP | {"settings_file": "it's \\ odd.yaml"}

    snowflake.write_table(
        session,
        pd.DataFrame({"a": [1]}),
        "AT_DS_TOOLKIT",
        "PIPELINE",
        "T",
        stamp,
        overwrite=False,
        table_type="transient",
    )

    assert "it''s" in session.statements[-1]
    assert snowflake.read_table_stamp(session, "AT_DS_TOOLKIT", "PIPELINE", "T")["settings_file"] == "it's \\ odd.yaml"


def test_a_table_with_no_stamp_and_a_table_that_does_not_exist_read_as_no_stamp():
    session = StandInSession()
    session.tables[("AT_DS_TOOLKIT", "PIPELINE", "BY_HAND")] = pd.DataFrame({"a": [1]})
    session.comments[("AT_DS_TOOLKIT", "PIPELINE", "BY_HAND")] = "Loaded by hand."

    assert snowflake.read_table_stamp(session, "AT_DS_TOOLKIT", "PIPELINE", "BY_HAND") is None
    assert snowflake.read_table_stamp(session, "AT_DS_TOOLKIT", "PIPELINE", "MISSING") is None


def test_write_table_replaces_its_own_table_when_overwrite_is_true():
    session = StandInSession()
    snowflake.write_table(
        session,
        pd.DataFrame({"a": [1]}),
        "AT_DS_TOOLKIT",
        "PIPELINE",
        "T",
        STAMP,
        overwrite=True,
        table_type="transient",
    )

    snowflake.write_table(
        session,
        pd.DataFrame({"a": [2]}),
        "AT_DS_TOOLKIT",
        "PIPELINE",
        "T",
        STAMP,
        overwrite=True,
        table_type="transient",
    )

    assert session.tables[("AT_DS_TOOLKIT", "PIPELINE", "T")]["a"].tolist() == [2]


@pytest.mark.parametrize(
    ("comment", "stamp", "overwrite", "message"),
    [
        (None, STAMP, True, r"^The table T has no table stamp"),
        ("by hand", STAMP, True, r"^The table T has no table stamp"),
        ("earlier", STAMP | {"settings_file": "other.yaml"}, True, r"^The table T was written by the pull settings"),
        ("earlier", STAMP, False, r"^The table T already exists"),
    ],
)
def test_write_table_refuses_a_table_that_exists_and_leaves_it_as_it_was(comment, stamp, overwrite, message):
    session = StandInSession()
    snowflake.write_table(
        session,
        pd.DataFrame({"a": [1]}),
        "AT_DS_TOOLKIT",
        "PIPELINE",
        "T",
        STAMP,
        overwrite=False,
        table_type="transient",
    )
    if comment != "earlier":
        session.comments[("AT_DS_TOOLKIT", "PIPELINE", "T")] = comment
    kept = session.comments[("AT_DS_TOOLKIT", "PIPELINE", "T")]

    with pytest.raises(ValueError, match=message):
        snowflake.write_table(
            session, pd.DataFrame({"a": [2]}), "AT_DS_TOOLKIT", "PIPELINE", "T", stamp, overwrite, "transient"
        )

    assert session.tables[("AT_DS_TOOLKIT", "PIPELINE", "T")]["a"].tolist() == [1]
    assert session.comments[("AT_DS_TOOLKIT", "PIPELINE", "T")] == kept
