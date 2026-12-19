"""The check_grants command, run on the demo project against a stand-in session, with no connection.

The lines themselves are tested through the plain functions that build them
(tests/pipeline/test_grant_check.py). These run the command as the user
does, with the Snowflake module's own reads running on the stand-in session
(tests/data/pipeline_snowflake.py), which keeps every statement sent: the
command prints a line for each grant missing and each grant beyond the
list, ends with one line that sums them up, fails when there is any, and
sends only statements that read.
"""

from pathlib import Path

import pytest

from at_ds_toolkit.pipeline import snowflake

from data.pipeline_runs import load_script
from data.pipeline_snowflake import StandInSession, stand_in_session_class

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"

check_grants = load_script(REPO_DIR / "scripts" / "check_grants.py")

# The statements the session check sends as the session starts, which change no object of Snowflake.
SESSION_STATEMENTS = ["USE SECONDARY ROLES NONE", "use schema PIPELINE"]


def grant(privilege: str, granted_on: str, name: str) -> dict:
    """One row of ``SHOW GRANTS TO ROLE``, granted to the stand-in session's role."""
    return {
        "created_on": "2026-12-18 09:30:00.000 -0800",
        "privilege": privilege,
        "granted_on": granted_on,
        "name": name,
        "granted_to": "ROLE",
        "grantee_name": "AT_DS_TOOLKIT_ROLE",
        "grant_option": "false",
        "granted_by": "SECURITYADMIN",
    }


def demo_grants() -> list[dict]:
    """The grants the demo project needs, with the demo csv's table, which the role loaded, so owns."""
    schema_privileges = ["USAGE", "CREATE TABLE", "CREATE STAGE", "CREATE SERVICE", "CREATE EXPERIMENT", "CREATE MODEL"]
    return [
        grant("USAGE", "DATABASE", "AT_DS_TOOLKIT"),
        *[grant(privilege, "SCHEMA", "AT_DS_TOOLKIT.PIPELINE") for privilege in schema_privileges],
        grant("OWNERSHIP", "TABLE", "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW"),
        grant("USAGE", "WAREHOUSE", "AT_DS_TOOLKIT_WH"),
        grant("USAGE", "COMPUTE_POOL", "AT_DS_TOOLKIT_POOL"),
        grant("MONITOR", "COMPUTE_POOL", "AT_DS_TOOLKIT_POOL"),
    ]


def test_a_role_with_the_grants_the_project_needs_and_no_more_passes(monkeypatch, capsys):
    session = StandInSession(grants=demo_grants())
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    check_grants.main([str(DEMO_PROJECT), "--connection", "at_ds_toolkit"])

    assert session.config == {"connection_name": "at_ds_toolkit"}
    assert capsys.readouterr().out.endswith(
        "The role AT_DS_TOOLKIT_ROLE holds what the project needs, and nothing more.\n"
    )


def test_each_grant_missing_and_beyond_the_list_is_printed_and_the_command_fails(monkeypatch, capsys):
    grants = [row for row in demo_grants() if row["privilege"] != "CREATE MODEL"]
    grants.append(grant("USAGE", "ROLE", "ANALYST"))
    session = StandInSession(grants=grants)
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(SystemExit) as stopped:
        check_grants.main([str(DEMO_PROJECT)])

    assert stopped.value.code == 1
    assert capsys.readouterr().out.endswith(
        "Missing grant: CREATE MODEL on schema AT_DS_TOOLKIT.PIPELINE.\n"
        "Beyond the list: USAGE on role ANALYST: a role granted to this one, and the role must be given no other "
        "role.\n"
        "The role AT_DS_TOOLKIT_ROLE: 1 grant missing, 1 grant beyond the list.\n"
    )


def test_the_command_sends_only_statements_that_read(monkeypatch):
    session = StandInSession(grants=demo_grants())
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    check_grants.main([str(DEMO_PROJECT)])

    sent = [statement for statement in session.statements if statement not in SESSION_STATEMENTS]
    assert 'SHOW GRANTS TO ROLE "AT_DS_TOOLKIT_ROLE"' in sent
    assert [statement for statement in sent if statement.split()[0].lower() not in ["select", "show"]] == []


def test_past_the_session_check_the_command_sends_two_statements_the_session_query_and_the_show(monkeypatch):
    session = StandInSession(grants=demo_grants())
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    check_grants.main([str(DEMO_PROJECT)])

    assert session.statements == [
        "USE SECONDARY ROLES NONE",
        snowflake.SESSION_QUERY,
        "use schema PIPELINE",
        snowflake.SESSION_QUERY,
        'SHOW GRANTS TO ROLE "AT_DS_TOOLKIT_ROLE"',
    ]


def test_a_session_with_no_warehouse_stops_the_command(monkeypatch):
    session = StandInSession(grants=demo_grants(), warehouse=None)
    monkeypatch.setattr(snowflake, "Session", stand_in_session_class(session))

    with pytest.raises(ValueError, match="The session has no warehouse"):
        check_grants.main([str(DEMO_PROJECT)])
