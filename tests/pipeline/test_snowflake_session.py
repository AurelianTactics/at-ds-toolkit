"""The session check of the Snowflake module, and the names every read and write passes, with no connection.

CI has no connection (ADR 0005), so the Snowflake module's own functions
are handed the stand-in session of ``tests/data/pipeline_snowflake.py``,
which records each statement sent and answers as Snowflake does in what
these tests check. Which role and secondary roles a real job's session has
is proved in the account (docs/pipeline/jobs.md).
"""

import pytest

from at_ds_toolkit.pipeline import snowflake

from data.pipeline_snowflake import StandInSession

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
