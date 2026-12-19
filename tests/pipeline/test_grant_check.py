"""The grant check: what a project needs of its role, and the grants a role holds read against it, with no connection.

The grant rows are built by hand in the shape ``SHOW GRANTS TO ROLE`` gives
them, one dict per row, with the names of scripts/snowflake_role_grants.sql.
The check_grants command itself is tested in tests/test_check_grants.py.
"""

import shutil
from pathlib import Path

import pytest
import yaml

from at_ds_toolkit.pipeline.job_rules import grant_lines, project_needs

REPO_DIR = Path(__file__).parent.parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"

# What a project of the grants script needs: its two databases, its schema named in full, warehouse and compute pool,
# and the two source tables its pull's SQL reads.
NEEDS = {
    "source_database": "DEVELOP",
    "database": "DATA_SCIENCE",
    "schema": "DATA_SCIENCE.DS_TOOLKIT",
    "warehouse": "DS_TOOLKIT_WH",
    "compute_pool": "DS_TOOLKIT_POOL",
    "tables": ["DEVELOP.SALES.CUSTOMERS", "DEVELOP.SALES.ORDERS_VIEW"],
}


def grant(privilege: str, granted_on: str, name: str) -> dict:
    """One row of ``SHOW GRANTS TO ROLE``, as a dict, granted to the role of the grants script."""
    return {
        "created_on": "2026-12-18 09:30:00.000 -0800",
        "privilege": privilege,
        "granted_on": granted_on,
        "name": name,
        "granted_to": "ROLE",
        "grantee_name": "DS_TOOLKIT_DEVELOP_ROLE",
        "grant_option": "false",
        "granted_by": "SECURITYADMIN",
    }


def agreed_grants() -> list[dict]:
    """The rows of ``SHOW GRANTS TO ROLE`` after the grants script ran, as it is written."""
    return [
        grant("USAGE", "DATABASE", "DEVELOP"),
        grant("USAGE", "SCHEMA", "DEVELOP.SALES"),
        grant("SELECT", "TABLE", "DEVELOP.SALES.CUSTOMERS"),
        grant("SELECT", "VIEW", "DEVELOP.SALES.ORDERS_VIEW"),
        grant("USAGE", "DATABASE", "DATA_SCIENCE"),
        grant("USAGE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
        grant("CREATE TABLE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
        grant("CREATE STAGE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
        grant("CREATE SERVICE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
        grant("CREATE EXPERIMENT", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
        grant("CREATE MODEL", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
        grant("USAGE", "WAREHOUSE", "DS_TOOLKIT_WH"),
        grant("USAGE", "COMPUTE_POOL", "DS_TOOLKIT_POOL"),
        grant("MONITOR", "COMPUTE_POOL", "DS_TOOLKIT_POOL"),
    ]


def test_the_agreed_grants_give_no_line():
    assert grant_lines(agreed_grants(), NEEDS) == ([], [])


@pytest.mark.parametrize(
    ("left_out", "line"),
    [
        (grant("USAGE", "DATABASE", "DEVELOP"), "Missing grant: USAGE on database DEVELOP."),
        (grant("USAGE", "SCHEMA", "DEVELOP.SALES"), "Missing grant: USAGE on schema DEVELOP.SALES."),
        (
            grant("SELECT", "TABLE", "DEVELOP.SALES.CUSTOMERS"),
            "Missing grant: SELECT on table or view DEVELOP.SALES.CUSTOMERS.",
        ),
        (
            grant("SELECT", "VIEW", "DEVELOP.SALES.ORDERS_VIEW"),
            "Missing grant: SELECT on table or view DEVELOP.SALES.ORDERS_VIEW.",
        ),
        (grant("USAGE", "DATABASE", "DATA_SCIENCE"), "Missing grant: USAGE on database DATA_SCIENCE."),
        (
            grant("USAGE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            "Missing grant: USAGE on schema DATA_SCIENCE.DS_TOOLKIT.",
        ),
        (
            grant("CREATE TABLE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            "Missing grant: CREATE TABLE on schema DATA_SCIENCE.DS_TOOLKIT.",
        ),
        (
            grant("CREATE STAGE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            "Missing grant: CREATE STAGE on schema DATA_SCIENCE.DS_TOOLKIT.",
        ),
        (
            grant("CREATE SERVICE", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            "Missing grant: CREATE SERVICE on schema DATA_SCIENCE.DS_TOOLKIT.",
        ),
        (
            grant("CREATE EXPERIMENT", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            "Missing grant: CREATE EXPERIMENT on schema DATA_SCIENCE.DS_TOOLKIT.",
        ),
        (
            grant("CREATE MODEL", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            "Missing grant: CREATE MODEL on schema DATA_SCIENCE.DS_TOOLKIT.",
        ),
        (grant("USAGE", "WAREHOUSE", "DS_TOOLKIT_WH"), "Missing grant: USAGE on warehouse DS_TOOLKIT_WH."),
        (grant("USAGE", "COMPUTE_POOL", "DS_TOOLKIT_POOL"), "Missing grant: USAGE on compute pool DS_TOOLKIT_POOL."),
        (
            grant("MONITOR", "COMPUTE_POOL", "DS_TOOLKIT_POOL"),
            "Missing grant: MONITOR on compute pool DS_TOOLKIT_POOL.",
        ),
    ],
)
def test_each_grant_left_out_gives_its_missing_line(left_out, line):
    grants = [row for row in agreed_grants() if row != left_out]
    assert len(grants) == len(agreed_grants()) - 1

    assert grant_lines(grants, NEEDS) == ([line], [])


def test_no_grant_at_all_gives_every_missing_line_in_the_order_of_the_grants_script():
    missing, beyond = grant_lines([], NEEDS)

    assert beyond == []
    assert missing[0] == "Missing grant: USAGE on database DEVELOP."
    assert missing[-1] == "Missing grant: MONITOR on compute pool DS_TOOLKIT_POOL."
    assert len(missing) == 14


@pytest.mark.parametrize(
    ("extra", "line"),
    [
        (
            grant("INSERT", "TABLE", "DEVELOP.SALES.CUSTOMERS"),
            (
                "Beyond the list: INSERT on table DEVELOP.SALES.CUSTOMERS: "
                "on the source database and anything in it the role holds only USAGE and SELECT."
            ),
        ),
        (
            grant("CREATE TABLE", "SCHEMA", "DEVELOP.SALES"),
            (
                "Beyond the list: CREATE TABLE on schema DEVELOP.SALES: "
                "on the source database and anything in it the role holds only USAGE and SELECT."
            ),
        ),
        (
            grant("OWNERSHIP", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            (
                "Beyond the list: OWNERSHIP on schema DATA_SCIENCE.DS_TOOLKIT: "
                "the role must own no schema and no database."
            ),
        ),
        (
            grant("OWNERSHIP", "DATABASE", "DEVELOP"),
            "Beyond the list: OWNERSHIP on database DEVELOP: the role must own no schema and no database.",
        ),
        (
            grant("CREATE VIEW", "SCHEMA", "DATA_SCIENCE.DS_TOOLKIT"),
            (
                "Beyond the list: CREATE VIEW on schema DATA_SCIENCE.DS_TOOLKIT: on the data science schema the role "
                "holds only USAGE, CREATE TABLE, CREATE STAGE, CREATE SERVICE, CREATE EXPERIMENT, CREATE MODEL, and owns "
                "only the tables, Snowflake stages, jobs, Snowflake experiments and models it makes."
            ),
        ),
        (
            grant("OWNERSHIP", "VIEW", "DATA_SCIENCE.DS_TOOLKIT.CHURN_VIEW"),
            (
                "Beyond the list: OWNERSHIP on view DATA_SCIENCE.DS_TOOLKIT.CHURN_VIEW: on the data science schema the "
                "role holds only USAGE, CREATE TABLE, CREATE STAGE, CREATE SERVICE, CREATE EXPERIMENT, CREATE MODEL, and "
                "owns only the tables, Snowflake stages, jobs, Snowflake experiments and models it makes."
            ),
        ),
        (
            grant("CREATE SCHEMA", "DATABASE", "DATA_SCIENCE"),
            (
                "Beyond the list: CREATE SCHEMA on database DATA_SCIENCE: in the data science database the role holds "
                "only USAGE on it and the agreed grants on DATA_SCIENCE.DS_TOOLKIT."
            ),
        ),
        (
            grant("USAGE", "ROLE", "ANALYST"),
            (
                "Beyond the list: USAGE on role ANALYST: a role granted to this one, and the role must be given no "
                "other role."
            ),
        ),
        (
            grant("USAGE", "DATABASE", "PRODUCTION"),
            (
                "Beyond the list: USAGE on database PRODUCTION: an object outside the source database, the data science "
                "database, the warehouse and the compute pool."
            ),
        ),
        (
            grant("SELECT", "TABLE", "PRODUCTION.SALES.CUSTOMERS"),
            (
                "Beyond the list: SELECT on table PRODUCTION.SALES.CUSTOMERS: an object outside the source database, "
                "the data science database, the warehouse and the compute pool."
            ),
        ),
        (
            grant("MANAGE GRANTS", "ACCOUNT", "MY_ACCOUNT"),
            (
                "Beyond the list: MANAGE GRANTS on account MY_ACCOUNT: an object outside the source database, the data "
                "science database, the warehouse and the compute pool."
            ),
        ),
        (
            grant("USAGE", "INTEGRATION", "S3_INTEGRATION"),
            (
                "Beyond the list: USAGE on integration S3_INTEGRATION: an object outside the source database, the data "
                "science database, the warehouse and the compute pool."
            ),
        ),
        (
            grant("USAGE", "WAREHOUSE", "BIG_WH"),
            (
                "Beyond the list: USAGE on warehouse BIG_WH: an object outside the source database, the data science "
                "database, the warehouse and the compute pool."
            ),
        ),
        (
            grant("OPERATE", "WAREHOUSE", "DS_TOOLKIT_WH"),
            "Beyond the list: OPERATE on warehouse DS_TOOLKIT_WH: on the warehouse the role holds only USAGE.",
        ),
        (
            grant("OPERATE", "COMPUTE_POOL", "DS_TOOLKIT_POOL"),
            (
                "Beyond the list: OPERATE on compute pool DS_TOOLKIT_POOL: "
                "on the compute pool the role holds only USAGE and MONITOR."
            ),
        ),
    ],
)
def test_each_kind_of_extra_grant_gives_its_line(extra, line):
    assert grant_lines([*agreed_grants(), extra], NEEDS) == ([], [line])


@pytest.mark.parametrize("kind", ["TABLE", "STAGE", "SERVICE", "EXPERIMENT", "MODEL"])
def test_ownership_of_what_the_role_makes_in_the_data_science_schema_gives_no_line(kind):
    owned = grant("OWNERSHIP", kind, "DATA_SCIENCE.DS_TOOLKIT.CUSTOMER_CHURN")

    assert grant_lines([*agreed_grants(), owned], NEEDS) == ([], [])


def test_ownership_of_a_table_in_another_schema_of_the_data_science_database_gives_its_line():
    owned = grant("OWNERSHIP", "TABLE", "DATA_SCIENCE.OTHER.CUSTOMER_CHURN")

    assert grant_lines([*agreed_grants(), owned], NEEDS) == (
        [],
        [
            (
                "Beyond the list: OWNERSHIP on table DATA_SCIENCE.OTHER.CUSTOMER_CHURN: in the data science database the "
                "role holds only USAGE on it and the agreed grants on DATA_SCIENCE.DS_TOOLKIT."
            )
        ],
    )


@pytest.mark.parametrize(
    ("extra", "line"),
    [
        (
            grant("USAGE", "ROLE", "DEVELOP"),
            "Beyond the list: USAGE on role DEVELOP: a role granted to this one, and the role must be given no other role.",
        ),
        (
            grant("USAGE", "WAREHOUSE", "DEVELOP"),
            (
                "Beyond the list: USAGE on warehouse DEVELOP: an object outside the source database, the data science "
                "database, the warehouse and the compute pool."
            ),
        ),
    ],
)
def test_a_role_or_warehouse_named_as_the_source_database_is_beyond_the_list(extra, line):
    assert grant_lines([*agreed_grants(), extra], NEEDS) == ([], [line])


def test_a_role_named_as_the_database_of_a_table_the_pull_reads_is_beyond_the_list():
    needs = NEEDS | {"tables": ["DATA_SCIENCE.SHARED.CALENDAR"]}
    grants = [row for row in agreed_grants() if not row["name"].startswith("DEVELOP.")]
    grants += [
        grant("USAGE", "SCHEMA", "DATA_SCIENCE.SHARED"),
        grant("SELECT", "TABLE", "DATA_SCIENCE.SHARED.CALENDAR"),
        grant("USAGE", "ROLE", "DATA_SCIENCE.SHARED"),
    ]

    assert grant_lines(grants, needs) == (
        [],
        [
            (
                "Beyond the list: USAGE on role DATA_SCIENCE.SHARED: a role granted to this one, and the role must be "
                "given no other role."
            )
        ],
    )


def test_usage_and_select_on_another_source_table_give_no_line():
    more = [grant("USAGE", "SCHEMA", "DEVELOP.FINANCE"), grant("SELECT", "TABLE", "DEVELOP.FINANCE.INVOICES")]

    assert grant_lines([*agreed_grants(), *more], NEEDS) == ([], [])


def test_a_name_in_double_quotes_and_a_privilege_in_lower_case_are_read_as_the_same_grant():
    grants = [row for row in agreed_grants() if row["name"] != "DEVELOP.SALES.CUSTOMERS"]
    grants.append(grant("select", "TABLE", '"DEVELOP"."SALES"."CUSTOMERS"'))

    assert grant_lines(grants, NEEDS) == ([], [])


def test_a_table_the_role_owns_needs_no_select():
    needs = NEEDS | {"tables": ["DATA_SCIENCE.DS_TOOLKIT.CUSTOMER_CHURN_RAW"]}
    grants = [row for row in agreed_grants() if not row["name"].startswith("DEVELOP.")]
    grants += [
        grant("USAGE", "DATABASE", "DEVELOP"),
        grant("OWNERSHIP", "TABLE", "DATA_SCIENCE.DS_TOOLKIT.CUSTOMER_CHURN_RAW"),
    ]

    assert grant_lines(grants, needs) == ([], [])


def test_a_table_the_pull_reads_in_another_schema_of_the_data_science_database_is_needed_and_not_beyond():
    needs = NEEDS | {"tables": ["DATA_SCIENCE.SHARED.CALENDAR"]}
    grants = [row for row in agreed_grants() if not row["name"].startswith("DEVELOP.")]
    grants += [
        grant("USAGE", "SCHEMA", "DATA_SCIENCE.SHARED"),
        grant("SELECT", "TABLE", "DATA_SCIENCE.SHARED.CALENDAR"),
    ]

    assert grant_lines(grants, needs) == ([], [])


# --- what a project needs ---------------------------------------------------------


def test_the_demo_project_needs_its_settings_names_the_warehouse_and_the_table_its_pull_reads():
    assert project_needs(DEMO_PROJECT, "AT_DS_TOOLKIT_WH") == {
        "source_database": "AT_DS_TOOLKIT",
        "database": "AT_DS_TOOLKIT",
        "schema": "AT_DS_TOOLKIT.PIPELINE",
        "warehouse": "AT_DS_TOOLKIT_WH",
        "compute_pool": "AT_DS_TOOLKIT_POOL",
        "tables": ["AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW"],
    }


def test_the_setup_wizards_grants_with_the_demo_table_the_role_loaded_lack_only_create_model():
    # The grants scripts/setup_snowflake.sh gives the demo role, which has no CREATE MODEL, and the demo csv's table.
    needs = project_needs(DEMO_PROJECT, "AT_DS_TOOLKIT_WH")
    schema_privileges = ["CREATE SERVICE", "CREATE STAGE", "CREATE TABLE", "CREATE EXPERIMENT"]
    grants = [
        grant("USAGE", "WAREHOUSE", "AT_DS_TOOLKIT_WH"),
        grant("USAGE", "DATABASE", "AT_DS_TOOLKIT"),
        grant("USAGE", "SCHEMA", "AT_DS_TOOLKIT.PIPELINE"),
        *[grant(privilege, "SCHEMA", "AT_DS_TOOLKIT.PIPELINE") for privilege in schema_privileges],
        grant("USAGE", "COMPUTE_POOL", "AT_DS_TOOLKIT_POOL"),
        grant("MONITOR", "COMPUTE_POOL", "AT_DS_TOOLKIT_POOL"),
        grant("OWNERSHIP", "TABLE", "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW"),
    ]

    assert grant_lines(grants, needs) == (["Missing grant: CREATE MODEL on schema AT_DS_TOOLKIT.PIPELINE."], [])


def test_a_project_needs_every_table_of_every_pull_once(tmp_path):
    shutil.copytree(DEMO_PROJECT, tmp_path / "project", ignore=shutil.ignore_patterns("__pycache__"))
    folder = tmp_path / "project"
    (folder / "pull_more.sql").write_text(
        "select * from at_ds_toolkit.pipeline.customer_churn_raw r join AT_DS_TOOLKIT.SALES.REGIONS g using (region)",
        encoding="utf-8",
    )
    pull = yaml.safe_load((folder / "pull.yaml").read_text(encoding="utf-8"))
    (folder / "pull_more.yaml").write_text(yaml.safe_dump(pull | {"sql": "pull_more.sql"}), encoding="utf-8")

    assert project_needs(folder, "AT_DS_TOOLKIT_WH")["tables"] == [
        "AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW",
        "AT_DS_TOOLKIT.SALES.REGIONS",
    ]


def test_a_project_needs_the_sessions_warehouse_in_upper_case():
    assert project_needs(DEMO_PROJECT, "at_ds_toolkit_wh")["warehouse"] == "AT_DS_TOOLKIT_WH"


def test_a_session_with_no_warehouse_is_refused():
    with pytest.raises(ValueError, match="The session has no warehouse"):
        project_needs(DEMO_PROJECT, None)
