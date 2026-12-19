# The role's grants: the handover to the tech team

In an enterprise account the user does not set up the role the training pipeline runs as: a tech team does. This page and one SQL script, [`scripts/snowflake_role_grants.sql`](../../scripts/snowflake_role_grants.sql), are what the user sends them. The script creates the role and grants it what the pipeline needs; this page says what the role is for, how to run the script, what the role must never be given, and the extras the user may ask for.

**The script has not been run in any account.** Its first run by the tech team is its test. Not yet proven: that Snowflake accepts `IDENTIFIER()` in every statement of it, and that a session variable may be set from two others, as step 1 sets the data science schema; which role may run it in the enterprise account.

For a personal account and the demo, the setup wizard makes the role, the database and schema, the warehouse and the compute pool itself, as ACCOUNTADMIN (see [What to set up](proving-job.md#what-to-set-up)). This page is for an account where none of that is the user's to make.

## What the role is for

The pipeline runs as one role. It reads the named source tables and nothing else of the source database, and it writes only in one schema of the data science database: its tables, its Snowflake stage, its jobs, its Snowflake experiment and its models.

**The grants are the barrier** ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)). Whatever code runs as the role, a careless edit to a project's `functions.py`, a pull's SQL or the toolkit itself among it, can do only what the role may do. Every check the toolkit makes itself is a job rule (see [Job rules](jobs.md#job-rules)): a second line that stops a mistake early, never the reason a job is safe. So a source table stays unchanged because the role may only select from it, not because the toolkit's SQL rule refuses anything but a select.

## What the role is given

| Grant | On | What it is for |
| --- | --- | --- |
| USAGE | the source database, and each schema of it that holds a source table | to reach the source tables |
| SELECT | each source table or view, by name | the pull's SQL reads it |
| USAGE | the data science database and one schema of it | to work in that schema |
| CREATE TABLE | that schema | the pull and the features stage write their tables |
| CREATE STAGE | that schema | a job's code is uploaded to a Snowflake stage |
| CREATE SERVICE | that schema | a job is a service |
| CREATE EXPERIMENT | that schema | an experiment logs its record to a run of a Snowflake experiment |
| CREATE MODEL | that schema | the register stage registers a model |
| USAGE | one warehouse | it runs the pull's SQL and the submit command's queries |
| USAGE, MONITOR | one compute pool | the jobs run on it; MONITOR lets the role see the pool and what runs on it |

The role is given to one user, the user who runs the pipeline. It owns what it makes in the data science schema, as Snowflake gives OWNERSHIP of an object to the role that creates it.

There is no grant on all tables or on future tables of a source schema: a new source table is readable only once someone has decided so and added its line.

## What the role must never be given

The script ends with the same list:

- any privilege but USAGE and SELECT on the source database, its schemas, its tables or its views;
- OWNERSHIP of any schema or database, the data science schema and database among them;
- CREATE SCHEMA or CREATE DATABASE;
- CREATE VIEW, CREATE PROCEDURE, CREATE FUNCTION, CREATE TASK, CREATE STREAM or CREATE PIPE;
- any integration;
- MANAGE GRANTS;
- any other role: a row of the result with ROLE in its granted_on column is a role granted to this one.

Each of them would let code run as the role write outside the data science schema, keep running after a job ends, or widen its own grants.

## How to run the script

The tech team runs it once, in a Snowsight worksheet, as a role that may create a role and grant on the objects it names, such as SECURITYADMIN. It creates the role and grants to it, and creates nothing else: the source database, the data science database and its schema, the warehouse and the compute pool must be there already.

1. **Set the names in step 1**, each once: the role to create, the user to give it to, the source database, the data science database and the one schema of it the pipeline writes in, the warehouse and the compute pool. Nothing below step 1 repeats a name, but step 3's lines.
2. **Write step 3's lines**, in place of the three example lines: one USAGE line for each schema of the source database that holds a source table, and one SELECT line for each source table or view the pull's SQL reads, each named in full, starting with the source database.
3. **Run the whole worksheet.** Every statement is safe to run again, so after a change the tech team runs it all again.
4. **Read the result of the last statement**, `SHOW GRANTS TO ROLE`, against the list above. On a first run it holds the grants of steps 3 to 5 and nothing more; later it also holds OWNERSHIP of what the role has made in the data science schema.

The user then names the role in the connection of their connection file, with the warehouse and the data science database (see [The session check](jobs.md#the-session-check)), and names the data science database, its schema, the source database and the compute pool in the project settings (see [Project settings](settings.md#project-settings)).

After the run, the user checks that the role holds what the project needs and nothing more with the `check_grants` command (see [Check the grants](#check-the-grants)).

## Check the grants

The user runs one command from the repo root, with a project folder and, when it is not the default one, the connection of their connection file:

```bash
uv run python scripts/check_grants.py projects/customer_churn --connection at_ds_toolkit
```

It runs every job rule on the project folder first, as `check_project` does, then connects, which checks the session (see [The session check](jobs.md#the-session-check)). Then it runs the grant check, a job rule like the others ([ADR 0008](../adr/0008-grants-are-the-barrier-job-rules-the-second-line.md)): it works out what the project needs from the project settings, the session's warehouse and the tables of the pull's SQL, reads the rows of `SHOW GRANTS TO ROLE` for the session's role, and prints:

- one line for each grant the project needs that the role lacks, such as `Missing grant: SELECT on table or view DEVELOP.SALES.CUSTOMERS.`: the grants of [What the role is given](#what-the-role-is-given), with USAGE on the database and schema of each table the pull's SQL reads and SELECT on the table. A table the role made itself, and so owns, needs no SELECT;
- one line for each grant the role holds beyond the list, with why, such as `Beyond the list: USAGE on role ANALYST: a role granted to this one, and the role must be given no other role.` Beyond the list: any privilege but USAGE and SELECT on the source database or anything in it; any privilege on the data science schema beyond USAGE and the five CREATE privileges; OWNERSHIP of a schema or a database; any role granted to this one; anything else in the data science database but USAGE on it; any privilege on the warehouse but USAGE, or on the compute pool but USAGE and MONITOR; and any grant on an object outside the two databases, the warehouse and the compute pool. OWNERSHIP of a table, Snowflake stage, job, Snowflake experiment or model in the data science schema is not reported: the role owns what it makes there.

It ends with one line: that the role holds what the project needs, and nothing more, or the counts of grants missing and beyond the list, and then it fails. It refuses a session with no warehouse, as a pull's SQL runs on the session's warehouse. It changes nothing in Snowflake: past the statements of connecting, the session check's two and the `use schema`, it sends two statements, both of which read: the session query again, for the role and the warehouse, and the `SHOW GRANTS TO ROLE`, with the role named as a quoted identifier. The user sends each line to the tech team.

The submit command runs the same grant check before every job, right after its session check: a grant beyond the list stops it with each line, and a missing grant is only printed. There it sends one statement, the `SHOW GRANTS TO ROLE`, as the submit command reads the role and the warehouse anyway (see [The grant check at submit](jobs.md#the-grant-check-at-submit)).

**In the demo project the source database is the data science database**: its project settings name `AT_DS_TOOLKIT` as both `source_database` and `database`. So on the demo any USAGE or SELECT on that database or anything in it is on the list, as USAGE and SELECT anywhere in the source database are. In an enterprise account, where the two databases differ, the data science database has on the list only USAGE on it, the agreed grants on its schema, and USAGE and SELECT on what a pull reads in it.

The grant check is two plain functions of the job rules module, `project_needs` and `grant_lines`, tested on hand-built grant rows and the demo project in `tests/pipeline/test_grant_check.py`, with no connection; the command is tested in `tests/test_check_grants.py` against the stand-in session. Not yet proven in the account: the shape of a row of `SHOW GRANTS TO ROLE` for a compute pool, a Snowflake experiment and a model, which the check reads as `COMPUTE_POOL`, `EXPERIMENT` and `MODEL` in its `granted_on` column, and a job as `SERVICE`.

## Adding a source table later

Two lines, run by the tech team as the same role that ran the script, with the role's name in place of `DS_TOOLKIT_DEVELOP_ROLE`:

```sql
GRANT USAGE  ON SCHEMA DEVELOP.MARKETING            TO ROLE DS_TOOLKIT_DEVELOP_ROLE;  -- only for a schema not granted yet
GRANT SELECT ON TABLE  DEVELOP.MARKETING.CAMPAIGNS  TO ROLE DS_TOOLKIT_DEVELOP_ROLE;  -- ON VIEW for a view
```

Add the same two lines to step 3 of the user's copy of the script, so that a rerun keeps them. A table in a schema already granted needs only the SELECT line.

## A second source environment

There is one role, one schema of the data science database and one connection for each source environment, such as DEVELOP and PRODUCTION. Only DEVELOP's are made now.

To add PRODUCTION, the tech team runs the script again with other names in step 1 and its own step 3: a second role, such as `DS_TOOLKIT_PRODUCTION_ROLE`, the source database `PRODUCTION`, and a second schema of the data science database, such as `DS_TOOLKIT_PRODUCTION`, which must be there already. The warehouse and the compute pool may be the same as DEVELOP's. The user adds a second connection to the connection file, naming the second role, and a project names the second schema and source database in its project settings. One role never reads both source databases, so a job's role decides which one it reads. The session check runs `USE SECONDARY ROLES NONE`, so a user who holds both roles still runs a job with the grants of one.

## The extras

Each extra below is an option the user may ask the tech team for. **The toolkit relies on none of them**: if the tech team refuses one, nothing changes, and the role's grants above are still the barrier.

| Extra | What it adds | What it costs |
| --- | --- | --- |
| A dedicated user that holds only this role and signs in with a key pair | No other role can be reached from the pipeline's sign-in, so neither a `USE ROLE` nor a secondary role widens what a job may do. The toolkit's own stand-in is the session check, which switches secondary roles off and refuses a job whose role is not the one expected. | A second user for the tech team to manage, and a private key the user keeps on their machine and the tech team rotates. |
| Source access through views the tech team owns, with masking policies on PII columns | The role reads only the columns and rows the views give, and a PII column comes back masked: the raw values never reach a job. | The tech team writes and keeps the views and the policies. A pull's SQL names the views, and each new column it needs is a request to the tech team. |
| A managed-access schema with no retention | Only the schema's owner may grant on what is in it, so the role cannot grant its own tables to another role, though it owns them. With a retention of 0 days, the rows of a dropped or replaced table are gone at once rather than kept for Time Travel. | The tech team makes or alters the schema, as the script makes none. A table dropped by mistake cannot be brought back, only pulled again. |
| A dedicated warehouse with a statement timeout and a resource monitor | A pull's SQL that runs too long is stopped, and the warehouse's credits are capped and seen apart from other work. | A warehouse for the tech team to make and pay for, and a resource monitor, which only ACCOUNTADMIN makes. A timeout set too low stops a long pull. The monitor caps the warehouse only, not the compute pool the jobs run on. |
| Access to the account's access history, for the audit query below | A record, after the fact, of every table the role read and every object it wrote or changed. | The access history holds every query of the account, so the tech team may not give it. It needs Enterprise Edition or higher. |

## The audit query

The query below lists every object the role read and every object it wrote or changed, over a span of days, from the account's access history. It shows that the role read only the named source tables and wrote only in the data science schema. The toolkit never runs it; the user runs it in a Snowsight worksheet.

**The access it needs**, an extra the tech team may not give: the database role `SNOWFLAKE.GOVERNANCE_VIEWER`, or IMPORTED PRIVILEGES on the `SNOWFLAKE` database, which give the views `ACCOUNT_USAGE.ACCESS_HISTORY` and `ACCOUNT_USAGE.QUERY_HISTORY`, on Enterprise Edition or higher. It is given to another role the user holds, never to the pipeline's role: on that role it would be a grant beyond the list. The access history lags by up to three hours and keeps a year.

```sql
SET toolkit_role = 'DS_TOOLKIT_DEVELOP_ROLE';  -- the pipeline's role
SET days         = 30;                         -- how many days back to look

WITH role_queries AS (
    SELECT query_id
    FROM snowflake.account_usage.query_history
    WHERE role_name = $toolkit_role
      AND start_time >= DATEADD(day, -$days, CURRENT_TIMESTAMP())
),
accesses AS (
    SELECT 'read' AS access, accessed.value:"objectDomain"::string AS object_domain,
           accessed.value:"objectName"::string AS object_name, history.query_start_time
    FROM snowflake.account_usage.access_history AS history
    JOIN role_queries USING (query_id),
    LATERAL FLATTEN(input => history.direct_objects_accessed) AS accessed
    UNION ALL
    SELECT 'written', accessed.value:"objectDomain"::string, accessed.value:"objectName"::string,
           history.query_start_time
    FROM snowflake.account_usage.access_history AS history
    JOIN role_queries USING (query_id),
    LATERAL FLATTEN(input => history.objects_modified) AS accessed
    UNION ALL
    SELECT 'changed', history.object_modified_by_ddl:"objectDomain"::string,
           history.object_modified_by_ddl:"objectName"::string, history.query_start_time
    FROM snowflake.account_usage.access_history AS history
    JOIN role_queries USING (query_id)
    WHERE history.object_modified_by_ddl IS NOT NULL
)
SELECT access, object_domain, object_name, COUNT(*) AS queries,
       MIN(query_start_time) AS first_time, MAX(query_start_time) AS last_time
FROM accesses
GROUP BY access, object_domain, object_name
ORDER BY access, object_name;
```

Each row is one object and one kind of access: `read`, a table or view the role's queries named; `written`, a table the role's queries wrote rows to; `changed`, an object the role created, altered or dropped. Every `read` row should be a source table or a table of the data science schema, and every `written` and `changed` row should be in the data science schema. Not yet run in any account.
