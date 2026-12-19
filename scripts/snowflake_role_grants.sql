-- The grants of the role the training pipeline runs as, for one source environment.
--
-- For the tech team to run once, in a Snowsight worksheet, as a role that may create a role and grant on the
-- objects named below, such as SECURITYADMIN. Run it again after a change: every statement is safe to repeat.
--
-- What the role is for: it reads the named source tables and nothing else of the source database, and it
-- writes only in one schema of the data science database. These grants are the barrier; every check the
-- toolkit makes itself is a second line behind them.
--
-- The script creates the role and grants to it. It creates nothing else: the source database, the data
-- science database and its schema, the warehouse and the compute pool are there already.
--
-- Not yet run in any account: its first run is its test. If a statement fails, the names in step 1 are the
-- first thing to check.
--
-- The page that goes with it, for the tech team and the user: docs/pipeline/grants.md.


-- 1. The names. Set each once here; nothing below this step repeats a name but step 3's lines.

SET toolkit_role             = 'DS_TOOLKIT_DEVELOP_ROLE';    -- the role this script creates
SET toolkit_user             = 'JANE_DOE';                   -- the user who runs the pipeline
SET source_database          = 'DEVELOP';                    -- the database of the source tables
SET data_science_db          = 'DATA_SCIENCE';               -- the data science database
SET data_science_schema_name = 'DS_TOOLKIT';                 -- the one schema of it the pipeline writes in
SET toolkit_warehouse        = 'DS_TOOLKIT_WH';              -- the warehouse that runs the pull's SQL
SET toolkit_pool             = 'DS_TOOLKIT_POOL';            -- the compute pool the jobs run on

-- That schema as database.schema, made from the two names above.
SET data_science_schema      = $data_science_db || '.' || $data_science_schema_name;


-- 2. The role, given to the one user.

CREATE ROLE IF NOT EXISTS IDENTIFIER($toolkit_role);
GRANT ROLE IDENTIFIER($toolkit_role) TO USER IDENTIFIER($toolkit_user);


-- 3. The source tables: read only.
--
-- USAGE on the database and on each schema that holds a source table, then SELECT on each source table or
-- view by name. Write one USAGE line per schema and one SELECT line per table, each named in full, starting
-- with the database set as source_database in step 1: replace the three example lines. Never a grant on ALL
-- TABLES or on FUTURE TABLES, and never any privilege but USAGE and SELECT.

GRANT USAGE ON DATABASE IDENTIFIER($source_database) TO ROLE IDENTIFIER($toolkit_role);

GRANT USAGE  ON SCHEMA DEVELOP.SALES              TO ROLE IDENTIFIER($toolkit_role);
GRANT SELECT ON TABLE  DEVELOP.SALES.CUSTOMERS    TO ROLE IDENTIFIER($toolkit_role);
GRANT SELECT ON VIEW   DEVELOP.SALES.ORDERS_VIEW  TO ROLE IDENTIFIER($toolkit_role);


-- 4. The data science database: one schema to write in.
--
-- What a job makes there: a job is a service, its code goes to a stage, the pull and the features stage each
-- write a table, an experiment logs to an experiment, and the register stage makes a model.

GRANT USAGE ON DATABASE IDENTIFIER($data_science_db) TO ROLE IDENTIFIER($toolkit_role);
GRANT USAGE ON SCHEMA IDENTIFIER($data_science_schema) TO ROLE IDENTIFIER($toolkit_role);
GRANT CREATE TABLE, CREATE STAGE, CREATE SERVICE, CREATE EXPERIMENT, CREATE MODEL
  ON SCHEMA IDENTIFIER($data_science_schema) TO ROLE IDENTIFIER($toolkit_role);


-- 5. The compute: one warehouse and one compute pool.

GRANT USAGE ON WAREHOUSE IDENTIFIER($toolkit_warehouse) TO ROLE IDENTIFIER($toolkit_role);
GRANT USAGE, MONITOR ON COMPUTE POOL IDENTIFIER($toolkit_pool) TO ROLE IDENTIFIER($toolkit_role);


-- 6. What the role now holds. Read the result against the list below it.

SHOW GRANTS TO ROLE IDENTIFIER($toolkit_role);

-- The result should hold the grants of steps 3 to 5, OWNERSHIP of whatever the role itself has made in the
-- data science schema, and nothing more.
--
-- Never grant this role:
--   - any privilege but USAGE and SELECT on the source database, its schemas, its tables or its views;
--   - OWNERSHIP of any schema or database, the data science schema and database among them;
--   - CREATE SCHEMA or CREATE DATABASE;
--   - CREATE VIEW, CREATE PROCEDURE, CREATE FUNCTION, CREATE TASK, CREATE STREAM or CREATE PIPE;
--   - any integration;
--   - MANAGE GRANTS;
--   - any other role: a row of the result with ROLE in its granted_on column is a role granted to this one.
