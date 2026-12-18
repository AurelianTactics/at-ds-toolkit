-- The demo project's pull: every column of the customer-churn demo data, as data/customer_churn.csv holds it.
-- The pull settings (pull.yaml) name this file. In the tests the demo csv stands in for its result.
-- Every table is named in full, DATABASE.SCHEMA.TABLE: here the demo csv, loaded once into the project's database
-- and schema (project.yaml) as CUSTOMER_CHURN_RAW. Change the names to yours if you named them otherwise.
select *
from AT_DS_TOOLKIT.PIPELINE.CUSTOMER_CHURN_RAW
