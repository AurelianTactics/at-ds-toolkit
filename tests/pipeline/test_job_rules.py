"""The plain rules of running a stage as a Snowflake job, which the job entry and the submit command share.

The job entry's and the submit command's own tests run these rules through
the scripts (tests/test_pipeline_job.py, tests/test_pipeline_table_jobs.py);
these call them directly, with no connection.
"""

from pathlib import Path

import pytest

from at_ds_toolkit.pipeline.job_rules import check_end_to_end_settings, check_overwrite, settings_count_fault

DEMO_PROJECT = Path(__file__).parent.parent.parent / "projects" / "customer_churn"


@pytest.mark.parametrize(
    ("exists", "overwrite", "stops"),
    [(False, False, False), (False, True, False), (True, True, False), (True, False, True)],
)
def test_a_stage_stops_only_when_its_table_exists_and_overwrite_is_not_true(exists, overwrite, stops):
    if stops:
        with pytest.raises(ValueError, match=r"^The table T already exists"):
            check_overwrite("T", exists, overwrite)
    else:
        check_overwrite("T", exists, overwrite)


def test_an_end_to_end_run_takes_three_settings_files_and_any_other_stage_one():
    assert settings_count_fault("end_to_end", ["features.yaml", "experiments/base.yaml"]) is None
    assert settings_count_fault("experiment", []) is None
    assert settings_count_fault("end_to_end", ["features.yaml"]) == (
        "the end_to_end stage takes three settings files: the pull's, the features' and the experiment's"
    )
    assert settings_count_fault("pull", ["features.yaml"]) == "the pull stage takes one settings file"


def test_the_demo_projects_three_settings_files_pass_the_end_to_end_check():
    check_end_to_end_settings(DEMO_PROJECT, ["pull.yaml", "features.yaml", "experiments/base.yaml"])
