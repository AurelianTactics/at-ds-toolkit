"""The register stage as the job entry, scripts/job_entry.py, runs it, with stand-ins for the Snowflake module.

CI has no Snowflake connection (ADR 0005), so the Snowflake module's
functions are replaced by stand-ins: the run's status is handed over, a
run's file is read back from a record folder an experiment wrote in the
test, a table read is recorded, and what would be registered is kept. The
job entry is loaded from its file, as the job runs it.
"""

import copy
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from snowflake.ml.model.model_signature import infer_signature

from at_ds_toolkit import pipeline
from at_ds_toolkit.pipeline.treatment import apply_treatment

from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import load_script, model_scores, read_json, run, saved_model
from data.pipeline_settings import EXPERIMENT, LOGISTIC, SCORECARD_EXPERIMENT
from data.pipeline_snowflake import StandInSession, StandInTracking

REPO_DIR = Path(__file__).parent.parent
DEMO_PROJECT = REPO_DIR / "projects" / "customer_churn"

job = load_script(REPO_DIR / "scripts" / "job_entry.py")

# The project settings the job entry is handed: the register stage reads a table in the database and schema, and the
# runs of the Snowflake experiment.
PROJECT = {"database": "AT_DS_TOOLKIT", "schema": "PIPELINE", "snowflake_experiment": "CHURN"}

REGISTER_YAML = """\
run: BASE_20261215_150427
model_name: CUSTOMER_CHURN
version_name: V1
"""

# A WoE model's experiment: the scorecard's WoE, with nothing fitted beyond the WoE tables.
WOE_EXPERIMENT = {key: value for key, value in SCORECARD_EXPERIMENT.items() if key != "scorecard"} | {
    "algorithm": "woe",
    "hyperparameters": {},
}


def project_folder(tmp_path: Path, settings_text: str = REGISTER_YAML) -> Path:
    """A project folder in tmp_path holding one register settings file, register.yaml, of settings_text."""
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "register.yaml").write_text(settings_text, encoding="utf-8")
    return folder


@pytest.fixture
def snowflake_calls(monkeypatch):
    """Replace the Snowflake module's functions the register stage calls, and return what each was called with.

    ``calls["status"]`` and ``calls["record_folder"]`` are set by a test:
    the status the run is said to have, and the record folder its files are
    read back from. download_run_file copies the file named from that
    folder into the folder it is given, as a run's file is downloaded.
    """
    calls = {"status": "FINISHED", "record_folder": None, "run_statuses": [], "downloaded": [], "read_table": []}
    calls["register_model"] = []

    def read_run_statuses(session, snowflake_experiment):
        """The run named in REGISTER_YAML with the status a test set, beside another run; or only the other run."""
        calls["run_statuses"].append(snowflake_experiment)
        names, statuses = ["TUNED_20261215_150427"], ["FINISHED"]
        if calls["status"] is not None:
            names, statuses = [*names, "BASE_20261215_150427"], [*statuses, calls["status"]]
        return pd.DataFrame({"run_name": names, "status": statuses})

    def download_run_file(session, snowflake_experiment, run_name, file_name, folder):
        calls["downloaded"].append(file_name)
        target = Path(folder) / "record" / file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(calls["record_folder"] / file_name, target)
        return target

    def read_table(session, database, schema, name):
        assert (database, schema) == (PROJECT["database"], PROJECT["schema"])
        calls["read_table"].append(name)
        return experiment_rows()

    def register_model(session, model, model_name, version_name, signature, files, code_folder, comment):
        calls["register_model"].append(
            {
                "model": model,
                "model_name": model_name,
                "version_name": version_name,
                "signature": signature,
                "files": [Path(file).name for file in files],
                "code_folder": Path(code_folder),
                "comment": comment,
            }
        )

    for name, stand_in in [
        ("read_run_statuses", read_run_statuses),
        ("download_run_file", download_run_file),
        ("read_table", read_table),
        ("register_model", register_model),
    ]:
        monkeypatch.setattr(job.snowflake, name, stand_in)
    return calls


@pytest.mark.parametrize(
    "settings", [EXPERIMENT, LOGISTIC, SCORECARD_EXPERIMENT], ids=["lightgbm", "logistic", "scorecard"]
)
def test_the_register_stage_registers_the_runs_own_fitted_model_with_its_treatment_and_the_code(
    tmp_path, snowflake_calls, settings
):
    run(tmp_path, copy.deepcopy(settings), name="record")
    snowflake_calls["record_folder"] = tmp_path / "record"

    job.run_register_job(None, PROJECT, project_folder(tmp_path), "register.yaml", tmp_path / "register")

    assert snowflake_calls["run_statuses"] == ["CHURN"]
    assert snowflake_calls["read_table"] == []
    [registered] = snowflake_calls["register_model"]
    assert (registered["model_name"], registered["version_name"]) == ("CUSTOMER_CHURN", "V1")
    assert registered["files"] == ["settings.yaml", "treatment.json"]
    assert "BASE_20261215_150427" in registered["comment"]
    assert (registered["code_folder"] / "pipeline" / "register.py").is_file()
    # The model is the run's own, not refitted: it scores treated rows exactly as the model the run saved.
    record = tmp_path / "record"
    pd.testing.assert_series_equal(
        model_scores(registered["model"], record, experiment_rows()),
        model_scores(saved_model(record), record, experiment_rows()),
    )


def test_a_calibrated_runs_calibrated_model_is_registered_with_its_settings_and_treatment_only(
    tmp_path, snowflake_calls
):
    run(tmp_path, EXPERIMENT | {"calibrate": True}, name="record")
    snowflake_calls["record_folder"] = tmp_path / "record"

    job.run_register_job(None, PROJECT, project_folder(tmp_path), "register.yaml", tmp_path / "register")

    [registered] = snowflake_calls["register_model"]
    assert snowflake_calls["downloaded"] == ["settings.yaml", "run_facts.yaml", "model.pkl", "treatment.json"]
    assert registered["files"] == ["settings.yaml", "treatment.json"]
    # The model registered is the calibrated model the run saved: it scores treated rows with calibrated chances.
    record = tmp_path / "record"
    pd.testing.assert_series_equal(
        model_scores(registered["model"], record, experiment_rows()),
        model_scores(saved_model(record), record, experiment_rows()),
    )


@pytest.fixture(scope="module")
def demo_table() -> pd.DataFrame:
    """The table the demo project's experiments read: the demo csv after the pull's treatment and the features stage."""
    df = pd.read_csv(
        REPO_DIR / "data" / "customer_churn.csv",
        converters={"plan": str},
        parse_dates=["dob", "signup_date", "last_updated"],
    )
    pulled = pipeline.run_pull(pipeline.read_settings(DEMO_PROJECT / "pull.yaml"), df, DEMO_PROJECT)
    return pipeline.run_features(pipeline.read_settings(DEMO_PROJECT / "features.yaml"), pulled, DEMO_PROJECT)


def registered_demo_experiment(tmp_path: Path, snowflake_calls: dict, demo_table: pd.DataFrame, name: str) -> dict:
    """Run the demo project's experiment ``experiments/<name>.yaml`` on demo_table, register its run, and return what
    the stand-in register_model was handed."""
    settings = pipeline.resolve_experiment_settings(DEMO_PROJECT / "experiments" / f"{name}.yaml")
    pipeline.run_experiment(settings, demo_table, tmp_path / "record")
    snowflake_calls["record_folder"] = tmp_path / "record"

    job.run_register_job(None, PROJECT, project_folder(tmp_path), "register.yaml", tmp_path / "register")

    [registered] = snowflake_calls["register_model"]
    return registered


def test_the_demo_lightgbm_run_is_registered_with_a_signature_of_its_features_and_no_rows(
    tmp_path, snowflake_calls, demo_table
):
    registered = registered_demo_experiment(tmp_path, snowflake_calls, demo_table, "base")

    # Each feature the categories step made a category is text; tenure_months is an integer, the others decimals.
    text = "string"
    assert registered["signature"] == [
        ("plan", text),
        ("autopay", text),
        ("tenure_months", "int64"),
        ("income", "double"),
        ("referral_source", text),
        ("device_os", text),
        ("app_version", text),
        ("channel", text),
        ("offer", text),
        ("channel_and_offer", text),
        ("days_to_last_update", "double"),
    ]
    assert snowflake_calls["read_table"] == []


def test_the_demo_logistic_run_is_registered_with_a_signature_of_its_treated_features_and_no_rows(
    tmp_path, snowflake_calls, demo_table
):
    registered = registered_demo_experiment(tmp_path, snowflake_calls, demo_table, "logistic")

    # The one_hot step's columns are integers, 0 or 1; the three numbers, imputed and scaled, are decimals.
    scaled = ["tenure_months", "income", "days_to_last_update"]
    names = list(registered["model"].feature_names_in_)
    assert len(names) > len(scaled)
    assert registered["signature"] == [(name, "double" if name in scaled else "int64") for name in names]
    assert snowflake_calls["read_table"] == []


def test_a_run_whose_run_facts_hold_no_dtypes_stops_the_stage_with_one_line_before_its_model_is_read_back(
    tmp_path, snowflake_calls
):
    # A run recorded before the run facts held the features' dtypes.
    run(tmp_path, copy.deepcopy(EXPERIMENT), name="record")
    facts_file = tmp_path / "record" / "run_facts.yaml"
    facts = yaml.safe_load(facts_file.read_text(encoding="utf-8"))
    del facts["feature_dtypes"]
    facts_file.write_text(yaml.safe_dump(facts), encoding="utf-8")
    snowflake_calls["record_folder"] = tmp_path / "record"

    message = (
        r"^The run BASE_20261215_150427 recorded no dtypes of its features, which its model's signature is built "
        r"from: run its experiment again, and register the new run\.$"
    )
    with pytest.raises(ValueError, match=message):
        job.run_register_job(None, PROJECT, project_folder(tmp_path), "register.yaml", tmp_path / "register")

    assert snowflake_calls["downloaded"] == ["settings.yaml", "run_facts.yaml"]
    assert snowflake_calls["register_model"] == []


@pytest.mark.parametrize("status", ["FAILED", "RUNNING", None])
def test_a_run_that_failed_or_is_not_finished_stops_the_stage_before_anything_is_read_back(
    tmp_path, snowflake_calls, status
):
    snowflake_calls["status"] = status

    with pytest.raises(ValueError, match="BASE_20261215_150427"):
        job.run_register_job(None, PROJECT, project_folder(tmp_path), "register.yaml", tmp_path / "register")

    assert snowflake_calls["downloaded"] == []
    assert snowflake_calls["register_model"] == []


def test_a_snowflake_experiment_that_does_not_exist_yet_stops_the_stage_with_one_line(tmp_path, monkeypatch):
    # The Snowflake module's own read_run_statuses runs, against stand-ins for the session and the tracking.
    monkeypatch.setattr(job.snowflake, "ExperimentTracking", StandInTracking)

    with pytest.raises(ValueError, match=r"^No run BASE_20261215_150427 in the Snowflake experiment CHURN\.$"):
        job.run_register_job(StandInSession(), PROJECT, project_folder(tmp_path), "register.yaml", tmp_path / "x")


def test_a_woe_model_stops_the_stage_before_its_model_is_read_back(tmp_path, snowflake_calls):
    run(tmp_path, copy.deepcopy(WOE_EXPERIMENT), name="record")
    snowflake_calls["record_folder"] = tmp_path / "record"

    with pytest.raises(ValueError, match=r"fitted a WoE model, which cannot be registered in this version\.$"):
        job.run_register_job(None, PROJECT, project_folder(tmp_path), "register.yaml", tmp_path / "register")

    assert snowflake_calls["downloaded"] == ["settings.yaml"]
    assert snowflake_calls["register_model"] == []


def test_register_settings_that_fail_their_check_stop_the_stage_before_snowflake_is_called(tmp_path, snowflake_calls):
    with pytest.raises(ValueError, match=r"^Unknown register setting 'version'\.$"):
        job.run_register_job(
            None, PROJECT, project_folder(tmp_path, REGISTER_YAML + "version: 2\n"), "register.yaml", tmp_path / "x"
        )

    assert snowflake_calls["run_statuses"] == []


def test_the_register_stage_given_a_folder_stops_with_one_line_as_it_never_runs_as_a_batch(tmp_path, snowflake_calls):
    folder = project_folder(tmp_path)
    (folder / "experiments").mkdir()

    with pytest.raises(ValueError, match=r"^The register stage takes one settings file, not the folder experiments"):
        job.run_register_job(None, PROJECT, folder, "experiments", tmp_path / "register")

    assert snowflake_calls["run_statuses"] == []


def test_the_job_entry_runs_the_register_stage_from_one_settings_file():
    arguments = job.parse_arguments(["register", "register.yaml", "--role", "DS_ROLE"])

    assert (arguments.stage, arguments.settings) == ("register", "register.yaml")


# --- the Snowflake module's register_model, with a stand-in for the Model Registry ---------------------------------


def stand_in_registry(logged: list[dict]) -> type:
    """A stand-in for snowflake-ml-python's Registry class that adds the keyword arguments of each log_model call to
    ``logged``."""

    class StandInRegistry:
        def __init__(self, session):
            self.session = session

        def log_model(self, model, **kwargs):
            logged.append(kwargs)

    return StandInRegistry


@pytest.mark.parametrize("settings", [EXPERIMENT, LOGISTIC], ids=["lightgbm", "logistic"])
def test_register_model_gives_the_registry_the_signature_it_would_infer_from_treated_rows_and_no_rows(
    tmp_path, monkeypatch, settings
):
    # A run, and its model's signature as the register stage builds it from the run facts.
    run(tmp_path, copy.deepcopy(settings), name="record")
    record = tmp_path / "record"
    facts = yaml.safe_load((record / "run_facts.yaml").read_text(encoding="utf-8"))
    signature = job.signature_inputs(facts["feature_dtypes"])
    logged_calls = []
    monkeypatch.setattr(job.snowflake, "Registry", stand_in_registry(logged_calls))

    job.snowflake.register_model(None, saved_model(record), "CHURN", "V1", signature, [], tmp_path, "A comment.")

    [logged] = logged_calls
    assert "sample_input_data" not in logged
    # What snowflake-ml-python itself infers from the treated rows and the model's predictions, as it did when the
    # register stage handed it rows: the same names, types and outputs, for each function registered.
    model = saved_model(record)
    rows = experiment_rows().head(100)
    treated = apply_treatment(rows[settings["features"]], read_json(record / "treatment.json"))
    inferred = {
        function: infer_signature(treated, getattr(model, function)(treated))
        for function in ["predict", "predict_proba"]
    }
    assert logged["signatures"] == inferred
