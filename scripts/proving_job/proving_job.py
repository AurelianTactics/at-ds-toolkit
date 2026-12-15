"""The proving job: settle the five facts about Snowflake ML Jobs that the training pipeline is built on.

This script runs inside a Snowflake ML Job. The owner never runs it by hand:
scripts/submit_proving_job.py submits this folder twice, and the steps are in
docs/pipeline/proving-job.md. No module of the toolkit imports it.

    python proving_job.py first --database DB --schema SCHEMA --run-name PROVING_JOB_RUN_...
    python proving_job.py second --database DB --schema SCHEMA --run-name PROVING_JOB_RUN_...

The first part checks facts 1, 2, 3 and 5; the second part, a later job,
checks fact 4 on the run the first part logged:

1. The job can import both the toolkit and the stub project folder it was submitted with.
2. The job writes a DataFrame as a table and reads that table back into a pandas DataFrame.
3. The job logs settings, metrics and a folder of files to a run of a Snowflake experiment.
4. A later job reads one of those logged files back.
5. Snowflake's tuner runs inside the job, with its random search and with its Bayesian search.

Each fact prints one line, passed with what it found, or failed with the
error, and a fact that fails does not stop the facts after it. Everything
the job creates is named with the prefix ``PROVING_JOB``.
"""

import argparse
import json
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from snowflake.ml.experiment import ExperimentTracking
from snowflake.snowpark import Session

# Every table, run, experiment and stage the proving job creates starts with this prefix.
PREFIX = "PROVING_JOB"
# The table fact 2 writes and reads back.
TABLE = f"{PREFIX}_TABLE"
# The Snowflake experiment fact 3 logs a run to.
EXPERIMENT = f"{PREFIX}_EXPERIMENT"

# The settings fact 3 logs to the run, flattened to dotted names as the
# pipeline's record will be, and writes as settings.json; fact 4 reads that
# file back from the run and compares it with these.
LOGGED_SETTINGS = {"seed": 7, "split.method": "random", "split.test_rate": 0.2, "hyperparameters.learning_rate": 0.05}
LOGGED_METRICS = {"auc_validation": 0.75, "log_loss_validation": 0.5}
# The files the run holds once fact 3 has logged the record folder under "record".
EXPECTED_ARTIFACTS = ["record/metrics.csv", "record/plots/note.txt", "record/settings.json"]

# The seed of the rows the tuner's trials fit on, and of the random search.
SEED = 7
# The number of trials of each search in fact 5.
TRIALS = 4


def run_facts(facts: list[tuple[str, Callable[[], str]]]) -> list[bool]:
    """Print one line per fact, passed with what its check found or failed with its error, and return which passed.

    ``facts`` holds each fact's label, such as ``"Fact 2"``, and its check, a
    function that returns a short text of what it found or raises. A check
    that raises does not stop the checks after it. An error over several
    lines is printed on one line, and its traceback after that line.
    """
    passed = []
    for label, check in facts:
        try:
            detail = check()
        # Any error is the fact's failure, printed on its line, so every exception is caught.
        except Exception as error:  # noqa: BLE001
            message = " ".join(str(error).split())
            print(f"{label} failed: {type(error).__name__}: {message}", flush=True)
            # The traceback goes in the job's log, to show where an error that names no file came from.
            print(traceback.format_exc(), flush=True)
            passed.append(False)
        else:
            print(f"{label} passed: {detail}", flush=True)
            passed.append(True)
    return passed


def fact_1_imports() -> str:
    """Import the toolkit and the stub project, run the project's function, read its SQL file, and say from where.

    In a job the toolkit is the zip the submit command uploaded as an
    import, and the stub project is a folder of the submitted directory,
    which is on the import path.
    """
    from stub_project import functions

    import at_ds_toolkit
    from at_ds_toolkit import modelling

    treated = functions.add_amount_doubled(pd.DataFrame({"amount": [1.5, 2.0]}))
    if treated["amount_doubled"].tolist() != [3.0, 4.0]:
        raise ValueError(f"The stub project's function gave {treated['amount_doubled'].tolist()}, not [3.0, 4.0].")
    sql_path = Path(functions.__file__).parent / "pull.sql"
    sql = sql_path.read_text(encoding="utf-8")
    return (
        f"at_ds_toolkit from {at_ds_toolkit.__file__} (modelling offers {len(modelling.__all__)} functions); "
        f"stub_project from {functions.__file__}; read pull.sql ({len(sql)} characters)"
    )


def fact_2_tables(session: Session) -> str:
    """Write a small DataFrame as the table ``PROVING_JOB_TABLE``, read it back, and say which dtypes came back.

    The rows hold an integer, a float with a missing value, a text with a
    missing value and a date. The check passes when the integer, float and
    text columns read back equal to what was written; the dtypes, and the
    first date as it came back, are shown, because the pipeline's hash of a
    row's key depends on them.
    """
    written = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "amount": [1.5, np.nan, 3.25],
            "plan": ["basic", None, "premium"],
            "signup_date": pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-01"]),
        }
    )
    session.write_pandas(written, TABLE, auto_create_table=True, overwrite=True, use_logical_type=True)
    read_back = session.table(TABLE).to_pandas().sort_values("id").reset_index(drop=True)
    compared = ["id", "amount", "plan"]
    pd.testing.assert_frame_equal(read_back[compared], written[compared], check_dtype=False)
    dtypes = ", ".join(f"{name} {dtype}" for name, dtype in read_back.dtypes.items())
    return (
        f"wrote and read back {len(read_back)} rows of {TABLE}; dtypes read back: {dtypes}; "
        f"first signup_date read back: {read_back['signup_date'].iloc[0]!r}"
    )


def write_record(folder: Path) -> None:
    """Write the stand-in record the job logs: settings.json, metrics.csv, and plots/note.txt in a subfolder."""
    (folder / "settings.json").write_text(json.dumps(LOGGED_SETTINGS, indent=2), encoding="utf-8")
    pd.DataFrame({"metric": list(LOGGED_METRICS), "value": list(LOGGED_METRICS.values())}).to_csv(
        folder / "metrics.csv", index=False
    )
    (folder / "plots").mkdir()
    (folder / "plots" / "note.txt").write_text("A file in a subfolder of the record.\n", encoding="utf-8")


def fact_3_log_run(session: Session, run_name: str) -> str:
    """Log the settings, the metrics and the record folder to the run ``run_name`` of ``PROVING_JOB_EXPERIMENT``.

    The run is started, logged to and ended as finished. The check passes
    when the run lists every file of the record folder under ``record``,
    the file in the subfolder included.
    """
    record_folder = Path(tempfile.mkdtemp(prefix="record_"))
    write_record(record_folder)
    tracking = ExperimentTracking(session)
    tracking.set_experiment(EXPERIMENT)
    with tracking.start_run(run_name):
        tracking.log_params(LOGGED_SETTINGS)
        tracking.log_metrics(LOGGED_METRICS)
        tracking.log_artifact(str(record_folder), artifact_path="record")
    logged = sorted(artifact.name for artifact in tracking.list_artifacts(run_name))
    missing = [name for name in EXPECTED_ARTIFACTS if name not in logged]
    if missing:
        raise ValueError(f"The run {run_name} lacks {missing}; it holds {logged}.")
    return (
        f"logged {len(LOGGED_SETTINGS)} settings, {len(LOGGED_METRICS)} metrics and the files {logged} "
        f"to the run {run_name} of {EXPERIMENT}"
    )


def read_logged_settings(folder: Path) -> dict:
    """Return the settings in ``folder``'s settings.json, and raise when they are not the settings logged."""
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if settings != LOGGED_SETTINGS:
        raise ValueError(f"The settings read back are not the settings logged: {settings} against {LOGGED_SETTINGS}.")
    return settings


def fact_4_read_back(session: Session, run_name: str) -> str:
    """Download record/settings.json from the run ``run_name``, logged by an earlier job, and compare it.

    The check passes when the file downloads and holds the settings the
    first part logged.
    """
    target = Path(tempfile.mkdtemp(prefix="download_"))
    tracking = ExperimentTracking(session)
    tracking.set_experiment(EXPERIMENT)
    tracking.download_artifacts(run_name, artifact_path="record/settings.json", target_path=str(target))
    found = sorted(target.rglob("settings.json"))
    if not found:
        raise FileNotFoundError(f"No settings.json was downloaded into {target} from the run {run_name}.")
    read_logged_settings(found[0].parent)
    return f"downloaded record/settings.json from the run {run_name} to {found[0]}, and it holds the settings logged"


def tuning_rows() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return made-up training rows and validation rows for the tuner's trials: features, then target, of each.

    400 rows with three features, of which two move the log odds of the
    positive class, drawn with ``SEED``; the first 300 are the training rows.
    """
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(400, 3))
    log_odds = 1.5 * features[:, 0] - features[:, 1]
    target = (rng.random(400) < 1 / (1 + np.exp(-log_odds))).astype(int)
    return features[:300], target[:300], features[300:], target[300:]


def fit_trial_model(hyperparameters: dict) -> lightgbm.LGBMClassifier:
    """Fit LightGBM on the tuner's training rows with ``num_leaves`` and ``learning_rate``, and return the fitted model.

    ``num_leaves`` is rounded to an integer, because the Bayesian search
    draws it as a float.
    """
    x_train, y_train, _, _ = tuning_rows()
    model = lightgbm.LGBMClassifier(
        num_leaves=round(hyperparameters["num_leaves"]),
        learning_rate=hyperparameters["learning_rate"],
        n_estimators=50,
        random_state=SEED,
        n_jobs=1,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    model.fit(x_train, y_train)
    return model


def validation_auc(model: lightgbm.LGBMClassifier) -> float:
    """Return the AUC of a fitted model on the tuner's validation rows."""
    _, _, x_validation, y_validation = tuning_rows()
    return float(roc_auc_score(y_validation, model.predict_proba(x_validation)[:, 1]))


def fact_5_tuner(search: str) -> str:
    """Run Snowflake's tuner for ``TRIALS`` trials, with ``search`` ``"random"`` or ``"bayes"``.

    Each trial fits a model with ``fit_trial_model`` and reports it with its
    ``validation_auc``. The check passes when the tuner returns one row per
    trial, one best trial and a best model; the columns of its table of
    trials, the best trial and the type of the best model are shown, for the
    pipeline's tuner to read.
    """
    # Snowflake's tuner ships only in the runtime image, not in snowflake-ml-python, so it is imported here.
    from snowflake.ml.modeling import tune
    from snowflake.ml.modeling.tune.search import BayesOpt, RandomSearch

    if search == "random":
        search_space = {"num_leaves": tune.randint(4, 32), "learning_rate": tune.uniform(0.01, 0.3)}
        search_alg = RandomSearch(random_state=SEED)
    else:
        # The Bayesian search takes only uniform ranges: num_leaves is drawn as a float and rounded in the trial.
        search_space = {"num_leaves": tune.uniform(4, 32), "learning_rate": tune.uniform(0.01, 0.3)}
        search_alg = BayesOpt()

    def train_func() -> None:
        context = tune.get_tuner_context()
        model = fit_trial_model(context.get_hyper_params())
        # The tuner reads back the best trial's model when the trials end, so each trial must report its model.
        context.report(metrics={"auc": validation_auc(model)}, model=model)

    # Each trial fits LightGBM in its own process on one core, not through a distributed Snowflake
    # trainer (XGBEstimator, LightGBMEstimator, PyTorchTrainer), so uses_snowflake_trainer is False.
    config = tune.TunerConfig(
        metric="auc", mode="max", search_alg=search_alg, num_trials=TRIALS, uses_snowflake_trainer=False
    )
    results = tune.Tuner(train_func, search_space, config).run()
    if len(results.results) != TRIALS or len(results.best_result) != 1:
        raise ValueError(
            f"The tuner returned {len(results.results)} trials and {len(results.best_result)} best trials, "
            f"not {TRIALS} and 1."
        )
    if results.best_model is None:
        raise ValueError("The tuner returned no best model, though every trial reported one.")
    return (
        f"{TRIALS} trials; columns of the trials: {list(results.results.columns)}; "
        f"best trial: {results.best_result.iloc[0].to_dict()}; "
        f"best model: {type(results.best_model).__name__}"
    )


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the part to run, the database and schema to work in, and the name of the run, from the command line."""
    parser = argparse.ArgumentParser(description="The proving job, run inside a Snowflake ML Job.")
    parser.add_argument("part", choices=["first", "second"], help="first: facts 1, 2, 3 and 5; second: fact 4")
    parser.add_argument("--database", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--run-name", required=True, help="the run the first part logs and the second reads back")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the part of the proving job the command line names, in the database and schema it names."""
    arguments = parse_arguments(argv)
    session = Session.builder.getOrCreate()
    session.use_database(arguments.database)
    session.use_schema(arguments.schema)
    if arguments.part == "first":
        facts = [
            ("Fact 1 (import the toolkit and a project folder)", fact_1_imports),
            ("Fact 2 (write a table and read it into pandas)", lambda: fact_2_tables(session)),
            ("Fact 3 (log settings, metrics and files to a run)", lambda: fact_3_log_run(session, arguments.run_name)),
            ("Fact 5 (the tuner with random search)", lambda: fact_5_tuner("random")),
            ("Fact 5 (the tuner with Bayesian search)", lambda: fact_5_tuner("bayes")),
        ]
    else:
        facts = [
            ("Fact 4 (a later job reads a logged file back)", lambda: fact_4_read_back(session, arguments.run_name))
        ]
    run_facts(facts)


if __name__ == "__main__":
    main()
