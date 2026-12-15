"""An experiment of the scorecard fits logistic regression on WoE and writes its coefficients and its points to the record."""

import copy
import json
import math
import pickle

import pandas as pd
import pytest

from at_ds_toolkit import pipeline
from at_ds_toolkit.eda.pandas_eda._helpers import _assign_levels

from data.pipeline_evaluation_tables import EVALUATION_FILES
from data.pipeline_experiment import experiment_rows
from data.pipeline_settings import SCORECARD_EXPERIMENT

# The files of the record folder of a scorecard experiment.
SCORECARD_RECORD_FILES = sorted(
    [
        "coefficients.csv",
        "log.txt",
        "metrics.csv",
        "model.pkl",
        "points.csv",
        "run_facts.yaml",
        "settings.yaml",
        "treatment.json",
        *EVALUATION_FILES,
    ]
)


def scorecard_record(tmp_path) -> dict:
    """Run SCORECARD_EXPERIMENT on experiment_rows() into tmp_path / "record", and return the record's files read back."""
    pipeline.run_experiment(copy.deepcopy(SCORECARD_EXPERIMENT), experiment_rows(), tmp_path / "record")
    folder = tmp_path / "record"
    with open(folder / "model.pkl", "rb") as file:
        model = pickle.load(file)
    return {
        "model": model,
        "learned": json.loads((folder / "treatment.json").read_text(encoding="utf-8"))[-1]["learned"],
        "coefficients": pd.read_csv(folder / "coefficients.csv"),
        "points": pd.read_csv(folder / "points.csv"),
        "log": (folder / "log.txt").read_text(encoding="utf-8"),
    }


def test_run_experiment_of_a_scorecard_writes_its_coefficients_and_its_points(tmp_path):
    scorecard_record(tmp_path)

    assert sorted(path.name for path in (tmp_path / "record").iterdir()) == SCORECARD_RECORD_FILES


def test_run_experiment_of_a_scorecard_fits_logistic_regression_on_the_woe_features(tmp_path):
    record = scorecard_record(tmp_path)

    model, coefficients = record["model"], record["coefficients"]
    assert model.feature_names_in_.tolist() == ["tenure_months", "contract_type"]
    assert model.get_params()["C"] == 1.0
    assert model.get_params()["random_state"] == 7
    assert coefficients["feature"].tolist() == ["(intercept)", "tenure_months", "contract_type"]
    assert coefficients["coefficient"].tolist() == pytest.approx([model.intercept_[0], *model.coef_[0]])


def test_run_experiment_of_a_scorecard_gives_a_row_of_points_for_each_level_of_each_feature(tmp_path):
    record = scorecard_record(tmp_path)

    points, learned = record["points"], record["learned"]
    assert points.columns.tolist() == ["feature", "level", "woe", "points"]
    # Neither feature has an (other) or a (missing) level in the training rows: tenure_months is bucketed, and
    # contract_type has three values, all top levels, and neither has a missing value. So each gets an (other) row and
    # a (missing) row last, for a level the training rows never had and a missing value.
    for name in ["tenure_months", "contract_type"]:
        levels = [*learned[name]["woe"], "(other)", "(missing)"]
        assert points.loc[points["feature"] == name, "level"].tolist() == levels


def test_run_experiment_of_a_scorecard_gives_every_row_the_points_that_add_up_to_its_score(tmp_path):
    record = scorecard_record(tmp_path)
    df = experiment_rows()

    by_level = record["points"].set_index(["feature", "level"])["points"]
    row_points = pd.Series(0.0, index=df.index)
    for name, feature in record["learned"].items():
        places, order = _assign_levels(df[name], feature["levels"])
        levels = places.map(dict(enumerate(map(str, order))))
        row_points += [by_level[(name, level)] for level in levels]
    x = pipeline.apply_woe(df[SCORECARD_EXPERIMENT["features"]], record["learned"])
    chance = record["model"].predict_proba(x)[:, 1]
    # 600 points at odds of 50 to 1 of the other class against the positive class, and 20 more each time they double.
    score = 600 + 20 * pd.Series((1 - chance) / chance / 50).apply(math.log2)
    assert row_points.tolist() == pytest.approx(score.tolist())


def test_run_experiment_of_a_scorecard_logs_how_its_points_are_scaled(tmp_path):
    log = scorecard_record(tmp_path)["log"]

    assert (
        "Points for each level of each feature written to points.csv: 600 points at odds of 50 to 1 of the other class "
        "against the positive class, and 20 more points each time the odds double." in log
    )
    assert "not used" not in log


def test_run_experiment_of_a_scorecard_without_the_woe_step_stops_before_writing_a_file(tmp_path):
    settings = copy.deepcopy(SCORECARD_EXPERIMENT) | {"treatment": ["categories"]}

    message = "Algorithm 'scorecard' needs the woe treatment step, as the last step of the setting 'treatment'."
    with pytest.raises(ValueError, match="^" + message.replace(".", r"\.") + "$"):
        pipeline.run_experiment(settings, experiment_rows(), tmp_path / "record")
    assert not (tmp_path / "record").exists()
