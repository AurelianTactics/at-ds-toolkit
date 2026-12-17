"""LightGBM in an experiment: early stopping on the validation rows, monotonic directions, and random forest."""

import copy
import json
import pickle

import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from at_ds_toolkit import pipeline

from data.pipeline_evaluation import metrics_table
from data.pipeline_experiment import experiment_rows
from data.pipeline_runs import run, saved_model
from data.pipeline_settings import EXPERIMENT

# Gradient boosting with far more trees than the 240 training rows of experiment_rows() can use, so early stopping
# stops it long before the last tree.
MANY_TREES = EXPERIMENT["hyperparameters"] | {"n_estimators": 2000}


def experiment(**settings) -> dict:
    """A deep copy of EXPERIMENT with the settings given replaced or added."""
    result = copy.deepcopy(EXPERIMENT)
    result.update(copy.deepcopy(settings))
    return result


def fitted_model(tmp_path, settings: dict, name="record"):
    """Run the experiment of settings on experiment_rows() into tmp_path / name, and return its fitted model."""
    run(tmp_path, settings, name=name)
    return saved_model(tmp_path / name)


def treated_features(tmp_path, df: pd.DataFrame, name="record") -> pd.DataFrame:
    """The features of EXPERIMENT in df, with the categories the record in tmp_path / name learned applied."""
    learned = json.loads((tmp_path / name / "treatment.json").read_text(encoding="utf-8"))[0]["learned"]
    return pipeline.apply_categories(df[EXPERIMENT["features"]], learned)


def log(tmp_path, name="record") -> str:
    """The text of the log of the record in tmp_path / name."""
    return (tmp_path / name / "log.txt").read_text(encoding="utf-8")


# --- early stopping ----------------------------------------------------------


def test_early_stopping_keeps_the_trees_after_which_the_validation_rows_score_did_not_improve_for_that_many_rounds(
    tmp_path,
):
    df = experiment_rows()
    row_sets = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id")
    training, validation = row_sets == "training", row_sets == "validation"

    model = fitted_model(tmp_path, experiment(hyperparameters=MANY_TREES, early_stopping_rounds=20))

    # The validation rows' log loss after each tree of a fit of all 2,000 trees, with no early stopping. The best tree
    # is the one of lowest loss so far; fitting stops once 20 trees in a row after it bring no lower loss.
    x, y = treated_features(tmp_path, df), df["churned"]
    every_tree = LGBMClassifier(**MANY_TREES, random_state=7)
    every_tree.fit(x[training], y[training], eval_X=x[validation], eval_y=y[validation])
    losses = every_tree.evals_result_["valid_0"]["binary_logloss"]
    best = 0
    for tree, loss in enumerate(losses):
        if loss < losses[best]:
            best = tree
        elif tree - best >= 20:
            break
    assert best + 1 < 2000
    assert model.booster_.num_trees() == best + 1


def test_early_stopping_writes_the_number_of_trees_kept_in_the_log(tmp_path):
    model = fitted_model(tmp_path, experiment(hyperparameters=MANY_TREES, early_stopping_rounds=20))

    kept = model.booster_.num_trees()
    assert f"Early stopping kept {kept:,} trees of at most 2,000" in log(tmp_path)


def test_early_stopping_scores_every_row_with_the_trees_kept(tmp_path):
    df = experiment_rows()
    test_rows = pipeline.assign_row_sets(df, EXPERIMENT["split"], "customer_id") == "test"
    settings = experiment(hyperparameters=MANY_TREES, early_stopping_rounds=20)

    metrics = pipeline.run_experiment(settings, df, tmp_path / "record")

    with open(tmp_path / "record" / "model.pkl", "rb") as file:
        model = pickle.load(file)
    x_test = treated_features(tmp_path, df.loc[test_rows])
    kept = model.booster_.num_trees()
    predictions = pd.Series(model.predict_proba(x_test, num_iteration=kept)[:, 1], index=x_test.index)
    rescored = metrics_table(pd.Series("test", index=x_test.index), df.loc[test_rows, "churned"], predictions)
    test_metrics = metrics[(metrics["row_set"] == "test") & metrics["metric"].isin(rescored["metric"])]
    assert rescored["value"].iloc[-2:].tolist() == test_metrics["value"].iloc[-2:].tolist()


def test_without_early_stopping_rounds_every_tree_is_fitted(tmp_path):
    model = fitted_model(tmp_path, experiment(hyperparameters=EXPERIMENT["hyperparameters"] | {"n_estimators": 300}))

    assert model.booster_.num_trees() == 300
    assert "Early stopping" not in log(tmp_path)


# --- random forest -----------------------------------------------------------

# A random forest: LightGBM needs rows or features sampled for each tree, so the settings give both.
RANDOM_FOREST = EXPERIMENT["hyperparameters"] | {
    "boosting_type": "rf",
    "n_estimators": 50,
    "subsample": 0.632,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
}


def test_boosting_type_rf_fits_a_random_forest_with_the_hyperparameters_unchanged(tmp_path):
    model = fitted_model(tmp_path, experiment(hyperparameters=RANDOM_FOREST))

    params = model.get_params()
    assert {name: params[name] for name in RANDOM_FOREST} == RANDOM_FOREST
    assert model.booster_.num_trees() == 50


def test_early_stopping_does_not_apply_to_a_random_forest_and_the_log_says_so(tmp_path):
    model = fitted_model(tmp_path, experiment(hyperparameters=RANDOM_FOREST, early_stopping_rounds=5))

    assert model.booster_.num_trees() == 50
    assert (
        "The setting 'early_stopping_rounds' was not used: early stopping is for gradient boosting (boosting_type "
        "gbdt), not boosting_type 'rf'; every tree was fitted.\n"
    ) in log(tmp_path)
    assert "Early stopping kept" not in log(tmp_path)


# --- monotonic directions ----------------------------------------------------


def predictions_as_tenure_rises(tmp_path, model, name="record") -> pd.DataFrame:
    """The model's predictions for tenure_months 1 to 72, one column per contract_type held fixed."""
    tenure = list(range(1, 73))
    columns = {}
    for contract_type in ["monthly", "yearly", "two_year"]:
        grid = pd.DataFrame({"tenure_months": tenure, "contract_type": [contract_type] * len(tenure)})
        columns[contract_type] = model.predict_proba(treated_features(tmp_path, grid, name))[:, 1]
    return pd.DataFrame(columns, index=tenure)


@pytest.mark.parametrize("direction", [1, -1])
def test_monotonic_makes_the_predictions_move_only_in_its_direction_as_the_feature_rises(tmp_path, direction):
    settings = experiment(hyperparameters=EXPERIMENT["hyperparameters"] | {"n_estimators": 100})

    free = predictions_as_tenure_rises(tmp_path, fitted_model(tmp_path, settings, "free"), "free")
    held = predictions_as_tenure_rises(
        tmp_path, fitted_model(tmp_path, settings | {"monotonic": {"tenure_months": direction}}, "held"), "held"
    )

    # Without the direction the predictions go both ways as the tenure rises; with it, only the way it gives.
    assert ((free.diff().iloc[1:] > 0).any() & (free.diff().iloc[1:] < 0).any()).all()
    assert (held.diff().iloc[1:] * direction >= 0).all().all()
    assert (held.diff().iloc[1:] * direction > 0).any().any()


def test_monotonic_writes_the_directions_enforced_in_the_log(tmp_path):
    fitted_model(tmp_path, experiment(monotonic={"tenure_months": -1}))

    assert "Monotonic directions enforced by LightGBM: tenure_months -1.\n" in log(tmp_path)


def test_monotonic_says_a_categorical_feature_cannot_be_held_to_a_direction(tmp_path):
    with pytest.raises(ValueError, match=r"^Feature 'contract_type' of the setting 'monotonic' must be numeric: "):
        fitted_model(tmp_path, experiment(monotonic={"contract_type": 1}))


def test_a_feature_of_monotonic_that_is_not_a_listed_feature_stops_the_experiment_before_its_record(tmp_path):
    with pytest.raises(ValueError, match=r"^Feature 'income' of the setting 'monotonic' is not a listed feature\.$"):
        fitted_model(tmp_path, experiment(monotonic={"income": 1}))
    assert not (tmp_path / "record").exists()
