"""The plain random search draws each trial's hyperparameters from their ranges and returns the best and the table of trials."""

import pandas as pd
import pytest

from at_ds_toolkit import pipeline

# One integer range and one number range, as a tune section's ranges.
RANGES = {"num_leaves": [15, 255], "learning_rate": [0.01, 0.2]}


def leaves(hyperparameters: dict) -> float:
    """A score function whose score is the number of leaves, so the best trial is the one with the most leaves."""
    return float(hyperparameters["num_leaves"])


def test_random_search_returns_a_table_of_one_row_per_trial_with_each_hyperparameter_and_its_score():
    _, trials = pipeline.random_search(leaves, RANGES, 12, "random", 3, True)

    assert trials.columns.tolist() == ["trial", "num_leaves", "learning_rate", "score"]
    assert trials["trial"].tolist() == list(range(1, 13))
    assert trials["score"].tolist() == trials["num_leaves"].astype(float).tolist()


def test_random_search_draws_integers_from_a_range_of_two_integers_and_numbers_from_any_other():
    _, trials = pipeline.random_search(leaves, RANGES, 200, "random", 3, True)

    assert trials["num_leaves"].dtype == "int64"
    assert trials["num_leaves"].between(15, 255).all()
    assert trials["learning_rate"].dtype == "float64"
    assert trials["learning_rate"].between(0.01, 0.2).all()
    # Numbers drawn from the range are not whole numbers.
    assert (trials["learning_rate"] * 100 % 1 != 0).any()


def test_random_search_hands_the_score_function_plain_python_integers_and_numbers():
    handed = []

    def score(hyperparameters: dict) -> float:
        handed.append(hyperparameters)
        return 0.5

    pipeline.random_search(score, RANGES, 3, "random", 3, True)

    assert len(handed) == 3
    assert all(type(trial["num_leaves"]) is int and type(trial["learning_rate"]) is float for trial in handed)


def test_random_search_returns_the_hyperparameters_of_the_trial_with_the_highest_score():
    best, trials = pipeline.random_search(leaves, RANGES, 12, "random", 3, True)

    most = trials.loc[trials["num_leaves"].idxmax()]
    assert best == {"num_leaves": int(most["num_leaves"]), "learning_rate": float(most["learning_rate"])}
    assert type(best["num_leaves"]) is int


def test_random_search_returns_the_hyperparameters_of_the_trial_with_the_lowest_score_when_lower_is_better():
    best, trials = pipeline.random_search(leaves, RANGES, 12, "random", 3, False)

    fewest = trials.loc[trials["num_leaves"].idxmin()]
    assert best == {"num_leaves": int(fewest["num_leaves"]), "learning_rate": float(fewest["learning_rate"])}


def test_random_search_gives_a_tie_to_the_earliest_trial():
    best, trials = pipeline.random_search(lambda hyperparameters: 0.5, RANGES, 5, "random", 3, True)

    first = trials.iloc[0]
    assert best == {"num_leaves": int(first["num_leaves"]), "learning_rate": float(first["learning_rate"])}


def test_random_search_gives_the_same_trials_for_the_same_seed_and_others_for_another_seed():
    _, first = pipeline.random_search(leaves, RANGES, 8, "random", 3, True)
    _, second = pipeline.random_search(leaves, RANGES, 8, "random", 3, True)
    _, other = pipeline.random_search(leaves, RANGES, 8, "random", 4, True)

    pd.testing.assert_frame_equal(first, second)
    assert first["num_leaves"].tolist() != other["num_leaves"].tolist()


def test_random_search_draws_a_range_whose_low_is_its_high_as_that_value():
    _, trials = pipeline.random_search(leaves, {"num_leaves": [31, 31]}, 3, "random", 3, True)

    assert trials["num_leaves"].tolist() == [31, 31, 31]


def test_random_search_says_it_has_no_bayesian_search():
    message = (
        "The plain random search has no search 'bayes': only Snowflake's tuner has a Bayesian search, "
        "so give search 'random' outside Snowflake."
    )
    with pytest.raises(ValueError, match="^" + message.replace(".", r"\.") + "$"):
        pipeline.random_search(leaves, RANGES, 3, "bayes", 3, True)
