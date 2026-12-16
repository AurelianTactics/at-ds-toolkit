"""The plain parts of Snowflake's tuner, worked out with no connection.

Snowflake's tuner, in the Snowflake module, runs only inside a job, so CI
never runs it (ADR 0005). It is built on these plain functions: the
settings' ranges turned into the tuner's search space, a trial's drawn
values turned into the hyperparameters the score function is handed, and
the tuner's results turned into the table of trials of the plain random
search. And each trial runs in a Ray worker process, which cannot import
the toolkit, so the toolkit's code is pickled whole into each trial: that
is shown here with cloudpickle, which Ray pickles with.
"""

import copy
import subprocess
import sys
from collections.abc import Callable

import cloudpickle
import numpy as np
import pandas as pd
import pytest

import at_ds_toolkit
from at_ds_toolkit.pipeline.tuning import random_search, tuner_outputs, tuner_search_space, tuner_trial

from data.pipeline_runs import run
from data.pipeline_settings import EXPERIMENT

# One integer range and one number range, as a tune section's ranges.
RANGES = {"num_leaves": [15, 255], "learning_rate": [0.01, 0.2]}

# A Ray worker, as in a job: a process that cannot import the toolkit, handed a pickled score function and a trial,
# that prints the trial's score, or fails.
WORKER = """
import pickle, sys
from pathlib import Path
sys.path = [folder for folder in sys.path if not (Path(folder) / "at_ds_toolkit").exists()]
score, trial = pickle.loads(sys.stdin.buffer.read())
print(repr(score(trial)))
"""


def test_random_search_draws_a_range_of_two_integers_as_integers_with_its_high_included_and_any_other_evenly():
    # Snowflake's randint leaves out its upper end, so the high is passed one higher, as the plain random search
    # includes it.
    assert tuner_search_space(RANGES, "random") == {
        "num_leaves": ("randint", 15, 256),
        "learning_rate": ("uniform", 0.01, 0.2),
    }


def test_bayes_search_draws_every_range_evenly_a_range_of_two_integers_too():
    # Snowflake's Bayesian search takes only uniform ranges; the integer is rounded inside the trial.
    assert tuner_search_space(RANGES, "bayes") == {
        "num_leaves": ("uniform", 15, 255),
        "learning_rate": ("uniform", 0.01, 0.2),
    }


def test_a_trial_rounds_a_drawn_number_whose_range_is_two_integers_and_hands_over_plain_python_values():
    # As the proving run's Bayesian search drew num_leaves 8.367846569413674; the random search draws numpy integers.
    drawn = {"num_leaves": 8.367846569413674, "learning_rate": np.float64(0.055245405728306586)}

    trial = tuner_trial(drawn, RANGES)

    assert trial == {"num_leaves": 8, "learning_rate": 0.055245405728306586}
    assert type(trial["num_leaves"]) is int and type(trial["learning_rate"]) is float
    assert tuner_trial({"num_leaves": np.int64(27), "learning_rate": 0.1}, RANGES)["num_leaves"] == 27
    assert type(tuner_trial({"num_leaves": np.int64(27), "learning_rate": 0.1}, RANGES)["num_leaves"]) is int
    # Rounded half up, so the high of the range is reached.
    assert tuner_trial({"num_leaves": 254.5, "learning_rate": 0.1}, RANGES)["num_leaves"] == 255


def bayes_results() -> pd.DataFrame:
    """The tuner's table of results for three trials of a Bayesian search, with the columns the proving run found.

    Each trial reported its score as ``score``; the tuner adds its own
    columns, and each drawn value as ``config/<hyperparameter>``.
    """
    return pd.DataFrame(
        {
            "score": [0.85, 0.88, 0.86],
            "should_checkpoint": [True, True, True],
            "trial_id": ["9c3c31b7", "1f2e3d4c", "a0b1c2d3"],
            "time_total_s": [0.033, 0.031, 0.035],
            "config/num_leaves": [30.6, 8.367846569413674, 15.2],
            "config/learning_rate": [0.12, 0.055245405728306586, 0.2],
        }
    )


def test_the_tuners_results_become_the_table_of_trials_of_the_plain_random_search_with_its_drawn_integers_rounded():
    _, trials = tuner_outputs(bayes_results(), RANGES, True)

    expected = pd.DataFrame(
        {
            "trial": [1, 2, 3],
            "num_leaves": [31, 8, 15],
            "learning_rate": [0.12, 0.055245405728306586, 0.2],
            "score": [0.85, 0.88, 0.86],
        }
    )
    pd.testing.assert_frame_equal(trials, expected)
    assert trials.columns.tolist() == random_search(lambda trial: 0.5, RANGES, 2, "random", 3, True)[1].columns.tolist()


def test_the_best_hyperparameters_are_the_trial_with_the_highest_score_as_the_trial_handed_them_over():
    best, _ = tuner_outputs(bayes_results(), RANGES, True)

    assert best == {"num_leaves": 8, "learning_rate": 0.055245405728306586}
    assert type(best["num_leaves"]) is int and type(best["learning_rate"]) is float


def test_the_best_hyperparameters_are_the_trial_with_the_lowest_score_when_lower_is_better_a_tie_to_the_earliest():
    results = bayes_results()
    results["score"] = [0.40, 0.45, 0.40]

    best, _ = tuner_outputs(results, RANGES, False)

    assert best == {"num_leaves": 31, "learning_rate": 0.12}


def score_in_worker(score: Callable[[dict], float], trial: dict) -> float:
    """Pickle score and trial with cloudpickle, as Ray does, score the trial in a WORKER process, and return its score.

    A worker that fails raises a RuntimeError holding the worker's error.
    """
    done = subprocess.run(
        [sys.executable, "-c", WORKER], input=cloudpickle.dumps((score, trial)), capture_output=True, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(done.stderr.decode())
    return float(done.stdout.decode())


def worker_search(
    score: Callable[[dict], float],
    ranges: dict,
    trials: int,
    search: str,
    seed: int,
    higher_is_better: bool,
) -> tuple[dict, pd.DataFrame]:
    """The plain random search, with each trial scored in a WORKER process (``score_in_worker``), as Ray scores it."""
    return random_search(lambda trial: score_in_worker(score, trial), ranges, trials, search, seed, higher_is_better)


def tuned_settings() -> dict:
    """A deep copy of EXPERIMENT with a tune section of two trials."""
    tune = {"metric": "auc", "trials": 2, "search": "random", "ranges": {"num_leaves": [2, 15]}}
    return copy.deepcopy(EXPERIMENT) | {"tune": tune}


def test_a_trial_pickled_by_the_name_of_its_module_fails_in_a_worker_that_cannot_import_the_toolkit(tmp_path):
    # As every trial of the first tuned job on Snowflake failed.
    with pytest.raises(RuntimeError, match="No module named 'at_ds_toolkit'"):
        run(tmp_path, tuned_settings(), tuner=worker_search)


def test_a_trial_with_the_toolkit_pickled_whole_scores_in_a_worker_as_it_scores_in_its_own_process(tmp_path):
    # As pickle_toolkit_by_value does to Ray's copy of cloudpickle in a job.
    cloudpickle.register_pickle_by_value(at_ds_toolkit)
    try:
        run(tmp_path, tuned_settings(), name="worker", tuner=worker_search)
    finally:
        cloudpickle.unregister_pickle_by_value(at_ds_toolkit)
    run(tmp_path, tuned_settings(), name="here")

    in_worker = pd.read_csv(tmp_path / "worker" / "trials.csv")
    pd.testing.assert_frame_equal(in_worker, pd.read_csv(tmp_path / "here" / "trials.csv"))
