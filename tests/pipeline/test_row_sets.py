"""Each row is assigned to the training, validation or test rows by a fixed hash of the split seed and one column's value, or by its date."""

import numpy as np
import pandas as pd
import pytest

from at_ds_toolkit import pipeline

from data.pipeline_row_sets import (
    DATE_SPLIT,
    DATED,
    DATED_ROW_SETS,
    HOUSEHOLD_ROW_SETS,
    HOUSEHOLDS,
    INTEGER_KEYS,
    KEYS,
    ROW_SETS_SEED_11,
    ROW_SETS_SEED_12,
    SAMPLED,
    SAMPLED_ROW_SETS,
    SAMPLED_SPLIT,
    SPLIT,
)


def test_assign_row_sets_puts_fixed_keys_in_fixed_row_sets():
    row_sets = pipeline.assign_row_sets(pd.DataFrame(KEYS), SPLIT, "customer_id")

    pd.testing.assert_series_equal(row_sets, pd.Series(ROW_SETS_SEED_11, name="row_set"))


def test_assign_row_sets_gives_other_row_sets_with_another_split_seed():
    row_sets = pipeline.assign_row_sets(pd.DataFrame(KEYS), SPLIT | {"seed": 12}, "customer_id")

    assert row_sets.tolist() == ROW_SETS_SEED_12


def test_assign_row_sets_hashes_an_integer_as_its_text():
    row_sets = pipeline.assign_row_sets(pd.DataFrame(INTEGER_KEYS), SPLIT, "customer_id")

    assert row_sets.tolist() == ["training"]


def test_assign_row_sets_gives_a_category_key_the_row_sets_of_the_same_keys_as_text():
    df = pd.DataFrame(KEYS).astype({"customer_id": "category"})

    row_sets = pipeline.assign_row_sets(df, SPLIT, "customer_id")

    pd.testing.assert_series_equal(row_sets, pd.Series(ROW_SETS_SEED_11, name="row_set"))


def test_assign_row_sets_keeps_the_rows_index():
    df = pd.DataFrame(KEYS, index=[10, 11, 12, 13, 14, 15, 16, 17])

    row_sets = pipeline.assign_row_sets(df, SPLIT, "customer_id")

    assert row_sets.index.tolist() == [10, 11, 12, 13, 14, 15, 16, 17]


def test_assign_row_sets_gives_a_key_the_same_row_set_whatever_the_order_of_the_rows():
    df = pd.DataFrame(KEYS).sample(frac=1, random_state=3)

    row_sets = pipeline.assign_row_sets(df, SPLIT, "customer_id")

    expected = dict(zip(KEYS["customer_id"], ROW_SETS_SEED_11))
    assert row_sets.tolist() == [expected[key] for key in df["customer_id"]]


def test_assign_row_sets_gives_a_key_the_same_row_set_whatever_other_rows_are_present():
    df = pd.DataFrame({"customer_id": ["C00008", "X1", "C00003", "X2", "X3", "C00007"]})

    row_sets = pipeline.assign_row_sets(df, SPLIT, "customer_id")

    assert row_sets[[0, 2, 5]].tolist() == ["training", "training", "test"]


def test_assign_row_sets_hashes_the_column_split_by_names_in_place_of_the_key():
    split = SPLIT | {"by": "customer"}

    row_sets = pipeline.assign_row_sets(pd.DataFrame(HOUSEHOLDS), split, "row_id")

    assert row_sets.tolist() == HOUSEHOLD_ROW_SETS


def test_assign_row_sets_gives_shares_near_the_rates():
    df = pd.DataFrame({"customer_id": [f"C{number:06d}" for number in range(20_000)]})
    split = {"method": "random", "seed": 11, "test_rate": 0.2, "validation_rate": 0.25}

    shares = pipeline.assign_row_sets(df, split, "customer_id").value_counts(normalize=True)

    # Test rows: 0.2 of all rows. Validation rows: 0.25 of the other 0.8, so 0.2. Training rows: the 0.6 left.
    assert shares["test"] == pytest.approx(0.2, abs=0.01)
    assert shares["validation"] == pytest.approx(0.2, abs=0.01)
    assert shares["training"] == pytest.approx(0.6, abs=0.01)


def test_assign_row_sets_says_the_hashed_column_has_missing_values():
    df = pd.DataFrame({"customer_id": ["C00001", None, np.nan]})

    with pytest.raises(ValueError, match=r"^Column 'customer_id', which the split hashes, has 2 missing values\.$"):
        pipeline.assign_row_sets(df, SPLIT, "customer_id")


def test_assign_row_sets_says_the_hashed_column_is_not_in_the_dataframe():
    with pytest.raises(ValueError, match=r"^Column 'household' is not in the DataFrame\.$"):
        pipeline.assign_row_sets(pd.DataFrame(KEYS), SPLIT | {"by": "household"}, "customer_id")


# --- the split by dates -----------------------------------------------------------------------------------------------


def test_assign_row_sets_by_dates_includes_the_first_and_last_day_of_each_range_and_leaves_out_the_other_rows():
    row_sets = pipeline.assign_row_sets(pd.DataFrame(DATED), DATE_SPLIT, "customer_id", "signup_date")

    pd.testing.assert_series_equal(row_sets, pd.Series(DATED_ROW_SETS, name="row_set"))


def test_assign_row_sets_by_dates_samples_the_validation_rows_from_the_training_range_by_the_hash():
    row_sets = pipeline.assign_row_sets(pd.DataFrame(SAMPLED), SAMPLED_SPLIT, "customer_id", "signup_date")

    pd.testing.assert_series_equal(row_sets, pd.Series(SAMPLED_ROW_SETS, name="row_set"))


def test_assign_row_sets_by_dates_samples_by_the_column_split_by_names():
    df = pd.DataFrame(HOUSEHOLDS).assign(signup_date=pd.Timestamp("2023-03-01"))
    split = SAMPLED_SPLIT | {"by": "customer"}

    row_sets = pipeline.assign_row_sets(df, split, "row_id", "signup_date")

    # C00007 0.2272 and C00001 0.3900 are below 0.45, C00003 0.7479 is not.
    assert row_sets.tolist() == ["validation", "validation", "validation", "training", "validation", "validation"]


def test_assign_row_sets_by_dates_samples_a_category_column_as_the_same_values_as_text():
    df = pd.DataFrame(HOUSEHOLDS).assign(signup_date=pd.Timestamp("2023-03-01")).astype({"customer": "category"})
    split = SAMPLED_SPLIT | {"by": "customer"}

    row_sets = pipeline.assign_row_sets(df, split, "row_id", "signup_date")

    # As in the test above, where the column holds the same values as text.
    assert row_sets.tolist() == ["validation", "validation", "validation", "training", "validation", "validation"]


def test_assign_row_sets_by_dates_gives_a_validation_share_of_the_training_range_near_the_rate():
    df = pd.DataFrame(
        {
            "customer_id": [f"C{number:06d}" for number in range(20_000)],
            "signup_date": pd.Timestamp("2023-03-01"),
        }
    )

    shares = pipeline.assign_row_sets(df, SAMPLED_SPLIT, "customer_id", "signup_date").value_counts(normalize=True)

    assert shares["validation"] == pytest.approx(0.45, abs=0.01)
    assert shares["training"] == pytest.approx(0.55, abs=0.01)


def test_assign_row_sets_by_dates_hashes_only_the_rows_of_the_training_range():
    df = pd.DataFrame(SAMPLED)
    df.loc[[6, 7], "customer_id"] = None

    row_sets = pipeline.assign_row_sets(df, SAMPLED_SPLIT, "customer_id", "signup_date")

    assert row_sets.tolist() == SAMPLED_ROW_SETS


def test_assign_row_sets_by_dates_says_the_hashed_column_has_missing_values_in_the_training_range():
    df = pd.DataFrame(SAMPLED)
    df.loc[0, "customer_id"] = None

    with pytest.raises(ValueError, match=r"^Column 'customer_id', which the split hashes, has 1 missing values\.$"):
        pipeline.assign_row_sets(df, SAMPLED_SPLIT, "customer_id", "signup_date")


def test_assign_row_sets_by_dates_says_the_date_column_is_not_in_the_dataframe():
    with pytest.raises(ValueError, match=r"^Column 'signup_date' is not in the DataFrame\.$"):
        pipeline.assign_row_sets(pd.DataFrame(KEYS), DATE_SPLIT, "customer_id", "signup_date")


def test_assign_row_sets_by_dates_says_the_date_column_must_be_a_datetime64_column():
    df = pd.DataFrame(DATED).astype({"signup_date": str})

    with pytest.raises(
        ValueError,
        match=r"^Column 'signup_date', which the split by dates reads, must be a datetime64 column, not object\.$",
    ):
        pipeline.assign_row_sets(df, DATE_SPLIT, "customer_id", "signup_date")
