"""The demo dataset: a synthetic, seeded, messy customer-churn CSV.

data/make_customer_churn.py writes data/customer_churn.csv. The CSV is
committed, so the notebooks and tests need no generation step. These tests
check that the script rebuilds the committed CSV exactly, and that the CSV,
read as the demo notebooks read it, holds the mess the toolkit is built for.
"""

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import polars as pl

DATA_DIR = Path(__file__).parent.parent / "data"
CHURN_CSV = DATA_DIR / "customer_churn.csv"
GENERATOR = DATA_DIR / "make_customer_churn.py"

EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[a-z]+")


def make_csv(path):
    """Run the generator script, writing its CSV to path, and return the CSV's text."""
    subprocess.run([sys.executable, str(GENERATOR), str(path)], check=True)
    return path.read_text(encoding="utf-8")


def test_generator_rebuilds_the_committed_csv(tmp_path):
    first = make_csv(tmp_path / "first.csv")
    second = make_csv(tmp_path / "second.csv")

    assert first == second
    # read_text turns \r\n into \n, so a checkout with Windows line endings matches too.
    assert first == CHURN_CSV.read_text(encoding="utf-8")


def test_demo_data_has_exactly_5000_rows(churn_pd, churn_pl):
    assert len(churn_pd) == 5000
    assert churn_pl.height == 5000


def test_demo_data_has_every_listed_column(churn_pd):
    listed = [
        "full_name", "email", "phone", "dob", "contact",  # fake PII
        "income", "tenure_months",  # skewed numbers
        "job_title", "plan", "autopay", "signup_date", "churned",
    ]

    assert set(listed) <= set(churn_pd.columns)


def test_the_three_newest_columns_come_last_in_order(churn_pd, churn_pl):
    newest = ["customer_id", "referral_source", "support_note"]

    assert list(churn_pd.columns[-3:]) == newest
    assert churn_pl.columns[-3:] == newest


def test_income_uses_minus_999_as_a_sentinel(churn_pd, churn_pl):
    assert (churn_pd["income"] == -999).sum() > 0
    assert (churn_pl["income"] == -999).sum() > 0


def test_plan_uses_empty_text_as_a_sentinel_and_has_no_other_missing_values(churn_pd, churn_pl):
    assert (churn_pd["plan"] == "").sum() > 0
    assert churn_pd["plan"].isna().sum() == 0
    assert churn_pd["plan"].tolist() == churn_pl["plan"].to_list()


def test_contact_holds_emails_under_a_name_that_gives_nothing_away(churn_pd):
    contact = churn_pd["contact"].dropna()

    assert len(contact) > 0
    assert contact.map(lambda value: EMAIL.fullmatch(value) is not None).all()


def test_job_title_has_many_levels_and_long_labels(churn_pd):
    titles = churn_pd["job_title"].dropna()

    assert titles.nunique() > 50
    assert (titles.str.len() > 30).sum() > 0


def test_some_columns_are_constant_or_near_constant(churn_pd):
    top_share = churn_pd.apply(lambda column: column.value_counts(normalize=True, dropna=False).iloc[0])

    assert (top_share == 1).sum() >= 2
    assert ((top_share > 0.99) & (top_share < 1)).sum() >= 2


def test_dates_are_read_as_dates(churn_pd, churn_pl):
    assert pd.api.types.is_datetime64_any_dtype(churn_pd["dob"])
    assert pd.api.types.is_datetime64_any_dtype(churn_pd["signup_date"])
    assert churn_pl.schema["dob"] == pl.Date
    assert isinstance(churn_pl.schema["signup_date"], pl.Datetime)


def test_autopay_is_boolean_and_churned_is_0_or_1(churn_pd, churn_pl):
    assert churn_pd["autopay"].dtype == bool
    assert churn_pl.schema["autopay"] == pl.Boolean
    assert set(churn_pd["churned"]) == {0, 1}
    assert set(churn_pl["churned"]) == {0, 1}


def test_some_rows_are_duplicates(churn_pd):
    assert churn_pd.duplicated().sum() > 0
