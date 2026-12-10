"""The demo dataset: a synthetic, seeded, messy customer-churn CSV.

data/make_customer_churn.py writes data/customer_churn.csv. The CSV is
committed, so the notebooks and tests need no generation step. These tests
check that the script rebuilds the committed CSV exactly, and that the CSV,
read as the demo notebooks read it, holds the mess the toolkit is built for.
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import polars as pl

from at_ds_toolkit import modelling
from at_ds_toolkit.eda import pandas_eda, polars_eda
from at_ds_toolkit.eda.pandas_eda.pii import EMAIL as PII_EMAIL
from at_ds_toolkit.eda.pandas_eda.pii import PHONE as PII_PHONE
from at_ds_toolkit.eda.pandas_eda.pii import SSN as PII_SSN

DATA_DIR = Path(__file__).parent.parent / "data"
CHURN_CSV = DATA_DIR / "customer_churn.csv"
GENERATOR = DATA_DIR / "make_customer_churn.py"

EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[a-z]+")

# One CSV field as written: quoted (a "" inside is one quote) or not.
FIELD = r'(?:"(?:[^"]|"")*"|[^,"]*)'
# The first 19 fields of a line: the columns the CSV had before EDA v5 added six.
FIRST_19_FIELDS = re.compile(rf"{FIELD}(?:,{FIELD}){{18}}")
# The SHA-256 of the committed CSV's text before EDA v5, when it had those 19 columns only.
FIRST_19_COLUMNS_SHA256 = "11d6c5714e09f489e4d921a7b2e523e615aca253e257bddde089ca79a695f6c5"
# The first 25 fields of a line: the columns the CSV had before EDA v6 added last_updated.
FIRST_25_FIELDS = re.compile(rf"{FIELD}(?:,{FIELD}){{24}}")
# The SHA-256 of the committed CSV's text before EDA v6, when it had those 25 columns only.
FIRST_25_COLUMNS_SHA256 = "c2ba9ca14fcdf3f9cc57d55b97928dba107d9bff8051fc4d3b9644bde60b8189"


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


def test_the_first_19_columns_are_as_they_were_before_eda_v5():
    # Each line cut to its first 19 fields, as written, quotes and all, so "" stays apart from missing.
    lines = CHURN_CSV.read_text(encoding="utf-8").splitlines()
    first_19 = "\n".join(FIRST_19_FIELDS.match(line).group(0) for line in lines)

    assert hashlib.sha256(first_19.encode("utf-8")).hexdigest() == FIRST_19_COLUMNS_SHA256


def test_the_first_25_columns_are_as_they_were_before_eda_v6():
    # Each line cut to its first 25 fields, as written, quotes and all, so "" stays apart from missing.
    lines = CHURN_CSV.read_text(encoding="utf-8").splitlines()
    first_25 = "\n".join(FIRST_25_FIELDS.match(line).group(0) for line in lines)

    assert hashlib.sha256(first_25.encode("utf-8")).hexdigest() == FIRST_25_COLUMNS_SHA256


def test_demo_data_has_exactly_5000_rows(churn_pd, churn_pl):
    assert len(churn_pd) == 5000
    assert churn_pl.height == 5000


def test_demo_data_has_every_listed_column(churn_pd):
    listed = [
        "full_name",
        "email",
        "phone",
        "dob",
        "contact",  # fake PII
        "income",
        "tenure_months",  # skewed numbers
        "job_title",
        "plan",
        "autopay",
        "signup_date",
        "churned",
    ]

    assert set(listed) <= set(churn_pd.columns)


def test_the_columns_added_later_come_last_in_the_order_they_were_added(churn_pd, churn_pl):
    # Three from the second generator, then those EDA v5 added from the third, then EDA v6's from the fourth.
    added = [
        "customer_id",
        "referral_source",
        "support_note",
        "exit_survey_score",
        "device_os",
        "app_version",
        "tenure_years",
        "channel",
        "offer",
        "last_updated",
    ]

    assert list(churn_pd.columns[-len(added) :]) == added
    assert churn_pl.columns[-len(added) :] == added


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
    assert pd.api.types.is_datetime64_any_dtype(churn_pd["last_updated"])
    assert churn_pl.schema["dob"] == pl.Date
    assert isinstance(churn_pl.schema["signup_date"], pl.Datetime)
    assert isinstance(churn_pl.schema["last_updated"], pl.Datetime)


def test_last_updated_is_mostly_missing_and_else_equal_to_or_later_than_signup_date(churn_pd, churn_pl):
    updated = churn_pd["last_updated"]
    signup = churn_pd["signup_date"]
    has_date = updated.notna()

    assert updated.isna().mean() > 0.5
    assert (updated[has_date] == signup[has_date]).sum() > 0
    assert (updated[has_date] > signup[has_date]).sum() > 0
    assert (updated[has_date] < signup[has_date]).sum() == 0
    # polars reads the same values.
    from_pandas = [None if pd.isna(value) else value.to_pydatetime() for value in updated]
    assert from_pandas == churn_pl["last_updated"].to_list()


def test_autopay_is_boolean_and_churned_is_0_or_1(churn_pd, churn_pl):
    assert churn_pd["autopay"].dtype == bool
    assert churn_pl.schema["autopay"] == pl.Boolean
    assert set(churn_pd["churned"]) == {0, 1}
    assert set(churn_pl["churned"]) == {0, 1}


def test_some_rows_are_duplicates(churn_pd):
    assert churn_pd.duplicated().sum() > 0


def test_customer_id_has_duplicate_keys_beyond_those_of_the_duplicate_rows(churn_pd):
    duplicate_rows = churn_pd[churn_pd.duplicated()]
    distinct_rows = churn_pd.drop_duplicates()

    assert churn_pd["customer_id"].isna().sum() == 0
    # Every duplicate row repeats its key, and some different customers share a key too.
    assert duplicate_rows["customer_id"].isin(distinct_rows["customer_id"]).all()
    assert distinct_rows["customer_id"].duplicated().sum() > 0


def shared_form(level):
    """The level lowercased, each run of characters other than letters and digits made one space, then stripped."""
    return re.sub(r"[^a-z0-9]+", " ", level.lower()).strip()


def test_referral_source_has_levels_that_differ_only_by_case_spacing_or_punctuation(churn_pd):
    levels = set(churn_pd["referral_source"].dropna())

    assert churn_pd["referral_source"].isna().sum() > 0
    assert len({shared_form(level) for level in levels}) < len(levels)
    # Each kind of difference is there: case, a space at the end, and a dash or underscore for a space.
    assert {"Friend", "FRIEND"} <= levels
    assert {"Podcast", "Podcast "} <= levels
    assert {"Web Search", "web-search", "web_search"} <= levels


def test_no_referral_source_level_would_be_taken_for_a_pii_column_name(churn_pd, capsys):
    # A level becomes a column name in a cross table, so screen_pii must not suggest it.
    for level in churn_pd["referral_source"].dropna().unique():
        pandas_eda.screen_pii(pd.DataFrame({level: [1]}), [])

        assert capsys.readouterr().out == "No other column looks like PII.\n"


def test_support_note_has_missing_values_and_the_none_sentinel(churn_pd):
    notes = churn_pd["support_note"]

    assert 0.25 < notes.isna().mean() < 0.35
    assert (notes == "none").sum() > 0


def test_support_note_is_read_the_same_by_pandas_and_polars(churn_pd, churn_pl):
    from_pandas = [None if pd.isna(note) else note for note in churn_pd["support_note"]]

    assert from_pandas == churn_pl["support_note"].to_list()


def test_support_note_matches_none_of_screen_pii_value_patterns(churn_pd):
    for note in churn_pd["support_note"].dropna():
        for pattern in (PII_EMAIL, PII_SSN, PII_PHONE):
            assert re.fullmatch(pattern, note) is None


def test_support_note_complains_more_often_for_churned_customers(churn_pd):
    notes = churn_pd["support_note"]
    written = notes.notna() & (notes != "none")
    complains = notes.str.contains("price|outage|cancel", na=False)

    churned_share = complains[written & (churn_pd["churned"] == 1)].mean()
    other_share = complains[written & (churn_pd["churned"] == 0)].mean()

    assert churned_share > 2 * other_share


def test_screen_pii_suggests_no_column_once_the_demo_pii_columns_are_named(churn_pd, churn_pl, capsys):
    # The demo notebooks name these five; no other column, the newest included, looks like PII.
    pii_columns = ["full_name", "email", "phone", "dob", "contact"]

    pandas_eda.screen_pii(churn_pd, pii_columns)
    polars_eda.screen_pii(churn_pl, pii_columns)

    assert capsys.readouterr().out == "No other column looks like PII.\n" * 2


def test_exit_survey_score_is_1_to_5_for_churned_customers_and_missing_for_the_rest(churn_pd, churn_pl):
    scores = churn_pd["exit_survey_score"]
    has_churned = churn_pd["churned"] == 1

    assert scores.notna().equals(has_churned)
    assert set(scores.dropna()) == {1, 2, 3, 4, 5}
    assert churn_pl.schema["exit_survey_score"] == pl.Int64


def test_exit_survey_score_is_mostly_missing_and_leaks_the_target(churn_pd):
    ranked = pandas_eda.rank_features(churn_pd, "churned", columns=["exit_survey_score"])

    assert churn_pd["exit_survey_score"].isna().mean() > 0.5
    # Its (missing) level holds every customer who stayed, so its levels tell the classes apart.
    assert ranked.loc[0, "cramers_v"] > 0.9


def test_device_os_and_app_version_are_missing_in_the_same_rows_about_a_fifth_of_them(churn_pd):
    missing_os = churn_pd["device_os"].isna()

    assert missing_os.equals(churn_pd["app_version"].isna())
    assert 0.15 < missing_os.mean() < 0.25


def test_device_os_and_app_version_are_text_read_the_same_by_pandas_and_polars(churn_pd, churn_pl):
    for name in ["device_os", "app_version"]:
        from_pandas = [None if pd.isna(value) else value for value in churn_pd[name]]

        assert churn_pl.schema[name] == pl.String
        assert from_pandas == churn_pl[name].to_list()


def test_tenure_years_is_tenure_months_over_12_to_one_decimal(churn_pd, churn_pl):
    # Worked by hand: 0 months is 0.0 years, 13 is 1.1, 33 is 2.8 (2.75 rounded), 72 is 6.0.
    years_for = {0: 0.0, 13: 1.1, 33: 2.8, 72: 6.0}
    months = churn_pd["tenure_months"]

    for month, years in years_for.items():
        assert (churn_pd.loc[months == month, "tenure_years"] == years).all()
    assert ((churn_pd["tenure_years"] - months / 12).abs() <= 0.05 + 1e-9).all()
    assert churn_pl.schema["tenure_years"] == pl.Float64
    # So the two nearly copy each other: a strongly correlated pair.
    assert months.corr(churn_pd["tenure_years"]) > 0.99


def test_channel_and_offer_each_have_two_levels_and_no_missing_values(churn_pd, churn_pl):
    assert set(churn_pd["channel"]) == {"web", "store"}
    assert set(churn_pd["offer"]) == {"discount", "bundle"}
    assert churn_pl.schema["channel"] == pl.String
    assert churn_pl.schema["offer"] == pl.String


def test_channel_and_offer_say_little_alone(churn_pd):
    ranked = pandas_eda.rank_features(churn_pd, "churned", columns=["channel", "offer"])

    assert (ranked["cramers_v"] < 0.05).all()


def test_channel_and_offer_say_a_lot_together(churn_pd):
    rates = churn_pd.groupby(["channel", "offer"])["churned"].mean()
    low = [rates["web", "discount"], rates["store", "bundle"]]
    high = [rates["web", "bundle"], rates["store", "discount"]]

    # A discount on the web or a bundle in the store keeps customers; the other two cells lose them.
    assert max(low) < min(high)
    assert rates.max() - rates.min() >= 0.30


def test_channel_and_offer_are_the_top_feature_pair(churn_model_pd):
    table = modelling.top_feature_pairs(churn_model_pd, "churned")

    assert table.loc[0, ["feature_a", "feature_b"]].tolist() == ["channel", "offer"]


def test_quick_importance_with_the_leaked_column_prints_the_leakage_line(churn_model_pd, capsys):
    table = modelling.quick_importance(churn_model_pd, "churned")

    assert "An AUC of 0.95 or above is rarely real" in capsys.readouterr().out
    assert table.loc[0, "feature"] == "exit_survey_score"


def test_quick_importance_without_the_leaked_column_prints_no_leakage_line(churn_model_pd, capsys):
    modelling.quick_importance(churn_model_pd.drop(columns=["exit_survey_score"]), "churned")

    assert "An AUC of 0.95 or above is rarely real" not in capsys.readouterr().out
