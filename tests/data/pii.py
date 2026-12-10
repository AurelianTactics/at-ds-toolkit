"""Hand-built data for the screen_pii tests."""

from datetime import datetime

import pandas as pd
import polars as pl

# Five customers with three PII columns and one that is not PII.
# Masked, each distinct non-missing value becomes <column>_<k>, k counting
# from 1 in order of first appearance; a repeat keeps its stand-in and a
# missing value stays missing:
# - "email" (text): ann (1), bob (2), missing, ann again (1), cy (3).
# - "zip" (integers): 10001 (1), 20002 (2), 10001 again (1), 30003 (3), 20002 again (2).
# - "dob" (datetimes): 1980-01-02 (1), 1975-06-30 (2), 1980-01-02 again (1), missing, 1990-12-01 (3).
# - "plan" is not PII and is never named.
CUSTOMERS = {
    "email": ["ann@example.com", "bob@example.com", None, "ann@example.com", "cy@example.com"],
    "zip": [10001, 20002, 10001, 30003, 20002],
    "dob": [
        datetime(1980, 1, 2),
        datetime(1975, 6, 30),
        datetime(1980, 1, 2),
        None,
        datetime(1990, 12, 1),
    ],
    "plan": ["basic", "pro", "basic", None, "pro"],
}

MASKED_EMAIL = ["email_1", "email_2", None, "email_1", "email_3"]
MASKED_ZIP = ["zip_1", "zip_2", "zip_1", "zip_3", "zip_2"]
MASKED_DOB = ["dob_1", "dob_2", "dob_1", None, "dob_3"]

# A float column with a NaN and a None, both missing (pandas stores the
# None as NaN too): 1.5 (1), NaN stays missing, 2.5 (2), None stays
# missing, 1.5 again (1).
SCORES = {"score": [1.5, float("nan"), 2.5, None, 1.5]}
MASKED_SCORE = ["score_1", None, "score_2", None, "score_1"]

# A column with every value missing, of no particular type: masked, it stays all missing.
ALL_MISSING = {"email": [None, None, None]}
MASKED_ALL_MISSING = [None, None, None]

# Names, for a category column (polars Categorical): Ann (1), Bob (2), missing, Ann again (1).
NAMES = ["Ann", "Bob", None, "Ann"]
MASKED_NAMES = ["name_1", "name_2", None, "name_1"]


def names(library):
    """NAMES as a category column, "name", for library ("pandas" or "polars").

    A pandas category column, or a polars Categorical column.
    """
    if library == "pandas":
        return pd.DataFrame({"name": pd.Series(NAMES, dtype="category")})
    return pl.DataFrame({"name": pl.Series(NAMES, dtype=pl.Categorical)})


# --- Sentinels -----------------------------------------------------------------
# Masked, a text sentinel of the possible sentinel data check stays as
# written; it is matched with spaces at the ends stripped, and lowercased.
# The other values count from 1 in order of first appearance among the
# values that are masked, so no number is used up by a sentinel:
# "" stays, ann (1), "NA" stays, missing stays missing, "   " (only spaces,
# "" once stripped) stays, bob (2), ann again (1), " Null " ("null" once
# stripped and lowercased) stays.
EMAIL_SENTINELS = {
    "email": ["", "ann@example.com", "NA", None, "   ", "bob@example.com", "ann@example.com", " Null "],
}
MASKED_EMAIL_SENTINELS = ["", "email_1", "NA", None, "   ", "email_2", "email_1", " Null "]

# The possible sentinel findings of the masked column: each sentinel as
# written, in 1 of 8 rows, ties going to the value that sorts first as text.
EMAIL_SENTINELS_FOUND = [
    ("email", "possible sentinel", "value '' in 1 of 8 rows (12.5%)"),
    ("email", "possible sentinel", "value '   ' in 1 of 8 rows (12.5%)"),
    ("email", "possible sentinel", "value ' Null ' in 1 of 8 rows (12.5%)"),
    ("email", "possible sentinel", "value 'NA' in 1 of 8 rows (12.5%)"),
]

# A category column (polars Categorical) holding a sentinel: Ann (1),
# "unknown" stays, missing, Bob (2), Ann again (1).
NAME_SENTINELS = ["Ann", "unknown", None, "Bob", "Ann"]
MASKED_NAME_SENTINELS = ["name_1", "unknown", None, "name_2", "name_1"]


def name_sentinels(library):
    """NAME_SENTINELS as a category column, "name", for library ("pandas" or "polars")."""
    if library == "pandas":
        return pd.DataFrame({"name": pd.Series(NAME_SENTINELS, dtype="category")})
    return pl.DataFrame({"name": pl.Series(NAME_SENTINELS, dtype=pl.Categorical)})


# --- Suggestions ---------------------------------------------------------------
# Every column not named is checked, and each one that looks like PII is
# printed on its own line with its reasons, in column order.

# A text column whose name says nothing, but whose values are emails:
# all 3 of its non-missing values are emails, which is more than half.
CONTACTS = {
    "contact": ["ann@example.com", "bob@example.org", None, "cy@example.net"],
    "plan": ["basic", "pro", "basic", "pro"],
}
CONTACTS_LINES = ["Not screened, may be PII: contact (values look like emails)"]

# Column names that look like PII, each with the reason printed for it. The
# name, lowercased, contains one of the PII words, or has "ip" as a whole
# word once split on anything that is not a letter.
PII_NAMES = [
    ("full_name", "name contains 'name'"),
    ("Email", "name contains 'email'"),
    ("PHONE_NO", "name contains 'phone'"),
    ("mobile", "name contains 'mobile'"),
    ("ssn", "name contains 'ssn'"),
    ("social_security", "name contains 'social'"),
    ("dob", "name contains 'dob'"),
    ("place_of_birth", "name contains 'birth'"),
    ("home_address", "name contains 'address'"),
    ("street", "name contains 'street'"),
    ("zipcode", "name contains 'zip'"),
    ("postal_code", "name contains 'postal'"),
    ("passport_number", "name contains 'passport'"),
    ("drivers_license", "name contains 'license'"),
    ("ip", "name has the word 'ip'"),
    ("server_IP", "name has the word 'ip'"),
    ("ip-v4", "name has the word 'ip'"),
]

# The values of the one text column put under each of those names: plain
# words, so only the name can make the column look like PII.
PLAIN_WORDS = ["a", "b", "c"]

# Nothing here looks like PII: "ship" and "tip" hold the letters "ip" but
# not the word, and no value is an email, a phone number or an SSN.
NOTHING_TO_SUGGEST = {
    "ship": ["Titanic", "Olympic", "Britannic"],
    "tip": [1.5, 2.0, 0.0],
    "plan": ["basic", "pro", None],
}
NOTHING_LINES = ["No other column looks like PII."]

# Text columns caught by their values only, one per kind of value:
# - "reach": phone numbers, 7 to 15 digits with an optional "+", spaces,
#   dots, dashes or parentheses; 3 of 4 match ("call me" does not).
# - "tax_id": US SSNs, ddd-dd-dddd; 3 of 3 match. An SSN also has the
#   digits and dashes of a phone number, but counts as an SSN only.
# - "notes": exactly half (2 of 4) are phone numbers, which is not more
#   than half, so it is not flagged; "555-12" has too few digits (5) and
#   "1234567890123456" too many (16).
# - "account": phone-like numbers, but stored as integers, not text, so
#   its values are never checked.
LOOKALIKE_VALUES = {
    "reach": ["(555) 123-4567", "+1 555.987.6543", "call me", "5551234567"],
    "tax_id": ["123-45-6789", None, "987-65-4321", "111-22-3333"],
    "notes": ["555-123-4567", "555-12", "+44 20 7946 0958", "1234567890123456"],
    "account": [5551234567, 5559876543, 5550001111, 5552223333],
}
LOOKALIKE_VALUES_LINES = [
    "Not screened, may be PII: reach (values look like phone numbers)",
    "Not screened, may be PII: tax_id (values look like SSNs)",
]

# A pandas object column of numbers and text mixed, which polars cannot
# hold: only its text values are checked. "5550001111" is a phone number,
# 1 of the 4 values; the two integers have a phone number's digits, but are
# not text, so they never count, and the column is not flagged.
MIXED_VALUES = {"reach": [5551234567, "call me", 5559876543, "5550001111"]}

# Suggested for both reasons: its name contains "email", and so do its values.
BOTH_REASONS = {"work_email": ["ann@example.com", "bob@example.org"], "plan": ["basic", "pro"]}
BOTH_REASONS_LINES = ["Not screened, may be PII: work_email (name contains 'email', values look like emails)"]

# Only the first 1,000 non-missing values are checked: 1,000 plain words,
# then 1,001 emails. All 2,001 have more emails than not, but the first
# 1,000 have none, so "contact" is not flagged.
WORDS_THEN_EMAILS = {"contact": ["hello"] * 1000 + ["ann@example.com"] * 1001}
