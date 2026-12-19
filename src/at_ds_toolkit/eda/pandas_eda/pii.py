"""PII screen of a pandas DataFrame: mask or clear the PII columns the owner names."""

import re

import pandas as pd

from ._helpers import DEFAULT_SENTINELS, _check_columns_exist, _is_text_sentinel

# A column name that contains one of these words (case ignored) looks like PII.
PII_WORDS = [
    "name",
    "email",
    "phone",
    "mobile",
    "ssn",
    "social",
    "dob",
    "birth",
    "address",
    "street",
    "zip",
    "postal",
    "passport",
    "license",
]

# A text value looks like PII when it fully matches one of these:
# - an email: something@something.something, with no spaces;
# - a US SSN: ddd-dd-dddd;
# - a phone number: an optional "+", then 7 to 15 digits, with spaces,
#   dots, dashes or parentheses anywhere among them.
EMAIL = r"[^@\s]+@[^@\s]+\.[^@\s]+"
SSN = r"\d{3}-\d{2}-\d{4}"
PHONE = r"\+?(?:[\s.\-()]*\d){7,15}[\s.\-()]*"


def screen_pii(df: pd.DataFrame, columns: list[str], method: str = "mask") -> pd.DataFrame:
    """Return df with the named PII columns masked or cleared, sharing the columns it did not screen.

    - ``method="mask"``: each distinct non-missing value of a column becomes
      ``<column>_<k>``, where k counts from 1 in order of first appearance,
      so a value that repeats keeps its stand-in. A text sentinel of the
      possible sentinel data check (``""``, ``"NA"``, ``"null"``, ``"none"``,
      ``"?"``, ``"unknown"``; see DEFAULT_SENTINELS) is left as it is,
      matched as that check matches it: with spaces at the ends stripped,
      and lowercased, so a value of only spaces is one too. It identifies
      no one, gets no stand-in and uses up no k, and ``findings`` still
      finds it. Missing values stay missing. The column becomes text
      whatever its dtype.
    - ``method="clear"``: every value of a column becomes missing; the
      column keeps its name.

    Only the owner decides which columns are PII; the other columns are
    returned as they are, not copied: the returned frame shares them with
    ``df``, and holds new columns only for those screened. A column named
    twice is screened once. ``df`` itself is not changed.

    It also prints the other columns (those not in ``columns``) that look
    like PII, one line each with its reasons, in column order, for the
    owner to add and run again; it never changes them. A column looks like
    PII when its name, lowercased, contains one of PII_WORDS or has "ip" as
    a whole word, or, for a text column, when more than half of its first
    1,000 non-missing values fully match an email, an SSN or a phone number
    (see EMAIL, SSN, PHONE). With no such column, it prints one line saying
    so. ``screen_pii(df, [])`` changes nothing and only prints these.

    Prints the suggestions and displays no table; returns the screened
    frame. Raises a ValueError for a column not in ``df`` or a ``method``
    other than "mask" or "clear".
    """
    if method not in ("mask", "clear"):
        raise ValueError(f"method must be 'mask' or 'clear', not {method!r}.")
    _check_columns_exist(df, columns)

    # A shallow copy: a new frame that shares every column's data with df. Each
    # screened column is then replaced by a new one, which leaves df as it was.
    screened = df.copy(deep=False)
    for name in columns:
        if method == "mask":
            screened[name] = _mask(screened[name])
        else:
            # Cleared: all missing, with no particular type (object, all None).
            screened[name] = pd.Series([None] * len(screened), index=screened.index, dtype="object")

    _print_suggestions(df, columns)
    return screened


def _print_suggestions(df: pd.DataFrame, columns: list[str]) -> None:
    """Print one line per column not in columns that looks like PII, with its reasons, in column order.

    Prints one line saying so when no such column is left.
    """
    suggested = False
    for name in df.columns:
        if name in columns:
            continue
        reasons = _pii_reasons(df, name)
        if reasons:
            print(f"Not screened, may be PII: {name} ({', '.join(reasons)})")
            suggested = True
    if not suggested:
        print("No other column looks like PII.")


def _pii_reasons(df: pd.DataFrame, name) -> list[str]:
    """Why the column ``name`` of df looks like PII, by its name and, for a text column, its values; empty if it does not.

    Each reason says what was found, such as "values look like emails",
    and never quotes a value. The training pipeline's pull stage calls it
    too, on the columns left after it drops its PII columns.
    """
    reasons = _name_reasons(str(name))
    if _is_text(df[name]):
        reasons += _value_reasons(df[name])
    return reasons


def _name_reasons(name: str) -> list[str]:
    """Why a column name looks like PII: it contains a PII word, or has 'ip' as a whole word (case ignored)."""
    name = name.lower()
    reasons = [f"name contains '{word}'" for word in PII_WORDS if word in name]
    # Whole words only, split on anything that is not a letter, so "ship" and "tip" do not count.
    if "ip" in re.split("[^a-z]+", name):
        reasons.append("name has the word 'ip'")
    return reasons


def _is_text(column: pd.Series) -> bool:
    """Whether a column holds text: object or string dtype (not category)."""
    return pd.api.types.is_object_dtype(column) or isinstance(column.dtype, pd.StringDtype)


def _value_reasons(column: pd.Series) -> list[str]:
    """Why a text column's values look like PII.

    They do when more than half of its first 1,000 non-missing values look
    like one kind of PII value (see _value_kind).
    """
    values = column.dropna().head(1000)
    counts = values.map(_value_kind).value_counts()
    return [f"values look like {kind}" for kind, n in counts.items() if n * 2 > len(values)]


def _value_kind(value) -> str | None:
    """The kind of PII value a value looks like ('emails', 'SSNs' or 'phone numbers'), or None.

    Only text counts, and it must match the whole value. A value shaped
    like an SSN also has the digits and dashes of a phone number; it
    counts as an SSN only.
    """
    if not isinstance(value, str):
        return None
    if re.fullmatch(EMAIL, value):
        return "emails"
    if re.fullmatch(SSN, value):
        return "SSNs"
    if re.fullmatch(PHONE, value):
        return "phone numbers"
    return None


def _mask(column: pd.Series) -> pd.Series:
    """Replace each distinct value with '<column>_<k>', k in order of first appearance, keeping the text sentinels.

    A text sentinel of DEFAULT_SENTINELS stays as written and uses up no k.
    Returns a text (object) column, with None where the value was missing.
    """
    sentinel = _is_text_sentinel(column, DEFAULT_SENTINELS)
    # factorize numbers the distinct values 0, 1, 2, ... in order of first appearance, -1 for missing.
    # The sentinels are made missing first, so that they get no number.
    codes, _ = pd.factorize(column.mask(sentinel))
    stand_ins = [f"{column.name}_{code + 1}" if code >= 0 else None for code in codes]
    masked = pd.Series(stand_ins, index=column.index, dtype="object")
    # Put each sentinel back as written.
    return masked.mask(sentinel, column.astype("object"))
