"""PII screen of a polars DataFrame: mask or clear the PII columns the owner names."""

import re

import polars as pl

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


def screen_pii(df: pl.DataFrame, columns: list[str], method: str = "mask") -> pl.DataFrame:
    """Return a copy of df with the named PII columns masked or cleared.

    - ``method="mask"``: each distinct non-missing value of a column becomes
      ``<column>_<k>``, where k counts from 1 in order of first appearance,
      so a value that repeats keeps its stand-in. A text sentinel of the
      possible sentinel data check (``""``, ``"NA"``, ``"null"``, ``"none"``,
      ``"?"``, ``"unknown"``; see DEFAULT_SENTINELS) in a String,
      Categorical or Enum column is left as it is, matched as that check
      matches it: with spaces at the ends stripped, and lowercased, so a
      value of only spaces is one too. It identifies no one, gets no
      stand-in and uses up no k, and ``findings`` still finds it. Missing
      values (null, and NaN as in pandas) stay missing, as null. The
      column becomes text (String) whatever its dtype.
    - ``method="clear"``: every value of a column becomes missing; the
      column keeps its name.

    Only the owner decides which columns are PII; the other columns are
    returned as they are. A column named twice is screened once. ``df``
    itself is not changed.

    It also prints the other columns (those not in ``columns``) that look
    like PII, one line each with its reasons, in column order, for the
    owner to add and run again; it never changes them. A column looks like
    PII when its name, lowercased, contains one of PII_WORDS or has "ip" as
    a whole word, or, for a text (String) column, when more than half of
    its first 1,000 non-missing values fully match an email, an SSN or a
    phone number (see EMAIL, SSN, PHONE). With no such column, it prints
    one line saying so. ``screen_pii(df, [])`` changes nothing and only
    prints these. The lines are the same as pandas'.

    Prints the suggestions and displays no table; returns the screened
    copy as a polars DataFrame, not pandas (see ADR 0001), so it can be
    passed to every other polars function. Raises a ValueError for a
    column not in ``df`` or a ``method`` other than "mask" or "clear".
    """
    if method not in ("mask", "clear"):
        raise ValueError(f"method must be 'mask' or 'clear', not {method!r}.")
    _check_columns_exist(df, columns)
    # A column named twice is screened once, as in pandas (with_columns refuses a name twice).
    columns = list(dict.fromkeys(columns))

    if method == "mask":
        screened = df.with_columns([_mask(df[name]) for name in columns])
    else:
        # Cleared: all missing, with no particular type (polars Null), like pandas' all-None object column.
        screened = df.with_columns([pl.lit(None).alias(name) for name in columns])

    _print_suggestions(df, columns)
    return screened


def _print_suggestions(df: pl.DataFrame, columns: list[str]) -> None:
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


def _pii_reasons(df: pl.DataFrame, name: str) -> list[str]:
    """Why the column ``name`` of df looks like PII, by its name and, for a text column, its values; empty if it does not.

    Each reason says what was found, such as "values look like emails",
    and never quotes a value.
    """
    reasons = _name_reasons(name)
    # Only text (String) columns are checked by value; Categorical is not, as category is not in pandas.
    if df[name].dtype == pl.String:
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


def _value_reasons(column: pl.Series) -> list[str]:
    """Why a text column's values look like PII.

    They do when more than half of its first 1,000 non-missing values fully
    match one kind of PII value: emails, SSNs or phone numbers. A value
    shaped like an SSN also has the digits and dashes of a phone number;
    it counts as an SSN only.
    """
    values = column.drop_nulls().head(1000)
    # "^(?:...)$" makes str.contains match the whole value, like Python's re.fullmatch.
    email = values.str.contains(f"^(?:{EMAIL})$")
    ssn = values.str.contains(f"^(?:{SSN})$") & ~email
    phone = values.str.contains(f"^(?:{PHONE})$") & ~email & ~ssn
    kinds = {"emails": email, "SSNs": ssn, "phone numbers": phone}
    return [f"values look like {kind}" for kind, matches in kinds.items() if matches.sum() * 2 > len(values)]


def _mask(column: pl.Series) -> pl.Series:
    """Replace each distinct value with '<column>_<k>', k in order of first appearance, keeping the text sentinels.

    A text sentinel of DEFAULT_SENTINELS stays as written and uses up no k.
    Returns a String column, with null where the value was missing (null or NaN).
    """
    sentinel = _is_text_sentinel(column, DEFAULT_SENTINELS)
    # The values to mask: not missing and not a sentinel.
    values = column.filter(~sentinel).drop_nulls()
    if column.dtype.is_float():
        values = values.drop_nans()
    # The distinct values in order of first appearance, and a stand-in for each.
    first_seen = values.unique(maintain_order=True)
    stand_ins = [f"{column.name}_{k}" for k in range(1, len(first_seen) + 1)]
    # In pandas terms: column.map(dict(zip(first_seen, stand_ins))); anything else (missing, a sentinel) becomes null.
    masked = column.replace_strict(first_seen, stand_ins, default=None, return_dtype=pl.String)
    # Put each sentinel back as written: zip_with takes the first where sentinel is True, the second elsewhere.
    return column.cast(pl.String).zip_with(sentinel, masked)
