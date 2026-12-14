"""The demo project's treatment and feature functions, on the customer-churn demo data.

The pull settings (``pull.yaml``) and the features settings
(``features.yaml``) name these functions; each stage looks them up here by
name and applies them in the order its settings list them. Each takes a
DataFrame and returns a new DataFrame, leaving the one it is given as it
was, so any of them can be called in a notebook on a sample.

No feature function fits anything (ADR 0006): each row's features come
from that row's own values.
"""

import pandas as pd

# The value the demo data's income column holds where the income is not known.
INCOME_SENTINEL = -999

# --- Treatment functions, listed in pull.yaml --------------------------------


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with every repeat of a whole row dropped, keeping its first."""
    return df.drop_duplicates()


def drop_reused_customer_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows whose ``customer_id`` no other row holds: an id reused on different customers names neither."""
    return df[~df["customer_id"].duplicated(keep=False)]


def mark_sentinels_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with the sentinels made missing: an ``income`` of -999 and a ``plan`` of ``""``."""
    return df.assign(
        income=df["income"].mask(df["income"].eq(INCOME_SENTINEL)),
        plan=df["plan"].mask(df["plan"].eq("")),
    )


def tidy_referral_source(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with each referral source written one way: lower case, no spaces at the end, a space for - or _."""
    tidy = df["referral_source"].str.strip().str.lower().str.replace(r"[-_]", " ", regex=True)
    return df.assign(referral_source=tidy)


# --- Feature functions, listed in features.yaml ------------------------------


def add_channel_and_offer(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with ``channel_and_offer``: the channel and the offer as one level, such as ``web, discount``.

    Churn in the demo data follows the two together and hardly either alone,
    so the pair as one level shows it to a model with no interactions.
    """
    return df.assign(channel_and_offer=df["channel"] + ", " + df["offer"])


def add_days_to_last_update(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with ``days_to_last_update``: the days from signing up to the last update, missing if none."""
    return df.assign(days_to_last_update=(df["last_updated"] - df["signup_date"]).dt.total_seconds() / 86_400)
