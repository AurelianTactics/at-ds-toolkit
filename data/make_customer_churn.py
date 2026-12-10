"""Write the demo dataset: a synthetic, seeded, messy customer-churn CSV.

Run from the repo root with ``uv run python data/make_customer_churn.py``.
It writes ``data/customer_churn.csv`` beside this script, or the path given
as its one argument. The seed is fixed, so every run writes the same CSV.
This script is not part of the installed package.

Every person, email and phone number is made up. Emails use the reserved
``example`` domains and phone numbers the fictional 555-01xx range.

The mess, column by column:

- fake PII: ``full_name``, ``email``, ``phone`` (in three formats), ``dob``,
  and ``contact``, a column of emails whose name gives nothing away;
- ``income``: skewed, with -999 as a sentinel and some missing values;
- ``tenure_months``: skewed, most customers are recent;
- ``job_title``: hundreds of levels, many over 30 characters;
- ``plan``: "" as a sentinel (written as a quoted empty string, so polars
  reads it as text; pandas needs ``converters={"plan": str}``);
- ``autopay``: True/False;
- ``signup_date``: a date and time;
- ``country`` and ``data_version``: constant;
- ``account_type`` and ``is_test``: near-constant;
- ``churned``: the 0/1 target, about one customer in four;
- ``customer_id``: a key, unique but for a few ids reused on different
  customers;
- ``referral_source``: a handful of sources, each written several ways
  (case, spaces at the end, a dash or underscore for a space), with some
  missing values;
- ``support_note``: a text column, about 30% missing, with ``none`` as a
  sentinel; complaints (price, outages, cancelling) are more common among
  churned customers. It holds no names, emails or phone numbers;
- 10 duplicate rows, which repeat their ``customer_id`` too.

``customer_id``, ``referral_source`` and ``support_note`` are drawn from a
second seeded generator, so adding them left the values of the columns
before them as they were.

The columns added for EDA v5 come last, drawn from a third seeded
generator for the same reason:

- ``exit_survey_score``: 1 to 5 for churned customers and missing for the
  rest, so it leaks the target, is mostly missing and has few distinct
  values.
- ``device_os`` and ``app_version``: missing in the same rows, about a
  fifth of them, as if both came from a second source that some
  customers are not in.
- ``tenure_years``: ``tenure_months`` divided by 12, rounded to one
  decimal, so it nearly copies ``tenure_months``.
- ``channel`` (web or store) and ``offer`` (discount or bundle): churn is
  low where a discount meets the web or a bundle meets the store, and high
  in the other two cells. Each says little about churn alone and a lot
  together.

The column added for EDA v6 comes last of all, drawn from a fourth seeded
generator for the same reason:

- ``last_updated``: a date and time, a second date column to compare with
  ``signup_date``. It is missing for about 60% of customers (never
  updated), equal to ``signup_date`` for about 10%, and later for the rest,
  by anything from minutes to a few years, most often weeks or months.

Missing values are written as empty fields.
"""

import csv
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

SEED = 2026
ID_REFERRAL_NOTE_SEED = 2027
EDA_V5_SEED = 2028
EDA_V6_SEED = 2029
N_UNIQUE_ROWS = 4990
N_DUPLICATE_ROWS = 10

FIRST_NAMES = [
    "Ada",
    "Ben",
    "Carla",
    "Dev",
    "Elena",
    "Femi",
    "Grace",
    "Hiro",
    "Ines",
    "Jamal",
    "Kofi",
    "Lena",
    "Marco",
    "Nadia",
    "Omar",
    "Priya",
    "Quinn",
    "Rosa",
    "Sam",
    "Tara",
    "Uma",
    "Victor",
    "Wen",
    "Ximena",
    "Yusuf",
    "Zoe",
    "Aaron",
    "Bea",
    "Chen",
    "Dana",
]
LAST_NAMES = [
    "Abbott",
    "Banerjee",
    "Castillo",
    "Dubois",
    "Eriksen",
    "Fischer",
    "Gonzalez",
    "Haddad",
    "Ivanova",
    "Jensen",
    "Kowalski",
    "Larsen",
    "Moreau",
    "Nakamura",
    "Okafor",
    "Petrov",
    "Quintero",
    "Rossi",
    "Silva",
    "Tanaka",
    "Underwood",
    "Varga",
    "Weber",
    "Yilmaz",
    "Zhang",
]
EMAIL_DOMAINS = ["example.com", "example.org", "example.net"]
CONTACT_WORDS = ["sunny", "otter", "maple", "comet", "river", "pixel", "cedar", "ember", "nova", "quartz"]
AREA_CODES = ["212", "312", "415", "512", "617", "702", "808", "917"]

SENIORITIES = ["", "Junior ", "Senior ", "Lead ", "Principal ", "Associate "]
FIELDS = [
    "Customer Success",
    "Data Engineering",
    "Regional Sales",
    "Supply Chain",
    "Human Resources",
    "Financial Planning and Analysis",
    "Clinical Research",
    "Marketing Operations",
    "Software Development",
    "Facilities",
    "Legal and Compliance",
    "Product Design",
]
ROLES = ["Manager", "Specialist", "Coordinator", "Analyst", "Director"]
REGIONS = ["", "", "", ", North America Region", ", Europe, Middle East and Africa"]

PLANS = ["basic", "standard", "premium", ""]
PLAN_SHARES = [0.45, 0.30, 0.17, 0.08]

N_REUSED_IDS = 6

# Each source, then the other ways it is written. No source holds a word
# that screen_pii takes for a PII column name (such as "social" or "email").
REFERRAL_SOURCES = {
    "Web Search": ["web search", "WEB SEARCH", "Web Search ", "web-search", "web_search"],
    "Friend": ["friend", "FRIEND", "Friend "],
    "Podcast": ["podcast", "Podcast "],
    "Online Ad": ["online ad", "Online-Ad", "online_ad"],
    "Partner Store": ["partner store", "Partner Store ", "partner-store"],
}
REFERRAL_SHARES = [0.35, 0.25, 0.15, 0.15, 0.10]

# The pieces a support note is built from: "Customer <piece>." once or twice.
COMPLAINTS = [
    "said the price went up again",
    "thinks the monthly price is too high",
    "reported an outage in the evening",
    "lost service during another outage",
    "asked how to cancel before the renewal",
    "wants to cancel the subscription",
]
EXIT_SURVEY_SHARES = [0.35, 0.30, 0.20, 0.10, 0.05]  # of the scores 1 to 5

LAST_UPDATED_SHARES = [0.6, 0.1, 0.3]  # missing, equal to signup_date, later
MEAN_DAYS_TO_UPDATE = 120  # for the later ones

DEVICE_OSES = ["iOS", "Android"]
# Written with two dots, so neither pandas nor polars reads them as numbers.
APP_VERSIONS = ["4.8.2", "5.0.1", "5.1.0", "5.2.3"]

REQUESTS = [
    "asked how to update the billing details",
    "wanted help setting up autopay",
    "asked about adding a second user",
    "requested a copy of the last invoice",
    "said the new dashboard is easy to use",
    "thanked the team for the quick help",
]


def with_missing(rng: np.random.Generator, values: list, share: float) -> list:
    """Return values with about share of them replaced by None (missing)."""
    missing = rng.random(len(values)) < share
    return [None if gone else value for value, gone in zip(values, missing)]


def first_and_last_names(rng: np.random.Generator, n: int) -> tuple[list[str], list[str]]:
    """Make n first names and n last names."""
    firsts = [str(name) for name in rng.choice(FIRST_NAMES, n)]
    lasts = [str(name) for name in rng.choice(LAST_NAMES, n)]
    return firsts, lasts


def emails(rng: np.random.Generator, firsts: list[str], lasts: list[str]) -> list[str]:
    """Make an email from each first and last name, like ada.rossi42@example.com."""
    numbers = rng.integers(1, 100, len(firsts))
    domains = rng.choice(EMAIL_DOMAINS, len(firsts))
    return [
        f"{first.lower()}.{last.lower()}{number}@{domain}"
        for first, last, number, domain in zip(firsts, lasts, numbers, domains)
    ]


def contact_emails(rng: np.random.Generator, n: int) -> list[str]:
    """Make n emails that share nothing with the names, like otter317@example.net."""
    words = rng.choice(CONTACT_WORDS, n)
    numbers = rng.integers(100, 1000, n)
    domains = rng.choice(EMAIL_DOMAINS, n)
    return [f"{word}{number}@{domain}" for word, number, domain in zip(words, numbers, domains)]


def phones(rng: np.random.Generator, n: int) -> list[str]:
    """Make n fictional 555-01xx phone numbers, each in one of three formats."""
    areas = rng.choice(AREA_CODES, n)
    lines = rng.integers(0, 100, n)
    formats = rng.integers(0, 3, n)
    numbers = []
    for area, line, form in zip(areas, lines, formats):
        if form == 0:
            numbers.append(f"({area}) 555-01{line:02d}")
        elif form == 1:
            numbers.append(f"{area}-555-01{line:02d}")
        else:
            numbers.append(f"+1 {area} 555 01{line:02d}")
    return numbers


def birth_dates(rng: np.random.Generator, n: int) -> list[str]:
    """Make n dates of birth between 1940 and 2005, as YYYY-MM-DD."""
    first, last = date(1940, 1, 1), date(2005, 12, 31)
    days = rng.integers(0, (last - first).days + 1, n)
    return [(first + timedelta(days=int(day))).isoformat() for day in days]


def signup_times(rng: np.random.Generator, n: int) -> list[str]:
    """Make n signup dates and times in 2019 to 2024, as YYYY-MM-DD HH:MM:SS."""
    first = datetime(2019, 1, 1)
    seconds = rng.integers(0, 6 * 365 * 24 * 3600, n)
    return [(first + timedelta(seconds=int(second))).isoformat(sep=" ") for second in seconds]


def job_titles(rng: np.random.Generator, n: int) -> list[str]:
    """Make n job titles, a few common and a long tail, many over 30 characters."""
    titles = [
        f"{seniority}{field} {role}{region}"
        for seniority in SENIORITIES
        for field in FIELDS
        for role in ROLES
        for region in dict.fromkeys(REGIONS)
    ]
    # Zipf-like weights, in a shuffled order, so the common titles are not all alike.
    weights = 1 / np.arange(1, len(titles) + 1)
    weights = rng.permutation(weights)
    return [str(title) for title in rng.choice(titles, n, p=weights / weights.sum())]


def incomes(rng: np.random.Generator, n: int) -> list[int | None]:
    """Make n skewed yearly incomes in whole dollars; about 4% are -999 and 3% missing."""
    values = [int(round(value, -2)) for value in rng.lognormal(mean=10.8, sigma=0.6, size=n)]
    sentinel = rng.random(n) < 0.04
    values = [-999 if is_sentinel else value for value, is_sentinel in zip(values, sentinel)]
    return with_missing(rng, values, 0.03)


def churned(rng: np.random.Generator, tenure: np.ndarray, plans: list[str], autopay: np.ndarray) -> list[int]:
    """Draw the 0/1 target: churn is likelier for new customers, the basic plan and no autopay."""
    logit = -0.6 - 0.04 * tenure + 0.8 * np.array([plan == "basic" for plan in plans]) - 0.7 * autopay
    chance = 1 / (1 + np.exp(-logit))
    return [int(value) for value in rng.random(len(tenure)) < chance]


def customer_rows(rng: np.random.Generator, n: int) -> list[dict]:
    """Make n customers, one dict per row, with the columns in order."""
    firsts, lasts = first_and_last_names(rng, n)
    tenure = np.minimum(rng.geometric(1 / 18, n) - 1, 72)
    plans = [str(plan) for plan in rng.choice(PLANS, n, p=PLAN_SHARES)]
    autopay = rng.random(n) < 0.6
    columns = {
        "full_name": with_missing(rng, [f"{first} {last}" for first, last in zip(firsts, lasts)], 0.02),
        "email": with_missing(rng, emails(rng, firsts, lasts), 0.05),
        "phone": with_missing(rng, phones(rng, n), 0.08),
        "dob": with_missing(rng, birth_dates(rng, n), 0.04),
        "contact": with_missing(rng, contact_emails(rng, n), 0.15),
        "signup_date": signup_times(rng, n),
        "plan": plans,
        "autopay": [bool(value) for value in autopay],
        "tenure_months": [int(value) for value in tenure],
        "income": incomes(rng, n),
        "job_title": with_missing(rng, job_titles(rng, n), 0.06),
        "country": ["US"] * n,
        "data_version": [2] * n,
        "account_type": ["business" if value < 0.005 else "personal" for value in rng.random(n)],
        "is_test": [int(value < 0.002) for value in rng.random(n)],
        "churned": churned(rng, tenure, plans, autopay),
    }
    return [dict(zip(columns, values)) for values in zip(*columns.values())]


def customer_ids(rng: np.random.Generator, n: int) -> list[str]:
    """Make n customer ids, like C01234, unique but for N_REUSED_IDS ids each given to a second customer."""
    ids = [f"C{number:05d}" for number in rng.permutation(n)]
    reused = rng.choice(n, 2 * N_REUSED_IDS, replace=False)
    for source, copy in zip(reused[:N_REUSED_IDS], reused[N_REUSED_IDS:]):
        ids[copy] = ids[source]
    return ids


def referral_sources(rng: np.random.Generator, n: int) -> list[str | None]:
    """Make n referral sources: mostly written the usual way, about 20% another way, about 5% missing."""
    sources = rng.choice(list(REFERRAL_SOURCES), n, p=REFERRAL_SHARES)
    written_otherwise = rng.random(n) < 0.2
    values = [
        str(rng.choice(REFERRAL_SOURCES[source])) if otherwise else str(source)
        for source, otherwise in zip(sources, written_otherwise)
    ]
    return with_missing(rng, values, 0.05)


def support_notes(rng: np.random.Generator, churned: list[int]) -> list[str | None]:
    """Make one support note per customer.

    About 30% are missing and about 5% the sentinel "none". The rest are one
    or two sentences, each a complaint with chance 0.6 for a churned
    customer and 0.15 for any other.
    """
    notes = []
    for has_churned in churned:
        n_sentences = rng.integers(1, 3)
        complaint_chance = 0.6 if has_churned else 0.15
        sentences = [
            f"Customer {rng.choice(COMPLAINTS if rng.random() < complaint_chance else REQUESTS)}."
            for _ in range(n_sentences)
        ]
        notes.append(" ".join(sentences))
    sentinel = rng.random(len(notes)) < 0.05
    notes = ["none" if is_sentinel else note for note, is_sentinel in zip(notes, sentinel)]
    return with_missing(rng, notes, 0.3)


def with_id_referral_and_note(rng: np.random.Generator, rows: list[dict]) -> list[dict]:
    """Return rows with customer_id, referral_source and support_note added last, drawn from rng."""
    ids = customer_ids(rng, len(rows))
    sources = referral_sources(rng, len(rows))
    notes = support_notes(rng, [row["churned"] for row in rows])
    return [
        {**row, "customer_id": id_, "referral_source": source, "support_note": note}
        for row, id_, source, note in zip(rows, ids, sources, notes)
    ]


def exit_survey_scores(rng: np.random.Generator, churned: list[int]) -> list[int | None]:
    """Make one exit survey score from 1 to 5 per churned customer, low scores the most common; missing for the rest."""
    scores = rng.choice(np.arange(1, 6), len(churned), p=EXIT_SURVEY_SHARES)
    return [int(score) if has_churned else None for score, has_churned in zip(scores, churned)]


def device_oses_and_app_versions(rng: np.random.Generator, n: int) -> tuple[list[str | None], list[str | None]]:
    """Make n device systems and n app versions, both missing in the same rows, about 20% of them."""
    device_oses = [str(value) for value in rng.choice(DEVICE_OSES, n)]
    app_versions = [str(value) for value in rng.choice(APP_VERSIONS, n)]
    missing = rng.random(n) < 0.2
    device_oses = [None if gone else value for value, gone in zip(device_oses, missing)]
    app_versions = [None if gone else value for value, gone in zip(app_versions, missing)]
    return device_oses, app_versions


def channels_and_offers(rng: np.random.Generator, churned: list[int]) -> tuple[list[str], list[str]]:
    """Make one channel (web or store) and one offer (discount or bundle) per customer.

    The channel is web or store with even chances. The offer is then picked
    so that the customer lands in a high-churn cell (a bundle on the web, a
    discount in the store) with chance 0.85 if churned and 0.35 if not. A
    high-churn cell is as likely as a low one on either channel, so each
    offer is too, for churned customers and the rest alike: alone, neither
    column says much about churn; together, they say a lot.
    """
    channels = [str(value) for value in rng.choice(["web", "store"], len(churned))]
    high_churn_cell = rng.random(len(churned)) < np.where(np.array(churned) == 1, 0.85, 0.35)
    offers = [
        ("bundle" if high else "discount") if channel == "web" else ("discount" if high else "bundle")
        for channel, high in zip(channels, high_churn_cell)
    ]
    return channels, offers


def with_eda_v5_columns(rng: np.random.Generator, rows: list[dict]) -> list[dict]:
    """Return rows with the columns added for EDA v5 last, drawn from rng."""
    churned = [row["churned"] for row in rows]
    scores = exit_survey_scores(rng, churned)
    device_oses, app_versions = device_oses_and_app_versions(rng, len(rows))
    channels, offers = channels_and_offers(rng, churned)
    return [
        {
            **row,
            "exit_survey_score": score,
            "device_os": device_os,
            "app_version": app_version,
            "tenure_years": round(row["tenure_months"] / 12, 1),
            "channel": channel,
            "offer": offer,
        }
        for row, score, device_os, app_version, channel, offer in zip(
            rows, scores, device_oses, app_versions, channels, offers
        )
    ]


def last_updated_times(rng: np.random.Generator, signup_dates: list[str]) -> list[str | None]:
    """Make one last-updated date and time per customer, as YYYY-MM-DD HH:MM:SS.

    Each is missing, equal to the customer's signup date, or later than it
    by a number of seconds drawn from an exponential distribution with a
    mean of MEAN_DAYS_TO_UPDATE days, at least one second; the three in the
    shares of LAST_UPDATED_SHARES.
    """
    groups = rng.choice(["missing", "same", "later"], len(signup_dates), p=LAST_UPDATED_SHARES)
    seconds = rng.exponential(MEAN_DAYS_TO_UPDATE * 24 * 3600, len(signup_dates))
    times = []
    for signup, group, second in zip(signup_dates, groups, seconds):
        if group == "missing":
            times.append(None)
        elif group == "same":
            times.append(signup)
        else:
            later = datetime.fromisoformat(signup) + timedelta(seconds=max(1, int(second)))
            times.append(later.isoformat(sep=" "))
    return times


def with_eda_v6_column(rng: np.random.Generator, rows: list[dict]) -> list[dict]:
    """Return rows with last_updated, the column added for EDA v6, last, drawn from rng."""
    times = last_updated_times(rng, [row["signup_date"] for row in rows])
    return [{**row, "last_updated": time} for row, time in zip(rows, times)]


def with_duplicates(rng: np.random.Generator, rows: list[dict], n_duplicates: int) -> list[dict]:
    """Return rows with n_duplicates copies of random rows put back in at random places."""
    copies = rng.choice(len(rows), n_duplicates, replace=False)
    order = rng.permutation(np.concatenate([np.arange(len(rows)), copies]))
    return [rows[index] for index in order]


def write_csv(rows: list[dict], path: Path) -> None:
    """Write rows to a CSV with \\n line endings.

    Text is quoted, so "" stays apart from a missing value, which is
    written as an empty field.
    """
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), quoting=csv.QUOTE_STRINGS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Write the demo CSV, seeded, to the path given as the one argument, else to data/customer_churn.csv."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "customer_churn.csv"
    rng = np.random.default_rng(SEED)
    # customer_id, referral_source and support_note come from a second generator, so the first one
    # makes the same draws as before they were added.
    id_referral_note_rng = np.random.default_rng(ID_REFERRAL_NOTE_SEED)
    # The columns added for EDA v5 come from a third generator, for the same reason.
    eda_v5_rng = np.random.default_rng(EDA_V5_SEED)
    # The column added for EDA v6 comes from a fourth generator, for the same reason.
    eda_v6_rng = np.random.default_rng(EDA_V6_SEED)
    rows = customer_rows(rng, N_UNIQUE_ROWS)
    rows = with_id_referral_and_note(id_referral_note_rng, rows)
    rows = with_eda_v5_columns(eda_v5_rng, rows)
    rows = with_eda_v6_column(eda_v6_rng, rows)
    rows = with_duplicates(rng, rows, N_DUPLICATE_ROWS)
    write_csv(rows, path)


if __name__ == "__main__":
    main()
