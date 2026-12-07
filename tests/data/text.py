"""Hand-built data for the text function tests, with expected values."""

import math

import pandas as pd

NAN = float("nan")

# --- text_length_summary -----------------------------------------------------

# Five rows with one column per case to check. Words are the pieces between
# spaces, so several spaces in a row, and spaces at the ends, add no words.
# - "note": "late delivery" twice (13 characters, 2 words), "great  service
#   here" with two spaces in a row (19 characters, 3 words), the empty
#   string "" (0 characters, 0 words) and one missing value. So n 4,
#   n_unique 3; characters 0, 13, 13, 19 and words 0, 2, 2, 3.
# - "tag": "a b c" (5 characters, 3 words), " x " with spaces at both ends
#   (3 characters, 1 word), "yy" (2 characters, 1 word) and two missing
#   values. So n 3, n_unique 3; characters 2, 3, 5 and words 1, 1, 3.
# - "reply": missing in every row, so n 0 and no statistics.
# - "score": integers, not strings, so it is not a text column.
NOTES = {
    "note": ["late delivery", "great  service here", None, "late delivery", ""],
    "tag": ["a b c", " x ", None, None, "yy"],
    "reply": [None] * 5,
    "score": [1, 2, 3, 4, 5],
}

LENGTH_COLUMNS = [
    "n",
    "n_unique",
    "chars_min",
    "chars_median",
    "chars_mean",
    "chars_max",
    "words_min",
    "words_median",
    "words_mean",
    "words_max",
]


def length_table(rows):
    """Build a text_length_summary table from {column name: [n, n_unique, chars_min, ...]}, with its dtypes."""
    table = pd.DataFrame.from_dict(rows, orient="index", columns=LENGTH_COLUMNS)
    statistics = {name: "float64" for name in LENGTH_COLUMNS[2:]}
    return table.astype({"n": "int64", "n_unique": "int64", **statistics})


def notes_lengths():
    """The text length summary of NOTES' "note", "tag" and "reply", worked by hand above.

    - "note": characters 0, 13, 13, 19: median 13, mean 45 / 4 = 11.25.
      Words 0, 2, 2, 3: median 2, mean 7 / 4 = 1.75.
    - "tag": characters 2, 3, 5: median 3, mean 10 / 3. Words 1, 1, 3:
      median 1, mean 5 / 3.
    - "reply": n 0, n_unique 0, every statistic missing.
    """
    return length_table(
        {
            "note": [4, 3, 0, 13, 11.25, 19, 0, 2, 1.75, 3],
            "tag": [3, 3, 2, 3, 10 / 3, 5, 1, 1, 5 / 3, 3],
            "reply": [0, 0, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],
        }
    )


def notes_lengths_display():
    """The text length summary of NOTES' "note", "tag" and "reply" as displayed.

    The column names move from the index into a ``column`` column, and
    floats are rounded to 3 decimals: 10 / 3 shows as 3.333 and 5 / 3 as 1.667.
    """
    return pd.DataFrame(
        {
            "column": ["note", "tag", "reply"],
            "n": [4, 3, 0],
            "n_unique": [3, 3, 0],
            "chars_min": [0.0, 2.0, NAN],
            "chars_median": [13.0, 3.0, NAN],
            "chars_mean": [11.25, 3.333, NAN],
            "chars_max": [19.0, 5.0, NAN],
            "words_min": [0.0, 1.0, NAN],
            "words_median": [2.0, 1.0, NAN],
            "words_mean": [1.75, 1.667, NAN],
            "words_max": [3.0, 3.0, NAN],
        }
    )


# --- top_ngrams --------------------------------------------------------------

# Six rows. Words are lowercased runs of two or more letters or digits, so
# "a" is no word and "Slow," is "slow". Stop words go before n-grams are
# formed. scikit-learn's English stop words include "the", "was", "again",
# "a" and "and"; none of the other words here is one.
# - "review": five non-missing values.
#   1. "Slow, slow slow delivery!": slow slow slow delivery
#   2. "The delivery was late": delivery late ("the" and "was" are stop words)
#   3. missing
#   4. "late again": late ("again" is a stop word)
#   5. "a": no words
#   6. "Delivery fine": delivery fine
# - "tag": only stop words, so no words are left.
# - "reply": missing in every row.
# - "topic": two non-missing values, "price" and "price outage".
# - "score": integers, not strings, so it is not a text column.
REVIEWS = {
    "review": ["Slow, slow slow delivery!", "The delivery was late", None, "late again", "a", "Delivery fine"],
    "tag": ["the", None, "and", None, None, None],
    "reply": [None] * 6,
    "topic": ["price", None, None, "price outage", None, None],
    "score": [1, 2, 3, 4, 5, 6],
}


def ngram_table(rows):
    """Build a top_ngrams table from (column, ngram, n, pct_rows) rows, with a plain 0..n index."""
    table = pd.DataFrame(rows, columns=["column", "ngram", "n", "pct_rows"])
    return table.astype({"column": "object", "ngram": "object", "n": "int64", "pct_rows": "float64"})


def review_words():
    """The single words of REVIEWS' "review", English stop words removed, worked by hand above.

    Of the 5 non-missing rows: "delivery" 3 times, in rows 1, 2 and 6 (60%);
    "slow" 3 times, all in row 1 (20%); "late" twice, in rows 2 and 4
    (40%); "fine" once, in row 6 (20%). "delivery" and "slow" tie on 3, so
    "delivery" comes first: it sorts first as text.
    """
    return ngram_table(
        [
            ("review", "delivery", 3, 60.0),
            ("review", "slow", 3, 20.0),
            ("review", "late", 2, 40.0),
            ("review", "fine", 1, 20.0),
        ]
    )


def review_pairs():
    """The pairs of words (n=2) of REVIEWS' "review", English stop words removed first.

    Row 1 gives "slow slow" twice and "slow delivery"; row 2, with "the" and
    "was" gone, gives "delivery late"; row 6 gives "delivery fine". Rows 4
    and 5 have fewer than two words left. "slow slow" is 2 times in 1 row of
    5 (20%); the other three tie on 1 and come in the order they sort.
    """
    return ngram_table(
        [
            ("review", "slow slow", 2, 20.0),
            ("review", "delivery fine", 1, 20.0),
            ("review", "delivery late", 1, 20.0),
            ("review", "slow delivery", 1, 20.0),
        ]
    )


def review_words_with_stop_words():
    """The single words of REVIEWS' "review" with stop_words=None: every word is kept.

    As in review_words, plus "again" (row 4), "the" and "was" (row 2), each
    once in 1 row of 5. "a" is still no word: it has one letter.
    """
    return ngram_table(
        [
            ("review", "delivery", 3, 60.0),
            ("review", "slow", 3, 20.0),
            ("review", "late", 2, 40.0),
            ("review", "again", 1, 20.0),
            ("review", "fine", 1, 20.0),
            ("review", "the", 1, 20.0),
            ("review", "was", 1, 20.0),
        ]
    )


def review_words_without_slow_and_the():
    """The single words of REVIEWS' "review" with stop_words=["slow", "the"]: only those two go."""
    return ngram_table(
        [
            ("review", "delivery", 3, 60.0),
            ("review", "late", 2, 40.0),
            ("review", "again", 1, 20.0),
            ("review", "fine", 1, 20.0),
            ("review", "was", 1, 20.0),
        ]
    )


def reviews_words_top_2():
    """The top 2 single words of each of REVIEWS' "review", "tag", "reply" and "topic", in one table.

    "review" keeps "delivery" and "slow" (see review_words). "tag" holds only
    stop words and "reply" no values, so they add no rows. "topic" has 2
    non-missing rows: "price" twice (100%), "outage" once (50%).
    """
    return ngram_table(
        [
            ("review", "delivery", 3, 60.0),
            ("review", "slow", 3, 20.0),
            ("topic", "price", 2, 100.0),
            ("topic", "outage", 1, 50.0),
        ]
    )


# Three rows, so each percent of rows is a third or two.
THIRDS = {"note": ["price", "price outage", "late"]}


def thirds_words_display():
    """The single words of THIRDS' "note" as displayed, rounded to 3 decimals.

    "price" is in 2 rows of 3 (66.667%); "late" and "outage" in 1 (33.333%).
    """
    return ngram_table(
        [
            ("note", "price", 2, 66.667),
            ("note", "late", 1, 33.333),
            ("note", "outage", 1, 33.333),
        ]
    )


def many_notes(n_rows):
    """Make a dict of n_rows notes, "note", for the polars max_rows tests.

    Row i reads "word<i mod 37> other<i mod 11>", so the counts of a random
    sample of rows differ from those of all rows.
    """
    return {"note": [f"word{i % 37} other{i % 11}" for i in range(n_rows)]}


# --- top_tfidf ---------------------------------------------------------------

# Four rows: "red red blue", "blue green", a missing value and "the", which
# has no words once the stop word goes. So 3 non-missing rows.
COLOURS = {"note": ["red red blue", "blue green", None, "the"]}


def tfidf_table(rows):
    """Build a top_tfidf table from (column, ngram, tfidf_mean) rows, with a plain 0..n index."""
    table = pd.DataFrame(rows, columns=["column", "ngram", "tfidf_mean"])
    return table.astype({"column": "object", "ngram": "object", "tfidf_mean": "float64"})


def colours_tfidf():
    """The mean TF-IDF weight of each word of COLOURS' "note", worked by hand.

    scikit-learn's default TF-IDF weight of a word in a row is its count in
    the row times its idf, ln((1 + rows) / (1 + rows with the word)) + 1,
    then each row's weights are scaled to a length of 1 (divided by the
    square root of their sum of squares). There are 3 rows:
    - idf: red and green are in 1 row, 1 + ln(4 / 2); blue in 2, 1 + ln(4 / 3).
    - row 1: red 2 * idf(red), blue idf(blue), scaled.
    - row 2: blue idf(blue), green idf(green), scaled.
    - row 3 ("the"): no words, every weight 0.
    The mean of each word is its sum over the 3 rows over 3: blue 0.320,
    red 0.312, green 0.265. Blue comes first though red appears more often.
    """
    idf_once = 1 + math.log(4 / 2)
    idf_twice = 1 + math.log(4 / 3)
    row_1 = math.hypot(2 * idf_once, idf_twice)
    row_2 = math.hypot(idf_twice, idf_once)
    return tfidf_table(
        [
            ("note", "blue", (idf_twice / row_1 + idf_twice / row_2) / 3),
            ("note", "red", 2 * idf_once / row_1 / 3),
            ("note", "green", idf_once / row_2 / 3),
        ]
    )


# Two rows: "dog cat" and "bird". Every word is in 1 row of 2, so all have
# the same idf. Row 1 scales cat and dog to 1 / sqrt(2) each; row 2 scales
# bird to 1. Means over 2 rows: bird 0.5, cat and dog 1 / (2 * sqrt(2)) each.
PETS = {"note": ["dog cat", "bird"]}


def pets_tfidf():
    """The mean TF-IDF weights of PETS' "note": cat and dog tie, and cat sorts first."""
    return tfidf_table(
        [
            ("note", "bird", 0.5),
            ("note", "cat", 1 / (2 * math.sqrt(2))),
            ("note", "dog", 1 / (2 * math.sqrt(2))),
        ]
    )


def pets_tfidf_display():
    """The mean TF-IDF weights of PETS' "note" as displayed, rounded to 3 decimals."""
    return tfidf_table([("note", "bird", 0.5), ("note", "cat", 0.354), ("note", "dog", 0.354)])


# --- nmf_topics --------------------------------------------------------------

# Thirteen rows: two groups that share no words, and a few rows that belong
# to no topic. "the" is an English stop word; no other word here is one.
# - rows 1 to 6 are about money: "price" in all 6, "refund" in 4, "charge" in 2.
# - rows 7 to 10 are about the network: "outage", "network" and "signal",
#   each in 3 of the 4.
# - row 11 is missing, so there are 12 non-missing rows.
# - row 12, "the", has no words once the stop word goes, and row 13's
#   "lonely" is in only 1 row, so it is left out: these two rows have no
#   weight on any topic and belong to none.
# - "score": integers, not strings, so it is not a text column.
# So the money topic is the strongest topic of 6 rows (50% of 12) and the
# network topic of 4 (33.333%).
TOPICS = {
    "note": [
        "price refund charge",
        "price refund",
        "refund price",
        "price charge",
        "price refund",
        "price",
        "outage network",
        "network signal",
        "signal outage",
        "outage network signal",
        None,
        "the",
        "lonely",
    ],
    "score": list(range(13)),
}

MONEY_WORDS = {"price", "refund", "charge"}
NETWORK_WORDS = {"outage", "network", "signal"}
