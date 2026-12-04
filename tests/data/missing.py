"""Hand-built data for the missing summary tests."""

NAN = float("nan")

# Six readings that use sentinels for missing: -999 for numbers, "" for text.
# Counting na_values=[-999, ""] as missing:
# - "code" (integers) has two -999s, so 2 missing.
# - "label" (strings) has one "" and one null, so 2 missing.
# - "score" (floats) has one -999.0, one NaN and one null, so 3 missing.
# - "flag" (booleans) has nothing missing.
# Without na_values only the null and NaN count: "label" 1, "score" 2.
SENTINELS = {
    "code": [1, -999, 3, 4, -999, 6],
    "label": ["a", "", "b", None, "c", "d"],
    "score": [0.5, -999.0, NAN, 1.5, None, 2.5],
    "flag": [True, False, True, True, False, False],
}
