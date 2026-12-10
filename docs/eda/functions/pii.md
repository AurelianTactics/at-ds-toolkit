# `pii`

Part of the [function catalogue](index.md), which states the rules these entries share.

## `screen_pii`

```python
screen_pii(df, columns, method="mask")
```

Returns `df` with the PII columns named in `columns` masked or cleared. The returned frame shares the columns it did not screen with `df`, so screening one column does not copy the whole dataset, and holds new columns only for those screened; `df` itself is not changed. Run it first, before anything is shown.

`method="mask"` turns each distinct non-missing value into `<column>_<k>`, k counting from 1 in order of first appearance (a repeated value keeps its stand-in), keeps missing values missing, and makes the column text whatever its dtype. It leaves the text sentinels as they are: a value that, with spaces at the ends stripped and lowercased, is one of the default text sentinels of the `possible sentinel` data check of [`findings`](findings.md#findings) (`""`, `"NA"`, `"null"`, `"none"`, `"?"`, `"unknown"`), so a value of only spaces too. A sentinel identifies no one, gets no stand-in and uses up no k, and `findings` still finds it in the masked column. `method="clear"` makes every value of the column missing and keeps the column. A column named twice is screened once. An unknown column or any other `method` raises `ValueError`.

It also prints the other columns that look like PII, one line each with all of its reasons, in column order, such as `Not screened, may be PII: contact (values look like emails)`, so the owner can add them and run it again; it never changes them, and never suggests a column already named.

A column looks like PII when its name, lowercased, contains `name`, `email`, `phone`, `mobile`, `ssn`, `social`, `dob`, `birth`, `address`, `street`, `zip`, `postal`, `passport` or `license`, or has `ip` as a whole word (split on non-letters, so `ship` and `tip` do not count); or, for a text column only, when more than half of its first 1,000 non-missing values fully match an email, a US SSN (`ddd-dd-dddd`) or a phone number (7 to 15 digits with an optional `+`, spaces, dots, dashes or parentheses; a value shaped like an SSN counts as an SSN only).

When no other column looks like PII it prints `No other column looks like PII.` `screen_pii(df, [])` changes nothing and only prints the suggestions.

Shows no table. The polars version prints the same lines and returns a polars DataFrame, to pass to the other polars functions.

How to read it: [`screen_pii` in the reading guide](../guide/pii.md#screen_pii).
