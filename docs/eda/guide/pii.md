# `pii`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `screen_pii`

**What it is**

The PII screen, run before anything is shown: it masks the PII columns the owner names, giving each distinct value a stand-in such as `email_1` [pseudonymization], or clears them. It also prints the other columns whose names or values look like PII, to answer "could any column still identify a person?"

**What to look for**

- Each `Not screened, may be PII` line. In the demo data, naming `full_name`, `email`, `phone` and `dob` leaves `contact (values look like emails)`: add it and run again.
- Mask or clear: a masked column still shows which rows share a value, so it can be counted; a cleared column is all missing.
- The sentinels left in a masked column. Masking leaves a text sentinel such as `""`, `"NA"` or `"unknown"` as it is, since it identifies no one, so `findings` still reports it as a `possible sentinel` and `level_counts` shows it under its own name, beside the stand-ins.

**Traps**

- It masks whole values only. PII inside a longer value, such as a phone number in a note, is not found or hidden, and the text functions show it.
- A column it does not suggest may still be a PII column: it checks names against a word list, and a text column's first 1,000 values for emails, SSNs and phone numbers, so names in a column called `holder` pass. Only the owner decides.
- A masked column is text: a masked `dob` is no longer a date column.

**Read more**

- [Wikipedia: Personal data](https://en.wikipedia.org/wiki/Personal_data), on personally identifiable information.
- [Wikipedia: Pseudonymization](https://en.wikipedia.org/wiki/Pseudonymization)

What it shows and returns: [`screen_pii` in the function catalogue](../functions/pii.md#screen_pii).
