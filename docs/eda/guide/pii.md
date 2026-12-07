# `pii`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `screen_pii`

**What it is**

The PII screen, run first, before anything is shown. It masks the PII columns the owner names, giving each distinct value a stand-in such as `email_1` [pseudonymization], or clears them, and prints the other columns whose names or values look like PII. It answers "is any column that could identify a person still in view?"

**What to look for**

- Each `Not screened, may be PII` line, with its reasons. In the demo data, naming `full_name`, `email`, `phone` and `dob` leaves `contact (values look like emails)`: add it and run again.
- `No other column looks like PII.` once every suggestion is named.
- Mask or clear: a masked column still shows which rows share a value and which are missing, so it can still be counted; a cleared column keeps only its name.

**Traps**

- It masks whole values only. PII written inside a longer value, such as a phone number inside a note, is neither found nor hidden, and the text functions show it.
- A column it does not suggest may still be a PII column. It reads names against a fixed word list and checks a text column's first 1,000 values for emails, SSNs and phone numbers; names in a column called `holder` pass. Only the owner decides.
- Each distinct value gets its own stand-in, so `(212) 555-0162` and `212-555-0162` get two stand-ins, as if they were two people.
- A masked column is text, whatever its dtype was.

**Read more**

- [Wikipedia: Personal data](https://en.wikipedia.org/wiki/Personal_data), on what counts as personally identifiable information.
- [Wikipedia: Pseudonymization](https://en.wikipedia.org/wiki/Pseudonymization), the name used elsewhere for masking.

What it shows and returns: [`screen_pii` in the function catalogue](../functions/pii.md#screen_pii).
