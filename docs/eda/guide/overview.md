# `overview`

Part of the [reading guide](index.md), which explains the four parts of an entry.

## `overview`

**What it is**

The first look at a dataset as a whole: its rows and columns, each column's dtype and non-missing count, its memory use and its duplicate rows. It answers "what have I got, and is it what I expected?"

**What to look for**

- A row count far from the one you expected: a file cut short, or a join that repeated rows.
- Numbers held as strings (`object` in pandas): often a stray value such as `"unknown"`, which `level_counts` will show.
- A non-missing count below the row count: run `missing_summary`.
- Duplicate rows, such as the 10 in the demo data. Decide whether they are real repeats or a loading mistake, then check the key with `duplicate_keys`.

**Traps**

- A sentinel counts as present: the 195 `-999`s in `income` are non-missing here. `missing_summary` counts them once they are named in `na_values`.
- Two rows for the same customer that differ in one column are not duplicate rows; `duplicate_keys` finds them.
- A dtype says how a column is stored, not what it means: the 0/1 `churned` is a numeric column, so it is summarised as numbers, though it holds two classes.

**Read more**

- [Wikipedia: Data profiling](https://en.wikipedia.org/wiki/Data_profiling), on the first checks of a dataset.
- [pandas: `DataFrame.info`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.info.html)
- [pandas: `DataFrame.duplicated`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.duplicated.html)

What it shows and returns: [`overview` in the function catalogue](../functions/overview.md#overview).

## `duplicate_keys`

**What it is**

Checks a key: the column, or columns taken together, meant to identify each row [a primary key]. It lists the duplicate keys, the key values that more than one row has, and how many rows have each. It answers "does each row stand for one thing?"

**What to look for**

- The printed count of rows that share their key. Zero means the key holds.
- That count set against `overview`'s duplicate rows. In the demo data `customer_id` has 16 duplicate keys and the data has 10 duplicate rows: 10 keys come from repeated rows, which can be dropped, and 6 are shared by rows that differ, which need a look.
- A key value with far more rows than the rest: often a default such as `0` or `UNKNOWN`, not a real customer.

**Traps**

- The table stops at `top_n` keys; the printed counts cover them all.
- Rows with a missing key value are left out, so a key that is often missing can look clean. Read the line that counts them.
- A key written two ways, such as `C00252` and `c00252`, is two key values, so that repeat is not found.

**Read more**

No further reading.

What it shows and returns: [`duplicate_keys` in the function catalogue](../functions/overview.md#duplicate_keys).
