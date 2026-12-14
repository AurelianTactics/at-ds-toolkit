# Rows are assigned to their row set by a hash, not a seeded shuffle

An experiment's rows are assigned to the training, validation and test rows by hashing one column's value together with the split seed: the key by default, or the column the `split.by` setting names, such as the customer. We chose this over a seeded shuffle of the rows (scikit-learn's `train_test_split`) because a Snowflake table has no row order, so the same seed could give a different split each time the table is read, and because a hash keeps a value in the same row set when rows are added later or the features table is rebuilt. The split is drawn inside each experiment from its settings, so experiments that share a base file share their row sets and can be compared.

## Consequences

- The rates are approximate: a `test_rate` of 0.2 gives about 20% of the rows, not exactly 20%, and the split is not stratified by the target.
- When `split.by` names a column with many rows per value, all of a value's rows land in one row set, so one large customer can make the row sets uneven.
- With `method: dates`, the date ranges assign the training and test rows, and the same hash samples the validation rows out of the training range when `validation` is `sample`. Rows outside every range are left out and counted in the log.
- Changing the hash changes every row set, and results from before and after can no longer be compared. The hash is fixed, and a test holds it to hand-checked values.
