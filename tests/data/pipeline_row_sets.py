"""Hand-checked row sets for the training pipeline's hash split (ADR 0004).

The hash of a value is the first 16 hex digits of the SHA-256 of the text
"<split seed>|<value>", read as a number and divided by 16**16, so it is a
number from 0 to 1. It was worked out apart from the toolkit, with Python's
hashlib, for example for the split seed 11 and the key "C00001":

    sha256("11|C00001") starts 63d85717bc47efd4, and 0x63d85717bc47efd4 / 16**16 = 0.3900

With a test rate of 0.25 and a validation rate of 0.5, a number below 0.25
is a test row, one below 0.25 + 0.75 * 0.5 = 0.625 a validation row, and the
rest are training rows.
"""

# The split of the hand-checked row sets: the key is hashed, as no column is named by "by".
SPLIT = {"method": "random", "seed": 11, "test_rate": 0.25, "validation_rate": 0.5}

KEYS = {"customer_id": ["C00001", "C00002", "C00003", "C00004", "C00005", "C00006", "C00007", "C00008"]}

# The row set of each key with the split seed 11, beside the key's hash number.
ROW_SETS_SEED_11 = [
    "validation",  # C00001: 0.3900
    "validation",  # C00002: 0.4992
    "training",  # C00003: 0.7479
    "validation",  # C00004: 0.4402
    "training",  # C00005: 0.9500
    "validation",  # C00006: 0.4553
    "test",  # C00007: 0.2272
    "training",  # C00008: 0.6298, just above 0.625
]

# The row set of each key with the split seed 12, beside the key's hash number.
ROW_SETS_SEED_12 = [
    "validation",  # C00001: 0.4923
    "training",  # C00002: 0.8233
    "validation",  # C00003: 0.5624
    "test",  # C00004: 0.2083
    "training",  # C00005: 0.6694
    "validation",  # C00006: 0.6186
    "test",  # C00007: 0.0164
    "validation",  # C00008: 0.5374
]

# The integer 7 is hashed as its text, "7": sha256("11|7") starts ff046504f8a4b3c4, 0.9962, a training row.
INTEGER_KEYS = {"customer_id": [7]}

# Customers with several rows each, split by the customer: each customer's rows share the row set of its key above.
HOUSEHOLDS = {
    "row_id": [1, 2, 3, 4, 5, 6],
    "customer": ["C00007", "C00001", "C00007", "C00003", "C00001", "C00007"],
}
HOUSEHOLD_ROW_SETS = ["test", "validation", "test", "training", "validation", "test"]
