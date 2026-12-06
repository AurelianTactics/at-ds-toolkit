"""Hand-built data for the screen_pii tests."""

from datetime import datetime

# Five customers with three PII columns and one that is not PII.
# Masked, each distinct non-missing value becomes <column>_<k>, k counting
# from 1 in order of first appearance; a repeat keeps its stand-in and a
# missing value stays missing:
# - "email" (text): ann (1), bob (2), missing, ann again (1), cy (3).
# - "zip" (integers): 10001 (1), 20002 (2), 10001 again (1), 30003 (3), 20002 again (2).
# - "dob" (datetimes): 1980-01-02 (1), 1975-06-30 (2), 1980-01-02 again (1), missing, 1990-12-01 (3).
# - "plan" is not PII and is never named.
CUSTOMERS = {
    "email": ["ann@example.com", "bob@example.com", None, "ann@example.com", "cy@example.com"],
    "zip": [10001, 20002, 10001, 30003, 20002],
    "dob": [
        datetime(1980, 1, 2),
        datetime(1975, 6, 30),
        datetime(1980, 1, 2),
        None,
        datetime(1990, 12, 1),
    ],
    "plan": ["basic", "pro", "basic", None, "pro"],
}

MASKED_EMAIL = ["email_1", "email_2", None, "email_1", "email_3"]
MASKED_ZIP = ["zip_1", "zip_2", "zip_1", "zip_3", "zip_2"]
MASKED_DOB = ["dob_1", "dob_2", "dob_1", None, "dob_3"]
