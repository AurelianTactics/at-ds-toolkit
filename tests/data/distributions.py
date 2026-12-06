"""Hand-built data for the distribution plot tests."""

# Twelve numeric columns, x0 to x11, of ten rows each: enough for many figures.
WIDE = {f"x{i}": [float(i * row) for row in range(10)] for i in range(12)}

# Ten job titles in one categorical column, for the 30-character label cut-off.
# - "Senior Vice President of Global Operations" (42 characters) 4 times and
#   "Senior Vice President of Global Marketing" (41) 3 times: both cut to their
#   first 29 characters, "Senior Vice President of Glob", plus "…", yet
#   still two bars.
# - "Thirty-one characters long, yes" (31) twice: cut to
#   "Thirty-one characters long, y…".
# - "Exactly thirty characters long" (30) once: kept whole.
JOBS = {
    "job": ["Senior Vice President of Global Operations"] * 4
    + ["Senior Vice President of Global Marketing"] * 3
    + ["Thirty-one characters long, yes"] * 2
    + ["Exactly thirty characters long"]
}
