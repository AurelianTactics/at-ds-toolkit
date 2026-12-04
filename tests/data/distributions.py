"""Hand-built data for the distribution plot tests."""

# Twelve numeric columns, x0 to x11, of ten rows each: enough for a grid of
# several rows of panels.
WIDE = {f"x{i}": [float(i * row) for row in range(10)] for i in range(12)}
