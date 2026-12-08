"""Show, add a cell to, and run notebooks, from the command line.

    uv run python scripts/nb.py show NOTEBOOK

``show`` prints a notebook's cells as text.
"""

import argparse
import json
import sys
from pathlib import Path


def read_notebook(path):
    """The notebook at path, read as JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cell_source(cell):
    """The cell's source as one string."""
    return "".join(cell["source"])


def output_text(output):
    """One output of a code cell as text.

    A stream gives its text, an error its name and message, and a result or
    display its plain text. An image is the marker ``[image]``, and anything
    else with no plain text is its media type in brackets, such as ``[text/html]``.
    """
    if output["output_type"] == "stream":
        return "".join(output["text"]).rstrip("\n")
    if output["output_type"] == "error":
        return f"{output['ename']}: {output['evalue']}"
    data = output["data"]
    if any(media_type.startswith("image/") for media_type in data):
        return "[image]"
    if "text/plain" in data:
        return "".join(data["text/plain"]).rstrip("\n")
    return f"[{next(iter(data))}]"


def heading(cell):
    """The (level, name) of the first heading in a markdown cell, such as (2, "Overview"), or None if it has none."""
    if cell["cell_type"] != "markdown":
        return None
    for line in cell_source(cell).splitlines():
        if line.startswith("#"):
            hashes = len(line) - len(line.lstrip("#"))
            return hashes, line[hashes:].strip()
    return None


def section_positions(cells, name):
    """The positions of the section's cells: from the cell whose heading is the name to the next heading as high.

    The section ends before the next cell with a heading of the same level or
    a higher one (fewer #), or at the end of the notebook. Raises a ValueError
    when no cell has the name as its heading.
    """
    starts = [position for position, cell in enumerate(cells) if heading(cell) and heading(cell)[1] == name]
    if not starts:
        raise ValueError(f"No cell has the heading {name!r}.")
    start = starts[0]
    level = heading(cells[start])[0]
    end = start + 1
    while end < len(cells) and not (heading(cells[end]) and heading(cells[end])[0] <= level):
        end += 1
    return range(start, end)


def show(path, section=None):
    """Print the notebook's cells in order, or only those of the section named by its heading.

    Each cell is a line with its position in the notebook, id and kind, then its
    source, then, for a code cell with outputs, a line ``--- output`` and the
    text of each output.
    """
    cells = read_notebook(path)["cells"]
    positions = range(len(cells)) if section is None else section_positions(cells, section)
    for position in positions:
        cell = cells[position]
        print(f"=== [{position}] {cell.get('id')} {cell['cell_type']}")
        print(cell_source(cell))
        if cell.get("outputs"):
            print("--- output")
            for output in cell["outputs"]:
                print(output_text(output))
        print()


def main():
    """Read the command line and run the command it names."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    show_parser = commands.add_parser("show", help="print a notebook's cells as text")
    show_parser.add_argument("notebook", help="the notebook file")
    show_parser.add_argument("--section", help="print only this section, named by its heading without the #s")
    args = parser.parse_args()
    try:
        if args.command == "show":
            show(args.notebook, args.section)
    except ValueError as error:
        sys.exit(f"nb.py {args.command}: {error}")


if __name__ == "__main__":
    main()
