"""Show, add a cell to, clear and run notebooks, from the command line.

    uv run python scripts/nb.py show NOTEBOOK [--section HEADING]
    uv run python scripts/nb.py add-cell NOTEBOOK... --after ID --id NEW_ID --kind code|markdown --source TEXT
    uv run python scripts/nb.py clear [NOTEBOOK...] [--check]
    uv run python scripts/nb.py run [--html | --blank]

``show`` prints a notebook's cells as text: each cell's position, id, kind,
source and text outputs, with an image as ``[image]``.

``add-cell`` inserts one cell after the cell with the id ``--after``, in each
notebook named. The new cell is the only change git sees in the file.

``clear`` empties each code cell's outputs and unsets its execution count, in
each notebook named, or, when none is named, in every notebook of the repo
that git does not ignore, committed or not, and prints each file it changed.
The cleared outputs and execution counts are the only change git sees. With
``--check`` it changes no file, prints each notebook that holds an output or
an execution count, and fails if one does; the pre-commit hook runs it so.

``run`` runs the two demo notebooks and saves nothing into them. With
``--html`` it also writes each demo in which no cell raised into the
git-ignored folder ``notebooks/eda/html/``, as ``<name>.html``, a page with
the notebook's code, notes and outputs, and as ``<name>.ipynb``, the executed
notebook, which ``show`` prints as text; a demo in which a cell raised is
written to neither, and a line says so. With ``--blank`` it runs the two blank
notebooks as copies that read the demo data, once with the demo's target and
once with no target, and saves nothing. Each run prints the time each notebook
took and the cells that raised an error, and fails when a cell raised.

    uv run python scripts/nb.py run           # run the two demo notebooks, save nothing
    uv run python scripts/nb.py run --html    # the same, and write each demo as HTML into notebooks/eda/html/
    uv run python scripts/nb.py run --blank   # run copies of the two blank notebooks on the demo data

A ticket that adds or changes a function runs ``run`` and reports done only
when no cell raised. The finishing ticket of a spec runs ``run --html`` and
reads the demo notes against the outputs. The blank notebooks are run only by
a ticket that changes the notebooks' structure. Nothing is ever saved into a
notebook in the repo. See docs/guardrails.md.
"""

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client.manager import AsyncKernelManager
from nbclient import NotebookClient
from nbconvert import HTMLExporter

REPO_DIR = Path(__file__).parent.parent
NOTEBOOKS_DIR = REPO_DIR / "notebooks" / "eda"
# Where run --html writes each demo as an HTML page and as the executed notebook; git ignores it.
HTML_DIR = NOTEBOOKS_DIR / "html"
DEMO_NOTEBOOKS = ["pandas_demo.ipynb", "polars_demo.ipynb"]
# Each blank notebook, and the demo notebook whose settings cell it borrows the demo data from.
BLANK_NOTEBOOKS = {"pandas_blank.ipynb": "pandas_demo.ipynb", "polars_blank.ipynb": "polars_demo.ipynb"}

# On Windows, zmq warns that it adds a thread to talk to the kernel; the run works the same.
warnings.filterwarnings("ignore", message="Proactor event loop does not implement", category=RuntimeWarning)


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


def new_cell(cell_id, kind, source):
    """A new cell of the kind ("code" or "markdown") with the id and source, laid out as Jupyter writes it."""
    cell = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def with_cell_added(notebook, after, cell):
    """The notebook with the cell inserted after the cell whose id is after.

    Raises a ValueError when no cell has the id after, or a cell already has
    the new cell's id.
    """
    ids = [existing.get("id") for existing in notebook["cells"]]
    if after not in ids:
        raise ValueError(f"No cell has the id {after!r}.")
    if cell["id"] in ids:
        raise ValueError(f"A cell already has the id {cell['id']!r}.")
    position = ids.index(after) + 1
    return {**notebook, "cells": notebook["cells"][:position] + [cell] + notebook["cells"][position:]}


def write_notebook(notebook, path):
    """Write the notebook to path as Jupyter writes it: keys sorted, an indent of one, and a newline at the end."""
    Path(path).write_text(json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def add_cell(paths, after, cell_id, kind, source):
    """Insert a new cell after the cell whose id is after, in each notebook, and print each file written.

    Every notebook is checked before any is written, so when one has no cell
    with the id after, or already has the new id, none is changed.
    """
    notebooks = [with_cell_added(read_notebook(path), after, new_cell(cell_id, kind, source)) for path in paths]
    for notebook, path in zip(notebooks, paths):
        write_notebook(notebook, path)
        print(f"Added cell {cell_id!r} after {after!r} in {path}")


def holds_output(notebook):
    """True if any code cell of the notebook has an output or an execution count."""
    return any(
        cell.get("outputs") or cell.get("execution_count") is not None
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )


def cleared(notebook):
    """The notebook with each code cell's outputs emptied and its execution count unset, and nothing else changed."""
    cells = [
        {**cell, "execution_count": None, "outputs": []} if cell["cell_type"] == "code" else cell
        for cell in notebook["cells"]
    ]
    return {**notebook, "cells": cells}


def repo_notebooks():
    """The path of every notebook of the repo that git does not ignore, committed or not, in git's order.

    Git lists them, so the HTML folder, Jupyter's checkpoints and any other
    folder git ignores are left out, and so is a notebook git still tracks
    that is no longer on disk.
    """
    result = subprocess.run(
        ["git", "-C", str(REPO_DIR), "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.ipynb"],
        capture_output=True,
        text=True,
        check=True,
    )
    paths = [REPO_DIR / line for line in dict.fromkeys(result.stdout.splitlines())]
    return [path for path in paths if path.exists()]


def clear(paths, check):
    """Clear each notebook that holds an output or an execution count, print each one, and return them.

    Each such notebook is written cleared and printed as ``Cleared <path>``.
    With check, no file is changed and each is printed as ``<path> holds
    outputs or execution counts``. A notebook that holds neither is left alone.
    """
    with_outputs = []
    for path in paths:
        notebook = read_notebook(path)
        if not holds_output(notebook):
            continue
        with_outputs.append(path)
        if check:
            print(f"{path} holds outputs or execution counts")
        else:
            write_notebook(cleared(notebook), path)
            print(f"Cleared {path}")
    return with_outputs


def execute(notebook):
    """Run every code cell of the notebook, in order, in a new kernel, and return the seconds it took.

    The outputs are put into the notebook in memory; nothing is saved. A cell
    that raises an error does not stop the run. The kernel runs from the
    notebooks folder, so the demo notebooks' relative path to the data works.
    It is the project's own kernel: with no kernel folders to search, jupyter
    uses ipykernel's built-in kernel for the Python running this script (the
    project's .venv under uv run), and never a kernel installed elsewhere on
    the machine, even one named python3. The kernel's own log shows errors
    only, so a run prints nothing but its report.
    """
    kernel = AsyncKernelManager(kernel_name="python3", kernel_spec_manager=KernelSpecManager(kernel_dirs=[]))
    client = NotebookClient(
        notebook,
        km=kernel,
        allow_errors=True,
        extra_arguments=["--IPKernelApp.log_level=ERROR"],
        resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
    )
    start = time.perf_counter()
    client.execute(cleanup_kc=True)  # cleanup_kc shuts the kernel down at the end, as the kernel was passed in
    return time.perf_counter() - start


def error_cells(notebook):
    """The (position, id, error) of each code cell with an error output, error as "Name: message"."""
    return [
        (position, cell.get("id"), output_text(output))
        for position, cell in enumerate(notebook["cells"])
        for output in cell.get("outputs", [])
        if output["output_type"] == "error"
    ]


def execute_and_report(notebook, name):
    """Run the notebook, print its name, the seconds it took and each cell that raised; return True if none raised."""
    seconds = execute(notebook)
    errors = error_cells(notebook)
    print(f"{name}: {seconds:.1f} s, {len(errors)} cells raised an error")
    for position, cell_id, error in errors:
        print(f"    [{position}] {cell_id} {error}")
    return not errors


def write_html_and_executed_notebook(notebook, name):
    """Write the executed notebook into the HTML folder, as ``<name>.html`` and ``<name>.ipynb``, and print each file.

    The HTML page shows the notebook's code, notes and outputs, plots
    included, as nbconvert's HTML exporter makes it. The folder is made when
    it is missing; git ignores it.
    """
    HTML_DIR.mkdir(exist_ok=True)
    stem = Path(name).stem
    html, _ = HTMLExporter().from_notebook_node(notebook)
    html_path = HTML_DIR / f"{stem}.html"
    html_path.write_text(html, encoding="utf-8")
    notebook_path = HTML_DIR / f"{stem}.ipynb"
    nbformat.write(notebook, notebook_path)
    for path in [html_path, notebook_path]:
        print(f"    Wrote {path.relative_to(NOTEBOOKS_DIR.parent.parent).as_posix()}, {path.stat().st_size:,} bytes")


def run_demos(html):
    """Run the two demo notebooks, printing each one's time and errors, and return True if no cell raised.

    Nothing is saved into the notebooks. With html, each notebook in which no
    cell raised is written into the HTML folder as an HTML page and as the
    executed notebook; one in which a cell raised is written to neither.
    """
    all_ran = True
    for name in DEMO_NOTEBOOKS:
        notebook = nbformat.read(NOTEBOOKS_DIR / name, as_version=4)
        ran = execute_and_report(notebook, name)
        if html and ran:
            write_html_and_executed_notebook(notebook, name)
        elif html:
            print(f"    {name} was not written as HTML.")
        all_ran = all_ran and ran
    return all_ran


def settings_cell(notebook):
    """The notebook's settings cell: the code cell that sets the target."""
    return next(
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and any(line.startswith("target = ") for line in cell_source(cell).splitlines())
    )


def blank_settings_on_demo_data(blank_settings, demo_settings, with_target):
    """The blank notebook's settings source, filled in to read the demo data with the demo's segment.

    The line ``data_df = ...`` becomes the demo's lines that read the data
    (every line of its settings cell before the target), and the segment line
    becomes the demo's. The target line becomes the demo's with_target, or
    ``target = None`` without. Every other line stays as it is.
    """
    demo_lines = demo_settings.splitlines()
    target_at = next(index for index, line in enumerate(demo_lines) if line.startswith("target = "))
    target_line = demo_lines[target_at] if with_target else "target = None"
    segment_line = next(line for line in demo_lines if line.startswith("segment = "))
    lines = []
    for line in blank_settings.splitlines():
        if line.startswith("data_df = ..."):
            lines.extend(demo_lines[:target_at])
        elif line.startswith("target = "):
            lines.append(target_line)
        elif line.startswith("segment = "):
            lines.append(segment_line)
        else:
            lines.append(line)
    return "\n".join(lines)


def run_blanks():
    """Run copies of the two blank notebooks on the demo data, with the demo's target and without one.

    Prints each run's time and errors, and returns True if no cell raised.
    Nothing is saved: each copy is held in memory only.
    """
    all_ran = True
    for blank_name, demo_name in BLANK_NOTEBOOKS.items():
        demo = nbformat.read(NOTEBOOKS_DIR / demo_name, as_version=4)
        for with_target in [True, False]:
            blank = nbformat.read(NOTEBOOKS_DIR / blank_name, as_version=4)
            settings = settings_cell(blank)
            settings["source"] = blank_settings_on_demo_data(
                settings["source"], settings_cell(demo)["source"], with_target
            )
            label = "with the demo's target" if with_target else "with no target"
            all_ran = execute_and_report(blank, f"{blank_name} {label}") and all_ran
    return all_ran


def main():
    """Read the command line and run the command it names."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    show_parser = commands.add_parser("show", help="print a notebook's cells as text")
    show_parser.add_argument("notebook", help="the notebook file")
    show_parser.add_argument("--section", help="print only this section, named by its heading without the #s")
    add_parser = commands.add_parser("add-cell", help="insert a cell after a named cell, in each notebook named")
    add_parser.add_argument("notebooks", nargs="+", help="the notebook files")
    add_parser.add_argument("--after", required=True, help="the id of the cell the new cell goes after")
    add_parser.add_argument("--id", required=True, help="the new cell's id")
    add_parser.add_argument("--kind", required=True, choices=["code", "markdown"], help="the new cell's kind")
    add_parser.add_argument("--source", required=True, help="the new cell's source")
    clear_parser = commands.add_parser("clear", help="empty the outputs and execution counts of notebooks")
    clear_parser.add_argument("notebooks", nargs="*", help="the notebook files; every notebook of the repo if none")
    clear_parser.add_argument("--check", action="store_true", help="change nothing; fail if a notebook holds one")
    run_parser = commands.add_parser("run", help="run the demo notebooks, or the blank ones; save nothing into them")
    run_options = run_parser.add_mutually_exclusive_group()
    run_options.add_argument("--html", action="store_true", help="also write each demo as HTML into the HTML folder")
    run_options.add_argument("--blank", action="store_true", help="run copies of the blank notebooks on the demo data")
    args = parser.parse_args()
    try:
        if args.command == "show":
            show(args.notebook, args.section)
        elif args.command == "add-cell":
            add_cell(args.notebooks, args.after, args.id, args.kind, args.source)
        elif args.command == "clear":
            with_outputs = clear(args.notebooks or repo_notebooks(), args.check)
            sys.exit(1 if args.check and with_outputs else 0)
        elif args.command == "run":
            all_ran = run_blanks() if args.blank else run_demos(html=args.html)
            sys.exit(0 if all_ran else 1)
    except ValueError as error:
        sys.exit(f"nb.py {args.command}: {error}")


if __name__ == "__main__":
    main()
