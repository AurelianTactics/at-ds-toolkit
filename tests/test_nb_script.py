"""The notebook script, scripts/nb.py, run as a command on a tiny hand-built notebook.

Each test writes the notebook to a temporary folder, runs the script on it,
and checks what ``show`` prints, or what ``add-cell`` and ``clear`` print and
leave in the file.
``run`` needs a kernel and tens of seconds, so only an option it refuses,
before running any notebook, is tested here.
"""

import difflib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "nb.py"


def markdown_cell(cell_id, source):
    """A markdown cell with the given id and source."""
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source}


def code_cell(cell_id, source, outputs=(), execution_count=None):
    """A code cell with the given id, source and outputs."""
    return {
        "cell_type": "code",
        "execution_count": execution_count,
        "id": cell_id,
        "metadata": {},
        "outputs": list(outputs),
        "source": source,
    }


# Six cells: a title, a code cell that prints, and two sections. The plot cell
# shows an image and returns a value; the last cell has no output.
CELLS = [
    markdown_cell("title", ["# A tiny notebook\n", "Cramér's V is shown below."]),
    code_cell(
        "load",
        ["x = 1\n", "print(x)"],
        outputs=[{"name": "stdout", "output_type": "stream", "text": ["1\n"]}],
        execution_count=1,
    ),
    markdown_cell("section-a", ["## Section A\n", "\n", "The plot."]),
    code_cell(
        "plot",
        ["plot()\n", "42"],
        outputs=[
            {
                "data": {"image/png": "iVBORw0KGgo=\n", "text/plain": ["<Figure size 640x480 with 1 Axes>"]},
                "metadata": {},
                "output_type": "display_data",
            },
            {
                "data": {"text/plain": ["42"]},
                "execution_count": 2,
                "metadata": {},
                "output_type": "execute_result",
            },
        ],
        execution_count=2,
    ),
    markdown_cell("section-b", ["## Section B"]),
    code_cell("last", ["y = 2"]),
]


def write_notebook(path, cells=CELLS):
    """Write a notebook holding the cells to path, laid out as Jupyter writes it, and return the path."""
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_script(*args):
    """Run the notebook script with the arguments and return the finished process, its output as text."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(arg) for arg in args]],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_show_prints_each_cell_with_its_position_id_kind_and_source(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb", CELLS[:1] + CELLS[4:])

    result = run_script("show", notebook)

    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "=== [0] title markdown\n"
        "# A tiny notebook\n"
        "Cramér's V is shown below.\n"
        "\n"
        "=== [1] section-b markdown\n"
        "## Section B\n"
        "\n"
        "=== [2] last code\n"
        "y = 2\n"
        "\n"
    )


def test_show_prints_a_code_cells_text_outputs_and_an_image_as_a_marker(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb", CELLS[1:4])

    result = run_script("show", notebook)

    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "=== [0] load code\n"
        "x = 1\n"
        "print(x)\n"
        "--- output\n"
        "1\n"
        "\n"
        "=== [1] section-a markdown\n"
        "## Section A\n"
        "\n"
        "The plot.\n"
        "\n"
        "=== [2] plot code\n"
        "plot()\n"
        "42\n"
        "--- output\n"
        "[image]\n"
        "42\n"
        "\n"
    )


def test_show_with_a_section_prints_only_that_sections_cells_at_their_positions_in_the_notebook(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb")

    result = run_script("show", notebook, "--section", "Section A")

    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "=== [2] section-a markdown\n"
        "## Section A\n"
        "\n"
        "The plot.\n"
        "\n"
        "=== [3] plot code\n"
        "plot()\n"
        "42\n"
        "--- output\n"
        "[image]\n"
        "42\n"
        "\n"
    )


def test_show_with_a_section_runs_to_the_end_of_the_notebook_from_the_last_section(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb")

    result = run_script("show", notebook, "--section", "Section B")

    assert result.stdout == "=== [4] section-b markdown\n## Section B\n\n=== [5] last code\ny = 2\n\n"


def test_show_with_a_section_that_has_no_heading_prints_nothing_and_fails(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb")

    result = run_script("show", notebook, "--section", "Section C")

    assert result.returncode != 0
    assert result.stdout == ""
    assert "Section C" in result.stderr


def added_lines(before, after):
    """The lines of after that are not in before, if after only adds lines to before; else fails the test."""
    before_lines, after_lines = before.splitlines(), after.splitlines()
    matcher = difflib.SequenceMatcher(a=before_lines, b=after_lines, autojunk=False)
    opcodes = matcher.get_opcodes()
    assert {tag for tag, *_ in opcodes} <= {"equal", "insert"}, "lines were changed or removed"
    return [line for tag, _, _, start, end in opcodes if tag == "insert" for line in after_lines[start:end]]


def test_add_cell_inserts_a_code_cell_after_the_named_cell_in_each_notebook_named(tmp_path):
    notebooks = [write_notebook(tmp_path / "first.ipynb"), write_notebook(tmp_path / "second.ipynb")]

    result = run_script(
        "add-cell", *notebooks, "--after", "plot", "--id", "new", "--kind", "code", "--source", "z = 3\nprint(z)"
    )

    assert result.returncode == 0, result.stderr
    for notebook in notebooks:
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        assert cells == CELLS[:4] + [code_cell("new", ["z = 3\n", "print(z)"])] + CELLS[4:]


def test_add_cell_inserts_a_markdown_cell_and_the_cell_is_the_only_change_git_sees(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb")
    before = notebook.read_text(encoding="utf-8")

    result = run_script("add-cell", notebook, "--after", "load", "--id", "note", "--kind", "markdown", "--source", "A")

    assert result.returncode == 0, result.stderr
    # Sorted, as a diff may line the new cell up a few lines off: "   ]", "  }," and "  {" repeat nearby.
    assert sorted(added_lines(before, notebook.read_text(encoding="utf-8"))) == sorted(
        [
            "  {",
            '   "cell_type": "markdown",',
            '   "id": "note",',
            '   "metadata": {},',
            '   "source": [',
            '    "A"',
            "   ]",
            "  },",
        ]
    )


def test_add_cell_after_an_id_no_cell_has_changes_no_notebook_and_fails(tmp_path):
    notebooks = [write_notebook(tmp_path / "first.ipynb"), write_notebook(tmp_path / "second.ipynb")]
    notebooks[1].write_text(notebooks[1].read_text(encoding="utf-8").replace('"plot"', '"other"'), encoding="utf-8")
    before = [notebook.read_text(encoding="utf-8") for notebook in notebooks]

    result = run_script("add-cell", *notebooks, "--after", "plot", "--id", "new", "--kind", "code", "--source", "z")

    assert result.returncode != 0
    assert "plot" in result.stderr
    assert [notebook.read_text(encoding="utf-8") for notebook in notebooks] == before


def test_add_cell_with_an_id_a_cell_already_has_changes_no_notebook_and_fails(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb")
    before = notebook.read_text(encoding="utf-8")

    result = run_script("add-cell", notebook, "--after", "plot", "--id", "last", "--kind", "code", "--source", "z")

    assert result.returncode != 0
    assert "last" in result.stderr
    assert notebook.read_text(encoding="utf-8") == before


def test_show_prints_an_error_output_as_its_name_and_message(tmp_path):
    error = {"ename": "ZeroDivisionError", "evalue": "division by zero", "output_type": "error", "traceback": []}
    notebook = write_notebook(tmp_path / "tiny.ipynb", [code_cell("divide", ["1 / 0"], outputs=[error])])

    result = run_script("show", notebook)

    assert result.stdout == "=== [0] divide code\n1 / 0\n--- output\nZeroDivisionError: division by zero\n\n"


# CELLS cleared: the load and plot cells with no outputs and no execution count, every other cell as it was.
CLEARED_CELLS = [
    CELLS[0],
    code_cell("load", ["x = 1\n", "print(x)"]),
    CELLS[2],
    code_cell("plot", ["plot()\n", "42"]),
    CELLS[4],
    CELLS[5],
]


def test_clear_empties_outputs_and_unsets_execution_counts_and_changes_nothing_else(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb")
    cleared = write_notebook(tmp_path / "cleared.ipynb", CLEARED_CELLS)

    result = run_script("clear", notebook)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"Cleared {notebook}\n"
    assert notebook.read_text(encoding="utf-8") == cleared.read_text(encoding="utf-8")


def test_clear_leaves_a_notebook_with_no_output_alone_and_prints_nothing(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb", CLEARED_CELLS)
    before = notebook.read_text(encoding="utf-8")

    result = run_script("clear", notebook)

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert notebook.read_text(encoding="utf-8") == before


def test_clear_check_on_a_notebook_with_an_output_prints_it_changes_nothing_and_fails(tmp_path):
    with_output = write_notebook(tmp_path / "with_output.ipynb")
    without_output = write_notebook(tmp_path / "without_output.ipynb", CLEARED_CELLS)
    before = [notebook.read_text(encoding="utf-8") for notebook in [with_output, without_output]]

    result = run_script("clear", with_output, without_output, "--check")

    assert result.returncode != 0
    assert result.stdout == f"{with_output} holds outputs or execution counts\n"
    assert [notebook.read_text(encoding="utf-8") for notebook in [with_output, without_output]] == before


def test_clear_check_on_a_notebook_with_only_an_execution_count_fails(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb", [code_cell("ran", ["y = 2"], execution_count=3)])

    result = run_script("clear", notebook, "--check")

    assert result.returncode != 0
    assert result.stdout == f"{notebook} holds outputs or execution counts\n"


def test_clear_check_with_no_notebook_named_checks_every_notebook_of_the_repo_git_does_not_ignore(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    script = repo / "scripts" / "nb.py"
    script.write_bytes(SCRIPT.read_bytes())
    for folder in ["notebooks/eda", "projects/churn", "scratch"]:
        (repo / folder).mkdir(parents=True)
    write_notebook(repo / "notebooks" / "eda" / "clean.ipynb", CLEARED_CELLS)
    write_notebook(repo / "projects" / "churn" / "explore.ipynb")
    write_notebook(repo / "scratch" / "ignored.ipynb")
    write_notebook(repo / "top.ipynb")
    (repo / ".gitignore").write_text("scratch/\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "--quiet"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "top.ipynb", "notebooks"], check=True)

    result = subprocess.run(
        [sys.executable, str(script), "clear", "--check"], check=False, capture_output=True, text=True, encoding="utf-8"
    )

    assert result.returncode != 0
    assert result.stdout == (
        f"{repo / 'projects' / 'churn' / 'explore.ipynb'} holds outputs or execution counts\n"
        f"{repo / 'top.ipynb'} holds outputs or execution counts\n"
    )


def test_run_has_no_check_option_and_fails_before_running_a_notebook():
    result = run_script("run", "--check")

    assert result.returncode != 0
    assert result.stdout == ""
    assert "--check" in result.stderr


def test_clear_check_on_notebooks_with_no_output_prints_nothing_changes_nothing_and_passes(tmp_path):
    notebook = write_notebook(tmp_path / "tiny.ipynb", CLEARED_CELLS)
    before = notebook.read_text(encoding="utf-8")

    result = run_script("clear", notebook, "--check")

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert notebook.read_text(encoding="utf-8") == before
