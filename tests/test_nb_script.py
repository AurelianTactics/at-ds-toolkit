"""The notebook script, scripts/nb.py, run as a command on a tiny hand-built notebook.

Each test writes the notebook to a temporary folder, runs the script on it,
and checks what ``show`` prints or what ``add-cell`` leaves in the file.
``run`` needs a kernel and tens of seconds, so it has no test here.
"""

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


def test_show_prints_an_error_output_as_its_name_and_message(tmp_path):
    error = {"ename": "ZeroDivisionError", "evalue": "division by zero", "output_type": "error", "traceback": []}
    notebook = write_notebook(tmp_path / "tiny.ipynb", [code_cell("divide", ["1 / 0"], outputs=[error])])

    result = run_script("show", notebook)

    assert result.stdout == "=== [0] divide code\n1 / 0\n--- output\nZeroDivisionError: division by zero\n\n"
