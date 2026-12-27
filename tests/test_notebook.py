import ast
from pathlib import Path

import nbformat


def test_notebook():
    text = (Path(__file__).resolve().parents[1] / "final_model.ipynb").read_text(encoding="utf8")
    notebook = nbformat.reads(text, as_version=4)
    nbformat.validate(notebook)
    cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    assert len(cells) == 12
    for cell in cells:
        ast.parse(cell)
    assert text.count("scripts/train.py") == 1 and "--nproc-per-node=2" in text
