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


def test_launch_reads_current_epoch_selection_and_saved_budget(tmp_path):
    from types import SimpleNamespace

    import torch

    nb = nbformat.read(Path(__file__).resolve().parents[1] / "final_model.ipynb", as_version=4)
    cell = next(c.source for c in nb.cells if c.id == "code-9")
    slot = tmp_path / "latest.pt"
    calls = []

    def simulate_train(*args):
        calls.append(args)
        torch.save({"name": "test", "step": 1, "metrics": {}, "complete": False}, slot)

    fields = {
        "run": simulate_train,
        "MODELS": tmp_path,
        "CACHE": tmp_path,
        "SLOT": slot,
        "MINUTES": None,
        "epoch_field": SimpleNamespace(value=4),
        "default_epochs": 2,
    }
    exec(cell, fields)  # noqa: S102 - execute our own notebook with a stub trainer
    assert calls[-1][-2:] == ("--epochs", 4)
    for budget, expected in [
        ({"epochs": 2}, ("--epochs", 2)),
        ({"target_tokens": 1234}, ("--tokens", 1234)),
    ]:
        torch.save({"settings": {"training": budget}}, slot)
        exec(cell, fields)  # noqa: S102 - execute our own notebook with a stub trainer
        assert calls[-1][-3:] == (*expected, "--resume")
