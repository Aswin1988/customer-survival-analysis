"""Run the actual notebook in a fresh kernel with one small synthetic cohort."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / "Customer_Survival_Intelligence.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    notebook.cells.append(
        nbformat.v4.new_code_cell(
            'assert scenario_result["profit"] == -2000\n'
            'controls["uplift"].value = .05\n'
            'assert scenario_result["profit"] == 2000\n'
            'controls["target"].value = 0\n'
            'assert scenario_result["audience"] == 0 and scenario_result["roi"] is None'
        )
    )
    os.environ["CSI_NOTEBOOK_SMOKE"] = "1"
    executed = NotebookClient(notebook, timeout=300, kernel_name="python3").execute(cwd=str(root))
    assert executed.cells[-1].execution_count
    assert "application/vnd.jupyter.widget-view+json" in str(executed.cells[-2].outputs)
    print("Notebook executed and widget changes recomputed the scenario.")


if __name__ == "__main__":
    main()
