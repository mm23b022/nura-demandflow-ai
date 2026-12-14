"""Execute every notebook from top to bottom (slow: ~3-4 minutes). Skip with:  pytest -m "not slow" """
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["01_data_exploration", "02_demand_forecasting", "03_energy_prediction",
                                  "04_supply_demand_analysis", "05_repositioning_optimisation",
                                  "06_simulation_and_evaluation"])
def test_notebook_runs(name, tmp_path):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors
