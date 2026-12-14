"""
Execute all six notebooks in order (top to bottom) and save their outputs.

    python scripts/run_notebooks.py            # all notebooks
    python scripts/run_notebooks.py 02 03      # only some

This is also what the test-suite uses to check that every notebook runs end to end.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
ORDER = ["01_data_exploration", "02_demand_forecasting", "03_energy_prediction",
         "04_supply_demand_analysis", "05_repositioning_optimisation", "06_simulation_and_evaluation"]


def run(name: str, timeout: int = 1800) -> float:
    path = NB_DIR / f"{name}.ipynb"
    nb = nbformat.read(path, as_version=4)
    t = time.time()
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
    nbformat.write(nb, path)
    return time.time() - t


if __name__ == "__main__":
    wanted = sys.argv[1:]
    for name in ORDER:
        if wanted and not any(name.startswith(w) for w in wanted):
            continue
        print(f"running {name} ...", flush=True)
        print(f"  ok in {run(name):.0f}s", flush=True)
