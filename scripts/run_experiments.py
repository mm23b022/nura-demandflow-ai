"""
Run the A / B / C strategy comparison and write the results.

    python scripts/run_experiments.py                 # all scenarios, seeds 1-3 (~10-15 min)
    python scripts/run_experiments.py --quick         # 1 scenario, 1 seed (~30 s)

Outputs (all numbers come from these simulation runs - nothing is typed in by hand):
    reports/experiment_results.csv        one row per scenario x seed x strategy
    reports/experiment_summary.csv        mean / sd per scenario x strategy
    reports/figures/strategy_*.png        comparison charts
    EXPERIMENT_RESULTS.md                 summary tables + interpretation
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing.loader import load_world  # noqa: E402
from src.energy_prediction.model import EnergyPredictor  # noqa: E402
from src.forecasting.models import DemandForecaster  # noqa: E402
from src.simulation.experiments import run_experiments  # noqa: E402
from src.simulation.report import write_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--strategies", default="A,B,C,C0,CH")
    a = ap.parse_args()
    world = load_world()
    fc, en = DemandForecaster.load(world=world), EnergyPredictor.load()
    print("Forecaster:", fc.source, "| Energy model:", en.source)
    t = time.time()
    keys = ["weekday_normal"] if a.quick else None
    seeds = (1,) if a.quick else tuple(range(1, a.seeds + 1))
    res = run_experiments(world, fc, en, keys, tuple(a.strategies.split(",")), seeds)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    res.to_csv(out / ("experiment_results_quick.csv" if a.quick else "experiment_results.csv"), index=False)
    if not a.quick:
        write_report(res, world, fc, en, runtime_s=time.time() - t)
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
