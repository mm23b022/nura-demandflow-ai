"""
Regenerate the complete SYNTHETIC NURA DemandFlow AI dataset.

Usage (from the project root, with the virtual environment active):

    python generate_synthetic_data.py                  # default: 42 days, 200 autos, seed 42
    python generate_synthetic_data.py --days 30 --fleet 150 --seed 7
    python generate_synthetic_data.py --no-osrm        # offline: use labelled distance estimates

Output: data/synthetic/*.csv + zones.geojson + dataset_manifest.json

ALL OUTPUT IS SYNTHETIC DEMONSTRATION DATA. It is not NURA's real data.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, get_config  # noqa: E402
from src.data_generation.generate import generate_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, help="number of days of history (30-60 recommended)")
    ap.add_argument("--fleet", type=int, help="number of electric autos / drivers")
    ap.add_argument("--seed", type=int, help="random seed (same seed = identical data)")
    ap.add_argument("--daily-requests", type=float, help="average booking requests per day (city)")
    ap.add_argument("--out", type=Path, default=DATA_DIR, help="output folder")
    ap.add_argument("--no-osrm", action="store_true", help="do not call the OSRM routing server")
    a = ap.parse_args()
    cfg = get_config()
    if a.days: cfg.generator.n_days = a.days
    if a.fleet: cfg.generator.n_vehicles = a.fleet
    if a.seed is not None: cfg.generator.seed = a.seed
    if a.daily_requests: cfg.generator.city_daily_requests = a.daily_requests
    manifest = generate_dataset(a.out, cfg, use_osrm=not a.no_osrm)
    print("\nFiles written to", a.out)
    for name, rows in manifest["rows"].items():
        print(f"  {name:<28} {rows:>10,} rows")


if __name__ == "__main__":
    main()
