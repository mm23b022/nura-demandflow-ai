"""
Train both ML models from the command line (same steps as notebooks 02 and 03).

    python scripts/train_models.py            # train demand + energy models, save to models/
    python scripts/train_models.py --only demand

The notebooks are the main, explained way to train. Use this script for quick
retraining or automation (CI). Both write the SAME artifact files.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR  # noqa: E402
from src.data_processing.loader import load_world  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["demand", "energy"])
    a = ap.parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    if a.only in (None, "demand"):
        from src.forecasting.training import save_demand, train_demand
        print("=== Model 1: zone demand forecasting ===")
        out = train_demand(load_world())
        save_demand(out["artifact"])
        out["results"].to_csv(MODELS_DIR / "demand_model_comparison.csv", index=False)
        print("saved", MODELS_DIR / "demand_forecaster.joblib")
    if a.only in (None, "energy"):
        from src.energy_prediction.training import save_energy, train_energy
        print("=== Model 3: energy consumption ===")
        out = train_energy()
        save_energy(out["artifact"])
        out["results"].to_csv(MODELS_DIR / "energy_model_comparison.csv", index=False)
        print("saved", MODELS_DIR / "energy_model.joblib")


if __name__ == "__main__":
    main()
