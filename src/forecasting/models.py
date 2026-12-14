"""
Demand-forecasting models, metrics and the saved-artifact format.

Artifact: models/demand_forecaster.joblib  (a plain Python dict, see `make_artifact`)
The FastAPI backend and the simulator load it with `DemandForecaster.load()`.
If the file does not exist, `HistoricalAverageForecaster` is used and the app
shows "DEMO MODE - baseline forecaster".
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.common.joblib_compat import load_joblib_compat
from src.config import DATASET_VERSION, MODELS_DIR
from src.forecasting.features import (FEATURE_COLUMNS, HORIZONS, SLOT_MIN, compute_features,
                                      event_multiplier_array, historical_profile)

DEMAND_ARTIFACT = MODELS_DIR / "demand_forecaster.joblib"


# --------------------------------------------------------------------------- metrics
def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def wape(y, p):
    """Weighted Absolute Percentage Error = sum|error| / sum(actual). Robust when many counts are 0."""
    y = np.asarray(y, dtype=float)
    return float(np.sum(np.abs(y - np.asarray(p))) / max(np.sum(y), 1e-9) * 100)


def bias_pct(y, p):
    y = np.asarray(y, dtype=float)
    return float((np.sum(p) - np.sum(y)) / max(np.sum(y), 1e-9) * 100)


def evaluate(y, p) -> dict:
    return {"MAE": round(mae(y, p), 4), "RMSE": round(rmse(y, p), 4), "WAPE_pct": round(wape(y, p), 2),
            "Bias_pct": round(bias_pct(y, p), 2)}


# --------------------------------------------------------------------------- baseline
class HistoricalAverageModel:
    """Baseline: average demand of this zone at this time of day (weekday vs weekend) x horizon length."""
    name = "Historical average (baseline)"

    def __init__(self, horizon: int):
        self.k = horizon // SLOT_MIN

    def fit(self, X, y=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # hist_mean_15 is the zone/slot/day-type average learned on the training period only.
        # For 30/60-minute windows we add the averages of the following slots via the same profile.
        return X["hist_mean_15"].values * self.k


def make_artifact(models: dict, model_names: dict, hist_profile: np.ndarray, zone_ids: list[str],
                  metrics: dict, quantile_models: dict | None = None, notes: str = "") -> dict:
    return {
        "artifact_type": "nura_demand_forecaster",
        "artifact_version": 1,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_version": DATASET_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "horizons": list(HORIZONS),
        "models": models,
        "model_names": model_names,
        "quantile_models": quantile_models or {},
        "hist_profile": hist_profile,
        "zone_ids": zone_ids,
        "metrics": metrics,
        "notes": notes,
    }


# --------------------------------------------------------------------------- serving
class DemandForecaster:
    """Wraps a trained artifact. `predict_at` gives per-zone forecasts for 15/30/60 minutes."""

    def __init__(self, artifact: dict, source: str):
        self.a = artifact
        self.source = source
        self.zone_ids = artifact["zone_ids"]
        self.hist = artifact["hist_profile"]
        self.is_demo = artifact.get("artifact_type") == "baseline_demo"
        self._em_cache = None

    @classmethod
    def load(cls, path: Path = DEMAND_ARTIFACT, world=None):
        path = Path(path)
        if path.exists():
            art = load_joblib_compat(path)
            if art.get("artifact_type") != "nura_demand_forecaster":
                raise ValueError(f"{path} is not a NURA demand forecaster artifact")
            return cls(art, str(path))
        if world is None:
            raise FileNotFoundError(f"{path} not found and no world given for the baseline")
        return cls.baseline(world)

    @classmethod
    def baseline(cls, world):
        """DEMO MODE: historical-average forecaster built from the generated data (no training needed)."""
        train_slots = int(world.n_days * 0.67) * 96
        hist = historical_profile(world.ctx.demand_counts, world.start, train_slots)
        art = {"artifact_type": "baseline_demo", "zone_ids": list(world.zones.zone_id), "hist_profile": hist,
               "models": {h: HistoricalAverageModel(h) for h in HORIZONS},
               "model_names": {h: HistoricalAverageModel.name for h in HORIZONS},
               "feature_columns": FEATURE_COLUMNS, "horizons": list(HORIZONS), "metrics": {},
               "quantile_models": {}, "trained_at": None, "dataset_version": DATASET_VERSION}
        return cls(art, "DEMO MODE - historical-average baseline (no trained model found)")

    def features_at(self, counts, slot, ctx) -> pd.DataFrame:
        if self._em_cache is None or self._em_cache.shape[0] < counts.shape[0]:
            self._em_cache = event_multiplier_array(ctx.events, ctx.start, counts.shape[0] + 8, self.zone_ids)
        return compute_features(counts, np.array([slot]), ctx.start, self.zone_ids, self.hist,
                                ctx.rain_hourly, ctx.temp_hourly, self._em_cache)

    def predict_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({"zone_id": X.zone_id.values, "slot": X.slot.values})
        for h in self.a["horizons"]:
            p = np.clip(self.a["models"][h].predict(X[self.a["feature_columns"]]), 0, None)
            out[f"pred_{h}"] = p
            q = self.a.get("quantile_models", {}).get(h)
            if q:
                out[f"p10_{h}"] = np.clip(q["p10"].predict(X[self.a["feature_columns"]]), 0, None)
                out[f"p90_{h}"] = np.maximum(np.clip(q["p90"].predict(X[self.a["feature_columns"]]), 0, None), p)
        return out

    def predict_at(self, counts, slot, ctx) -> pd.DataFrame:
        """Forecast for the window starting at 15-min boundary `slot`, for all zones."""
        return self.predict_frame(self.features_at(counts, slot, ctx))

    def info(self) -> dict:
        return {"source": self.source, "demo_mode": self.is_demo, "trained_at": self.a.get("trained_at"),
                "model_names": {str(k): v for k, v in self.a["model_names"].items()},
                "dataset_version": self.a.get("dataset_version"), "metrics": self.a.get("metrics", {})}
