"""
Model 3 - vehicle energy consumption prediction.

Training data: data/synthetic/trip_energy_log.csv (one row per driving leg:
customer trip, pickup, repositioning or drive to charger).

Target: energy_kwh used on the leg.

Artifact: models/energy_model.joblib. Loaded by `EnergyPredictor.load()`.
If missing, `EnergyPredictor.physics_baseline()` is used (DEMO MODE) - a simple
documented physics estimate that does not know each vehicle's condition.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.common.energy_physics import DRIVER_KG, FREE_FLOW_SPEED_KMPH, PASSENGER_KG, nominal_energy_kwh
from src.common.joblib_compat import load_joblib_compat
from src.config import DATASET_VERSION, MODELS_DIR, get_config

ENERGY_ARTIFACT = MODELS_DIR / "energy_model.joblib"

ENERGY_FEATURES = [
    "distance_km", "avg_speed_kmph", "congestion_index", "load_kg", "passengers", "start_soc_pct", "soh",
    "battery_capacity_kwh", "ambient_temp_c", "rain_mm", "is_customer_trip", "vehicle_hist_wh_per_km",
    "vehicle_hist_legs",
]
LEG_TYPES = ["trip", "pickup", "reposition", "to_charger"]


def add_vehicle_history(legs: pd.DataFrame) -> pd.DataFrame:
    """
    For each leg, the vehicle's average Wh/km over ALL ITS EARLIER legs (expanding mean, shifted by one).
    Using only earlier legs prevents target leakage. Vehicles with < 5 earlier legs get the fleet average.
    """
    legs = legs.sort_values(["start_ts", "leg_id"]).copy()
    legs["_wh"] = legs.energy_kwh * 1000
    g = legs.groupby("vehicle_id")
    cum_wh = g["_wh"].cumsum() - legs["_wh"]
    cum_km = g["distance_km"].cumsum() - legs["distance_km"]
    n_prev = g.cumcount()
    fleet = (legs["_wh"].cumsum() - legs["_wh"]) / (legs["distance_km"].cumsum() - legs["distance_km"]).replace(0, np.nan)
    fleet = fleet.fillna(65.0)
    hist = np.where(n_prev >= 5, cum_wh / cum_km.replace(0, np.nan), fleet)
    legs["vehicle_hist_wh_per_km"] = np.nan_to_num(hist, nan=65.0)
    legs["vehicle_hist_legs"] = n_prev
    return legs.drop(columns="_wh")


def prepare_energy_table(legs: pd.DataFrame) -> pd.DataFrame:
    df = legs.copy()
    df["start_ts"] = pd.to_datetime(df.start_ts)
    df = df[df.distance_km > 0.05]
    df["is_customer_trip"] = (df.leg_type == "trip").astype(int)
    df = add_vehicle_history(df)
    return df.reset_index(drop=True)


def vehicle_profile_table(df: pd.DataFrame) -> dict:
    """Latest Wh/km history per vehicle, stored in the artifact for serving."""
    d = df.groupby("vehicle_id").apply(lambda g: pd.Series({
        "wh_per_km": g.energy_kwh.sum() * 1000 / max(g.distance_km.sum(), 1e-6), "legs": len(g)}),
        include_groups=False)
    return d.to_dict(orient="index")


class PhysicsBaselineModel:
    """Baseline / demo model: documented physics estimate with fleet-average assumptions."""
    name = "Physics formula (baseline)"

    def fit(self, X, y=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return nominal_energy_kwh(X.distance_km.values, X.congestion_index.values, X.load_kg.values,
                                  X.soh.values, X.ambient_temp_c.values)


def make_energy_artifact(model, model_name, metrics, vehicle_profiles, notes="") -> dict:
    return {"artifact_type": "nura_energy_model", "artifact_version": 1,
            "trained_at": datetime.now().isoformat(timespec="seconds"), "dataset_version": DATASET_VERSION,
            "feature_columns": ENERGY_FEATURES, "model": model, "model_name": model_name,
            "metrics": metrics, "vehicle_profiles": vehicle_profiles, "notes": notes}


class EnergyPredictor:
    def __init__(self, artifact: dict, source: str):
        self.a = artifact
        self.source = source
        self.is_demo = artifact.get("artifact_type") == "baseline_demo"
        self.vp = artifact.get("vehicle_profiles", {})
        self.fleet_wh = float(np.mean([v["wh_per_km"] for v in self.vp.values()])) if self.vp else 65.0

    @classmethod
    def load(cls, path: Path = ENERGY_ARTIFACT):
        path = Path(path)
        if path.exists():
            art = load_joblib_compat(path)
            if art.get("artifact_type") != "nura_energy_model":
                raise ValueError(f"{path} is not a NURA energy model artifact")
            return cls(art, str(path))
        return cls.physics_baseline()

    @classmethod
    def physics_baseline(cls):
        art = {"artifact_type": "baseline_demo", "model": PhysicsBaselineModel(), "model_name": PhysicsBaselineModel.name,
               "feature_columns": ENERGY_FEATURES, "metrics": {}, "vehicle_profiles": {}, "trained_at": None}
        return cls(art, "DEMO MODE - physics baseline (no trained model found)")

    def build_features(self, vehicle_ids, distance_km, congestion, soc_pct, soh, capacity_kwh,
                       ambient_temp_c=31.0, rain_mm=0.0, passengers=0, is_customer_trip=0) -> pd.DataFrame:
        n = len(vehicle_ids)
        b = lambda x: np.broadcast_to(np.asarray(x, dtype=float), (n,)).copy()
        cong = b(congestion)
        pax = b(passengers)
        prof = [self.vp.get(v, {"wh_per_km": self.fleet_wh, "legs": 0}) for v in vehicle_ids]
        return pd.DataFrame({
            "distance_km": b(distance_km), "avg_speed_kmph": FREE_FLOW_SPEED_KMPH / cong, "congestion_index": cong,
            "load_kg": DRIVER_KG + PASSENGER_KG * pax, "passengers": pax, "start_soc_pct": b(soc_pct),
            "soh": b(soh), "battery_capacity_kwh": b(capacity_kwh), "ambient_temp_c": b(ambient_temp_c),
            "rain_mm": b(rain_mm), "is_customer_trip": b(is_customer_trip),
            "vehicle_hist_wh_per_km": [p["wh_per_km"] for p in prof],
            "vehicle_hist_legs": [p["legs"] for p in prof],
        })

    def predict_kwh(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.a["model"].predict(X[self.a["feature_columns"]]), 0.0, None)

    def assess(self, X: pd.DataFrame, battery_cfg=None) -> pd.DataFrame:
        """kWh, % battery used, battery left, and whether the move is safe against the reserve."""
        cfg = battery_cfg or get_config().battery
        kwh = self.predict_kwh(X)
        usable = X.battery_capacity_kwh.values * X.soh.values
        pct = kwh / usable * 100
        pct_safe = pct * (1 + cfg.energy_safety_margin)
        remaining = X.start_soc_pct.values - pct
        return pd.DataFrame({"energy_kwh": kwh.round(3), "battery_pct_used": pct.round(2),
                             "remaining_soc_pct": remaining.round(1),
                             "is_safe": (X.start_soc_pct.values - pct_safe) >= cfg.min_reserve_pct})

    def info(self):
        return {"source": self.source, "demo_mode": self.is_demo, "model_name": self.a.get("model_name"),
                "trained_at": self.a.get("trained_at"), "metrics": self.a.get("metrics", {})}
