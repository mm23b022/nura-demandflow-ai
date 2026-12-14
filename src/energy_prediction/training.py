"""Reusable energy-model training (used by scripts/train_models.py; notebook 03 shows the same steps)."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.config import DATA_DIR, MODELS_DIR
from src.energy_prediction.model import (ENERGY_ARTIFACT, ENERGY_FEATURES, PhysicsBaselineModel,
                                         make_energy_artifact, prepare_energy_table, vehicle_profile_table)
from src.forecasting.models import evaluate

SEED = 42


def energy_model_zoo() -> dict:
    return {
        "Physics formula": PhysicsBaselineModel(),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=16, min_samples_leaf=3, n_jobs=-1,
                                               random_state=SEED),
        "XGBoost": xgb.XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.04, subsample=0.85,
                                    colsample_bytree=0.9, random_state=SEED, n_jobs=2),
    }


def train_energy(train_days=28, val_days=7, log=print) -> dict:
    legs = pd.read_csv(DATA_DIR / "trip_energy_log.csv")
    df = prepare_energy_table(legs)
    start = df.start_ts.min().normalize()
    c1, c2 = start + pd.Timedelta(days=train_days), start + pd.Timedelta(days=train_days + val_days)
    tr, va, te = df.start_ts < c1, (df.start_ts >= c1) & (df.start_ts < c2), df.start_ts >= c2
    X, y = ENERGY_FEATURES, "energy_kwh"
    scores, rows = {}, []
    for name, m in energy_model_zoo().items():
        m.fit(df.loc[tr, X], df.loc[tr, y])
        scores[name] = evaluate(df.loc[va, y], m.predict(df.loc[va, X]))
        rows.append({"model": name, "split": "validation", **scores[name]})
        log(f"{name:<18} val {scores[name]}")
    best = min((n for n in scores if n != "Physics formula"), key=lambda n: scores[n]["MAE"])
    final = energy_model_zoo()[best].fit(df.loc[tr | va, X], df.loc[tr | va, y])
    test = evaluate(df.loc[te, y], final.predict(df.loc[te, X]))
    test_base = evaluate(df.loc[te, y], PhysicsBaselineModel().predict(df.loc[te, X]))
    rows += [{"model": best, "split": "test", **test}, {"model": "Physics formula", "split": "test", **test_base}]
    log(f"selected {best}: test {test} vs physics {test_base}")
    metrics = {"selected_model": best, "validation": scores, "test": test, "test_baseline": test_base}
    art = make_energy_artifact(final, best, metrics, vehicle_profile_table(df[tr | va]),
                               notes=f"train days 1-{train_days}, validation next {val_days}, test the rest")
    return {"artifact": art, "results": pd.DataFrame(rows), "table": df, "masks": (tr, va, te)}


def save_energy(art: dict, path=ENERGY_ARTIFACT):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, path)
    meta = {k: art[k] for k in ("artifact_type", "trained_at", "dataset_version", "feature_columns", "model_name",
                                "metrics", "notes")}
    (MODELS_DIR / "energy_model_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
