"""
Reusable training routines (used by scripts/train_models.py for automation).
The notebooks contain the same steps written out cell by cell for learning.
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.config import MODELS_DIR
from src.forecasting.features import FEATURE_COLUMNS, HORIZONS, build_training_table
from src.forecasting.models import (DEMAND_ARTIFACT, HistoricalAverageModel, evaluate, make_artifact)

SEED = 42


def demand_model_zoo(h: int) -> dict:
    return {
        "Historical average": HistoricalAverageModel(h),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=5,
                                               n_jobs=-1, random_state=SEED),
        "XGBoost": xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.04, subsample=0.85,
                                    colsample_bytree=0.85, objective="count:poisson", random_state=SEED,
                                    n_jobs=2),
        "LightGBM": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                                      subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                                      objective="poisson", random_state=SEED, verbose=-1),
    }


def split_masks(df: pd.DataFrame, train_days: int, val_days: int):
    s = df.slot.values
    tr = s < train_days * 96
    va = (s >= train_days * 96) & (s < (train_days + val_days) * 96)
    te = s >= (train_days + val_days) * 96
    return tr, va, te


def train_demand(world, train_days=28, val_days=7, log=print) -> dict:
    zone_ids = list(world.zones.zone_id)
    df, hist = build_training_table(world.ctx.demand_counts, world.start, zone_ids, world.weather.rain_mm.values,
                                    world.weather.temperature_c.values, world.events, train_days * 96)
    tr, va, te = split_masks(df, train_days, val_days)
    X = FEATURE_COLUMNS
    results, best_models, best_names, metrics = [], {}, {}, {}
    for h in HORIZONS:
        y = f"y_{h}"
        val_scores = {}
        for name, m in demand_model_zoo(h).items():
            m.fit(df.loc[tr, X], df.loc[tr, y])
            p = np.clip(m.predict(df.loc[va, X]), 0, None)
            val_scores[name] = evaluate(df.loc[va, y], p)
            results.append({"horizon": h, "model": name, "split": "validation", **val_scores[name]})
            log(f"h={h:>2} {name:<20} val {val_scores[name]}")
        best = min((n for n in val_scores if n != "Historical average"), key=lambda n: val_scores[n]["WAPE_pct"])
        # refit the winner on train + validation, then measure once on the untouched test period
        final = demand_model_zoo(h)[best]
        final.fit(df.loc[tr | va, X], df.loc[tr | va, y])
        pt = np.clip(final.predict(df.loc[te, X]), 0, None)
        base = HistoricalAverageModel(h).predict(df.loc[te, X])
        test_best, test_base = evaluate(df.loc[te, y], pt), evaluate(df.loc[te, y], base)
        results.append({"horizon": h, "model": best, "split": "test", **test_best})
        results.append({"horizon": h, "model": "Historical average", "split": "test", **test_base})
        best_models[h], best_names[h] = final, best
        metrics[h] = {"selected_model": best, "validation": val_scores, "test": test_best, "test_baseline": test_base}
        log(f"h={h:>2} selected {best}: test {test_best} vs baseline {test_base}")
    quant = {}
    for h in HORIZONS:
        quant[h] = {}
        for q, a in (("p10", 0.1), ("p90", 0.9)):
            m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=300, learning_rate=0.05,
                                  num_leaves=31, random_state=SEED, verbose=-1)
            m.fit(df.loc[tr | va, X], df.loc[tr | va, f"y_{h}"])
            quant[h][q] = m
    art = make_artifact(best_models, best_names, hist, zone_ids, metrics, quant,
                        notes=f"train days 1-{train_days}, validation {train_days + 1}-{train_days + val_days}, "
                              f"test {train_days + val_days + 1}-{world.n_days}")
    return {"artifact": art, "results": pd.DataFrame(results), "table": df, "masks": (tr, va, te)}


def save_demand(art: dict, path=DEMAND_ARTIFACT):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, path)
    meta = {k: v for k, v in art.items() if k in ("artifact_type", "trained_at", "dataset_version", "feature_columns",
                                                    "horizons", "zone_ids", "notes")}
    meta["model_names"] = {str(k): v for k, v in art["model_names"].items()}
    meta["metrics"] = {str(k): v for k, v in art["metrics"].items()}
    (MODELS_DIR / "demand_forecaster_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
