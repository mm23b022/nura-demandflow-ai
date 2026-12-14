"""Saved models load correctly and produce sensible output; demo mode works without them."""
import numpy as np

from src.config import MODELS_DIR
from src.energy_prediction.model import EnergyPredictor
from src.forecasting.features import FEATURE_COLUMNS, compute_features, event_multiplier_array, historical_profile
from src.forecasting.models import DemandForecaster


def test_artifacts_exist_and_load(world):
    assert (MODELS_DIR / "demand_forecaster.joblib").exists() and (MODELS_DIR / "energy_model.joblib").exists()
    fc = DemandForecaster.load(world=world)
    en = EnergyPredictor.load()
    assert not fc.is_demo and not en.is_demo
    assert fc.a["feature_columns"] == FEATURE_COLUMNS
    assert set(fc.a["horizons"]) == {15, 30, 60}


def test_forecast_output(world, models):
    fc, _ = models
    slot = (world.n_days - 2) * 96 + 72
    p = fc.predict_at(world.ctx.demand_counts, slot, world.ctx)
    assert len(p) == len(world.zones)
    for h in (15, 30, 60):
        assert (p[f"pred_{h}"] >= 0).all()
    assert p.pred_60.sum() > p.pred_15.sum()            # longer window -> more requests


def test_demo_mode_without_artifacts(world, tmp_path):
    fc = DemandForecaster.load(tmp_path / "missing.joblib", world=world)
    en = EnergyPredictor.load(tmp_path / "missing.joblib")
    assert fc.is_demo and en.is_demo and "DEMO MODE" in fc.source
    p = fc.predict_at(world.ctx.demand_counts, 30 * 96 + 40, world.ctx)
    assert (p.pred_30 >= 0).all()
    X = en.build_features(["NV001"], 5.0, 1.5, 80, 0.95, 7.4)
    assert 0.2 < en.predict_kwh(X)[0] < 0.6


def test_features_use_only_the_past(world):
    """Changing demand at or after slot t must not change the features for slot t."""
    counts = world.ctx.demand_counts.copy()
    zids = list(world.zones.zone_id)
    hist = historical_profile(counts, world.start, 28 * 96)
    em = event_multiplier_array(world.events, world.start, counts.shape[0], zids)
    t = 30 * 96 + 50
    f1 = compute_features(counts, np.array([t]), world.start, zids, hist, world.ctx.rain_hourly, world.ctx.temp_hourly, em)
    counts[t:] += 7
    f2 = compute_features(counts, np.array([t]), world.start, zids, hist, world.ctx.rain_hourly, world.ctx.temp_hourly, em)
    assert np.allclose(f1[FEATURE_COLUMNS].values, f2[FEATURE_COLUMNS].values)
