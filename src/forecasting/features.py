"""
Feature engineering for zone-level demand forecasting.

Unit of prediction: one zone at one 15-minute boundary t.
Targets:  y_15 = requests in [t, t+15),  y_30 = [t, t+30),  y_60 = [t, t+60)

IMPORTANT - no leakage:
every feature for boundary t uses ONLY slots strictly before t (or things known in
advance, like the calendar and scheduled events). The same function builds the
training table (many t's at once) and the live features inside the simulator /
backend (one t), so training and serving can never disagree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SLOT_MIN = 15
SLOTS_PER_DAY = 96
SLOTS_PER_WEEK = 7 * SLOTS_PER_DAY
HORIZONS = (15, 30, 60)

FEATURE_COLUMNS = [
    "zone_code", "hour", "slot_sin", "slot_cos", "day_of_week", "is_weekend",
    "lag_15", "lag_30", "lag_60", "lag_prev_15", "trend_30", "rolling_mean_4h",
    "same_slot_yesterday", "same_slot_last_week", "next_60_yesterday", "next_60_last_week",
    "city_lag_60", "hist_mean_15", "rain_mm_now", "rain_mm_prev_hour", "temperature_c",
    "event_multiplier",
]


def window_sum(cum: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of counts in slots [a, b) using a cumulative sum with a leading zero row.
    Slots before 0 count as zero. Shapes: cum [n_slots+1, n_z], a/b [m] -> [m, n_z]."""
    a = np.clip(a, 0, cum.shape[0] - 1)
    b = np.clip(b, 0, cum.shape[0] - 1)
    return cum[b] - cum[a]


def historical_profile(counts: np.ndarray, start: pd.Timestamp, train_slots: int) -> np.ndarray:
    """Average requests per 15 min by [zone, slot_of_day, is_weekend], using TRAINING slots only."""
    n_z = counts.shape[1]
    prof = np.zeros((n_z, SLOTS_PER_DAY, 2))
    days = train_slots // SLOTS_PER_DAY
    c = counts[:days * SLOTS_PER_DAY].reshape(days, SLOTS_PER_DAY, n_z)
    wk = np.array([(start + pd.Timedelta(days=d)).dayofweek >= 5 for d in range(days)])
    for w in (0, 1):
        sel = wk == bool(w)
        if sel.any():
            prof[:, :, w] = c[sel].mean(axis=0).T
        else:
            prof[:, :, w] = c.mean(axis=0).T
    return prof


def event_multiplier_array(events: pd.DataFrame | None, start, n_slots, zone_ids) -> np.ndarray:
    """Known-in-advance event effect per [slot, zone] (1 = no event)."""
    m = np.ones((n_slots, len(zone_ids)))
    if events is None or len(events) == 0:
        return m
    zid = {z: i for i, z in enumerate(zone_ids)}
    for ev in events.itertuples():
        if ev.zone_id not in zid:
            continue
        s0 = int((pd.Timestamp(ev.start_ts) - start) / pd.Timedelta(minutes=SLOT_MIN))
        s1 = int((pd.Timestamp(ev.end_ts) - start) / pd.Timedelta(minutes=SLOT_MIN)) + 1
        s0, s1 = max(s0, 0), min(s1, n_slots)
        if s1 > s0:
            m[s0:s1, zid[ev.zone_id]] = np.maximum(m[s0:s1, zid[ev.zone_id]], ev.demand_multiplier)
    return m


def compute_features(counts: np.ndarray, slots: np.ndarray, start: pd.Timestamp, zone_ids: list[str],
                     hist_profile: np.ndarray, rain_hourly: np.ndarray, temp_hourly: np.ndarray,
                     event_mult: np.ndarray, with_targets: bool = False) -> pd.DataFrame:
    """
    Build the feature table for forecast boundaries `slots` (array of slot indices) and all zones.
    counts: [n_slots, n_z] requests; only rows < t are read for features at boundary t.
    """
    slots = np.asarray(slots, dtype=int)
    n_z = counts.shape[1]
    cum = np.vstack([np.zeros((1, n_z)), np.cumsum(counts, axis=0)])
    t = slots
    f = {}
    f["lag_15"] = window_sum(cum, t - 1, t)
    f["lag_30"] = window_sum(cum, t - 2, t)
    f["lag_60"] = window_sum(cum, t - 4, t)
    f["lag_prev_15"] = window_sum(cum, t - 2, t - 1)
    f["trend_30"] = f["lag_30"] - window_sum(cum, t - 4, t - 2)
    f["rolling_mean_4h"] = window_sum(cum, t - 16, t) / 16.0
    f["same_slot_yesterday"] = window_sum(cum, t - SLOTS_PER_DAY, t - SLOTS_PER_DAY + 1)
    f["same_slot_last_week"] = window_sum(cum, t - SLOTS_PER_WEEK, t - SLOTS_PER_WEEK + 1)
    f["next_60_yesterday"] = window_sum(cum, t - SLOTS_PER_DAY, t - SLOTS_PER_DAY + 4)
    f["next_60_last_week"] = window_sum(cum, t - SLOTS_PER_WEEK, t - SLOTS_PER_WEEK + 4)
    f["city_lag_60"] = np.repeat(f["lag_60"].sum(axis=1, keepdims=True), n_z, axis=1)
    ts = start + pd.to_timedelta(t * SLOT_MIN, unit="m")
    sod = t % SLOTS_PER_DAY
    dow = np.asarray(ts.dayofweek)
    wk = (dow >= 5).astype(int)
    f["hist_mean_15"] = hist_profile[:, sod, wk].T          # [m, n_z]
    hour_idx = (t * SLOT_MIN) // 60
    rain = np.asarray(rain_hourly)
    temp = np.asarray(temp_hourly)
    hi = np.clip(hour_idx, 0, len(rain) - 1)
    f["rain_mm_now"] = np.repeat(rain[hi][:, None], n_z, axis=1)
    f["rain_mm_prev_hour"] = np.repeat(rain[np.clip(hi - 1, 0, len(rain) - 1)][:, None], n_z, axis=1)
    f["temperature_c"] = np.repeat(temp[hi][:, None], n_z, axis=1)
    em = event_mult[np.clip(t, 0, event_mult.shape[0] - 1)]
    em2 = event_mult[np.clip(t + 3, 0, event_mult.shape[0] - 1)]
    f["event_multiplier"] = np.maximum(em, em2)

    m = len(t)
    out = {k: v.reshape(-1) for k, v in f.items()}
    out["slot"] = np.repeat(t, n_z)
    out["zone_code"] = np.tile(np.arange(n_z), m)
    out["zone_id"] = np.tile(np.array(zone_ids), m)
    out["timestamp"] = np.repeat(ts.values, n_z)
    out["hour"] = np.repeat((sod * SLOT_MIN) // 60, n_z)
    out["slot_sin"] = np.repeat(np.sin(2 * np.pi * sod / SLOTS_PER_DAY), n_z)
    out["slot_cos"] = np.repeat(np.cos(2 * np.pi * sod / SLOTS_PER_DAY), n_z)
    out["day_of_week"] = np.repeat(dow, n_z)
    out["is_weekend"] = np.repeat(wk, n_z)
    if with_targets:
        for h in HORIZONS:
            k = h // SLOT_MIN
            ok = (t + k) <= counts.shape[0]
            y = window_sum(cum, t, t + k).astype(float)
            y[~ok] = np.nan
            out[f"y_{h}"] = y.reshape(-1)
    df = pd.DataFrame(out)
    return df


def build_training_table(counts, start, zone_ids, rain_hourly, temp_hourly, events, train_slots: int,
                         first_slot: int = SLOTS_PER_WEEK) -> tuple[pd.DataFrame, np.ndarray]:
    """Feature table for every 15-min boundary from day 8 onwards (needs one week of lags)."""
    hist = historical_profile(counts, start, train_slots)
    em = event_multiplier_array(events, start, counts.shape[0], zone_ids)
    slots = np.arange(first_slot, counts.shape[0])
    df = compute_features(counts, slots, start, zone_ids, hist, rain_hourly, temp_hourly, em, with_targets=True)
    df = df.dropna(subset=[f"y_{h}" for h in HORIZONS]).reset_index(drop=True)
    return df, hist
