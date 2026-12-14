"""
Synthetic demand, weather, traffic, events, fleet and shift generation.

Every function takes a numpy Generator so the whole dataset is reproducible
from one seed. The relationships built in here are what the ML models later
have to discover:

- demand depends on hour of day, weekday/weekend and zone type
- morning peaks in residential + transit zones, evening peaks in office +
  commercial zones
- rain raises auto demand and congestion
- special events create local spikes
- demand has temporal correlation (AR(1) noise) and spatial correlation
  (a city-wide noise component shared by all zones)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.energy_physics import FREE_FLOW_SPEED_KMPH

SLOT_MIN = 15
SLOTS_PER_DAY = 24 * 60 // SLOT_MIN

# Hourly relative request rates (24 values) by zone type. Normalised later.
PROFILES = {
    "weekday": {
        "transit":     [0.30, 0.18, 0.12, 0.12, 0.40, 0.95, 1.50, 1.75, 1.60, 1.20, 1.00, 0.95, 0.95, 0.90, 0.90, 1.00, 1.20, 1.55, 1.75, 1.65, 1.40, 1.20, 0.90, 0.55],
        "residential": [0.10, 0.05, 0.03, 0.03, 0.10, 0.40, 1.10, 1.95, 2.15, 1.50, 1.00, 0.90, 0.85, 0.80, 0.80, 0.90, 1.00, 1.10, 1.30, 1.40, 1.20, 0.90, 0.50, 0.25],
        "office":      [0.05, 0.03, 0.02, 0.02, 0.05, 0.15, 0.35, 0.60, 0.90, 0.90, 0.90, 1.00, 1.30, 1.20, 1.00, 1.00, 1.30, 2.00, 2.45, 2.20, 1.60, 1.00, 0.50, 0.20],
        "commercial":  [0.10, 0.05, 0.03, 0.03, 0.05, 0.15, 0.35, 0.60, 0.80, 1.00, 1.20, 1.40, 1.40, 1.30, 1.30, 1.40, 1.60, 1.90, 2.10, 2.00, 1.70, 1.20, 0.60, 0.25],
        "event":       [0.10, 0.05, 0.03, 0.03, 0.10, 0.35, 0.90, 1.50, 1.60, 1.30, 1.10, 1.00, 1.00, 0.95, 0.95, 1.00, 1.10, 1.30, 1.50, 1.50, 1.30, 1.00, 0.55, 0.25],
    },
    "weekend": {
        "transit":     [0.35, 0.20, 0.12, 0.12, 0.35, 0.80, 1.20, 1.35, 1.35, 1.25, 1.20, 1.15, 1.10, 1.05, 1.10, 1.20, 1.40, 1.70, 1.85, 1.75, 1.50, 1.30, 1.00, 0.60],
        "residential": [0.12, 0.06, 0.03, 0.03, 0.08, 0.25, 0.55, 0.95, 1.25, 1.35, 1.30, 1.20, 1.10, 1.00, 1.00, 1.10, 1.30, 1.50, 1.60, 1.50, 1.30, 1.00, 0.55, 0.30],
        "office":      [0.05, 0.03, 0.02, 0.02, 0.04, 0.10, 0.20, 0.35, 0.50, 0.60, 0.65, 0.70, 0.80, 0.75, 0.70, 0.70, 0.80, 0.95, 1.00, 0.95, 0.80, 0.60, 0.30, 0.15],
        "commercial":  [0.12, 0.06, 0.03, 0.03, 0.04, 0.10, 0.25, 0.45, 0.75, 1.10, 1.50, 1.80, 1.90, 1.85, 1.85, 1.95, 2.20, 2.50, 2.65, 2.50, 2.10, 1.50, 0.75, 0.30],
        "event":       [0.12, 0.06, 0.03, 0.03, 0.08, 0.25, 0.60, 1.00, 1.20, 1.30, 1.30, 1.20, 1.15, 1.10, 1.10, 1.20, 1.40, 1.60, 1.70, 1.60, 1.40, 1.10, 0.60, 0.30],
    },
}
# Overall volume multiplier by day type and zone type (weekends: fewer office trips, more shopping)
DAYTYPE_VOLUME = {
    "weekday": {"transit": 1.0, "residential": 1.0, "office": 1.0, "commercial": 1.0, "event": 1.0},
    "weekend": {"transit": 1.05, "residential": 0.90, "office": 0.40, "commercial": 1.35, "event": 1.05},
}
# Drop-off attractiveness by zone type for morning / midday / evening / night
DROP_ATTRACTION = {
    "morning": {"office": 2.2, "transit": 1.4, "commercial": 0.8, "residential": 0.6, "event": 0.7},
    "midday":  {"office": 1.0, "transit": 1.1, "commercial": 1.6, "residential": 0.9, "event": 0.9},
    "evening": {"office": 0.4, "transit": 1.2, "commercial": 1.3, "residential": 1.9, "event": 1.0},
    "night":   {"office": 0.3, "transit": 1.3, "commercial": 0.6, "residential": 2.0, "event": 0.9},
}
WATERLOGGING_ZONES = {"Z02", "Z03", "Z08"}   # low-lying areas that flood in heavy rain (assumption)


def period_of_hour(h: int) -> str:
    if 5 <= h < 11:
        return "morning"
    if 11 <= h < 16:
        return "midday"
    if 16 <= h < 22:
        return "evening"
    return "night"


def _profile_per_slot(values: list[float]) -> np.ndarray:
    """Interpolate a 24-hour profile to 96 smooth 15-minute slots (mean = 1)."""
    values = list(values)
    for h in range(0, 5):          # NURA-style service is mostly 6:00-23:30, so night requests are rare
        values[h] *= 0.35
    hours = np.arange(24) + 0.5
    slot_centres = (np.arange(SLOTS_PER_DAY) + 0.5) * SLOT_MIN / 60.0
    v = np.interp(slot_centres, np.concatenate([[hours[-1] - 24], hours, [hours[0] + 24]]),
                  np.concatenate([[values[-1]], values, [values[0]]]))
    return v / v.mean()


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
def generate_weather(start: pd.Timestamp, n_days: int, rng: np.random.Generator) -> pd.DataFrame:
    """Hourly city-wide weather. Sept-Oct Chennai: hot, with evening thunderstorms."""
    rows = []
    for d in range(n_days):
        day = start + pd.Timedelta(days=d)
        rain = np.zeros(24)
        # Afternoon / evening thunderstorm on ~35 % of days, heavier as October starts
        p_storm = 0.30 + 0.15 * (d / max(n_days - 1, 1))
        if rng.random() < p_storm:
            s = int(rng.integers(14, 21))
            dur = int(rng.integers(1, 4))
            peak = rng.gamma(2.0, 6.0)
            for k in range(dur):
                if s + k < 24:
                    rain[s + k] += peak * rng.uniform(0.5, 1.0)
        if rng.random() < 0.10:  # occasional morning drizzle
            s = int(rng.integers(5, 10))
            rain[s:s + 2] += rng.gamma(1.5, 2.0)
        base_t = rng.normal(31.5, 1.2)
        for h in range(24):
            temp = base_t + 3.2 * np.sin((h - 9) / 24 * 2 * np.pi) - 0.35 * min(rain[h], 12)
            hum = np.clip(68 - 1.5 * (temp - 30) + 2.0 * min(rain[h], 10) + rng.normal(0, 3), 45, 98)
            r = round(float(rain[h]), 2)
            cond = "heavy_rain" if r >= 10 else "rain" if r >= 2.5 else "drizzle" if r > 0.2 else (
                "cloudy" if rng.random() < 0.3 else "clear")
            rows.append((day + pd.Timedelta(hours=h), round(float(temp), 1), round(float(hum), 1), r, cond))
    return pd.DataFrame(rows, columns=["timestamp", "temperature_c", "humidity_pct", "rain_mm", "condition"])


def generate_events(start: pd.Timestamp, n_days: int, zones: pd.DataFrame) -> pd.DataFrame:
    """Hand-designed synthetic special events (positions inside the 42-day window)."""
    def ts(day, hh, mm=0):
        return start + pd.Timedelta(days=day, hours=hh, minutes=mm)
    events = [
        ("EV01", "Cricket match (synthetic)", "Z16", ts(9, 17, 30), ts(9, 19, 30), 1.6, "before"),
        ("EV01", "Cricket match (synthetic)", "Z16", ts(9, 22, 30), ts(9, 23, 59), 5.0, "after"),
        ("EV02", "Festival evening (synthetic)", "Z08", ts(13, 16, 0), ts(13, 22, 0), 1.7, "during"),
        ("EV02", "Festival evening (synthetic)", "Z03", ts(13, 16, 0), ts(13, 22, 0), 1.5, "during"),
        ("EV03", "Trade expo (synthetic)", "Z01", ts(23, 13, 0), ts(23, 19, 0), 1.8, "during"),
        ("EV04", "Cricket match (synthetic)", "Z16", ts(30, 17, 30), ts(30, 19, 30), 1.6, "before"),
        ("EV04", "Cricket match (synthetic)", "Z16", ts(30, 22, 30), ts(30, 23, 59), 5.0, "after"),
        ("EV05", "Music concert (synthetic)", "Z13", ts(38, 21, 30), ts(38, 23, 30), 3.0, "after"),
    ]
    df = pd.DataFrame(events, columns=["event_id", "event_name", "zone_id", "start_ts", "end_ts",
                                       "demand_multiplier", "phase"])
    return df[df.start_ts < start + pd.Timedelta(days=n_days)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Traffic
# ---------------------------------------------------------------------------
CITY_CONGESTION_BY_HOUR = np.array([1.00, 1.00, 1.00, 1.00, 1.02, 1.08, 1.25, 1.55, 1.85, 1.80, 1.55, 1.40,
                                    1.38, 1.35, 1.35, 1.45, 1.60, 1.85, 1.95, 1.85, 1.60, 1.35, 1.15, 1.05])


def generate_traffic(start, n_days, zones: pd.DataFrame, weather: pd.DataFrame, rng) -> pd.DataFrame:
    """Congestion index per zone per 15 min (1.0 = free flow, 2.4 = gridlock)."""
    n_slots = n_days * SLOTS_PER_DAY
    hourly_rain = weather.rain_mm.values           # n_days*24
    zt = zones.zone_type.values
    type_add = np.array([{"commercial": 0.15, "transit": 0.12, "office": 0.08}.get(t, 0.0) for t in zt])
    out = np.zeros((n_slots, len(zones)))
    noise = np.zeros(len(zones))
    for s in range(n_slots):
        day, slot = divmod(s, SLOTS_PER_DAY)
        h = slot * SLOT_MIN // 60
        frac = (slot * SLOT_MIN % 60) / 60.0
        base = CITY_CONGESTION_BY_HOUR[h] * (1 - frac) + CITY_CONGESTION_BY_HOUR[(h + 1) % 24] * frac
        weekend = (start + pd.Timedelta(days=day)).dayofweek >= 5
        if weekend:
            base = 1 + (base - 1) * 0.65
        rain = hourly_rain[day * 24 + h]
        noise = 0.7 * noise + rng.normal(0, 0.04, len(zones))
        c = base + type_add * (base - 1) / 0.95 + 0.035 * min(rain, 15) + noise
        out[s] = np.clip(c, 1.0, 2.6)
    ts = start + pd.to_timedelta(np.arange(n_slots) * SLOT_MIN, unit="m")
    df = pd.DataFrame(out, columns=zones.zone_id.values)
    df["timestamp"] = ts
    long = df.melt(id_vars="timestamp", var_name="zone_id", value_name="congestion_index")
    long["congestion_index"] = long.congestion_index.round(3)
    long["avg_speed_kmph"] = (FREE_FLOW_SPEED_KMPH / long.congestion_index).round(2)
    rain_at = weather.set_index("timestamp").rain_mm.reindex(long.timestamp.dt.floor("h")).values
    flooded = (long.zone_id.isin(WATERLOGGING_ZONES).values) & (rain_at >= 12)
    long["road_condition"] = np.where(flooded, "waterlogged", "normal")
    # Waterlogging slows traffic further
    long.loc[flooded, "congestion_index"] = (long.loc[flooded, "congestion_index"] + 0.35).clip(upper=2.8)
    long.loc[flooded, "avg_speed_kmph"] = (FREE_FLOW_SPEED_KMPH / long.loc[flooded, "congestion_index"]).round(2)
    return long.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)


def congestion_array(traffic: pd.DataFrame, zone_ids: list[str]) -> np.ndarray:
    """Reshape traffic table to [slot, zone] array for fast lookup in the simulator."""
    piv = traffic.pivot(index="timestamp", columns="zone_id", values="congestion_index")[zone_ids]
    return piv.values


# ---------------------------------------------------------------------------
# Demand intensity and booking requests
# ---------------------------------------------------------------------------
def demand_intensity(start, n_days, zones, weather, events, city_daily_requests, rng) -> np.ndarray:
    """
    Expected number of booking requests per [15-min slot, zone].
    lambda = city volume x zone weight x time profile x day-type volume
             x rain effect x event effect x correlated random noise
    """
    n_z = len(zones)
    n_slots = n_days * SLOTS_PER_DAY
    weights = zones.demand_weight.values / zones.demand_weight.sum()
    prof = {dt: {zt: _profile_per_slot(v) for zt, v in d.items()} for dt, d in PROFILES.items()}
    lam = np.zeros((n_slots, n_z))
    rain_h = weather.rain_mm.values
    common = 0.0
    idio = np.zeros(n_z)
    zone_ids = zones.zone_id.values
    for d in range(n_days):
        date = start + pd.Timedelta(days=d)
        dtype = "weekend" if date.dayofweek >= 5 else "weekday"
        city_day = rng.lognormal(0, 0.05)
        zone_day = rng.lognormal(0, 0.07, n_z)
        if date.dayofweek == 4:          # Fridays a little busier in the evening
            city_day *= 1.04
        for slot in range(SLOTS_PER_DAY):
            s = d * SLOTS_PER_DAY + slot
            common = 0.85 * common + rng.normal(0, 0.05)
            idio = 0.80 * idio + rng.normal(0, 0.09, n_z)
            h = slot * SLOT_MIN // 60
            rain = rain_h[d * 24 + h]
            rain_mult = 1.0 + 0.30 * min(rain / 10.0, 1.6)
            for z in range(n_z):
                zt = zones.zone_type.iloc[z]
                lam[s, z] = (city_daily_requests / SLOTS_PER_DAY * weights[z] * n_z / n_z
                             * prof[dtype][zt][slot] * DAYTYPE_VOLUME[dtype][zt]
                             * city_day * zone_day[z] * rain_mult * np.exp(common + idio[z]))
    # Special events
    for ev in events.itertuples():
        zi = list(zone_ids).index(ev.zone_id)
        s0 = int((ev.start_ts - start) / pd.Timedelta(minutes=SLOT_MIN))
        s1 = int((ev.end_ts - start) / pd.Timedelta(minutes=SLOT_MIN)) + 1
        lam[s0:s1, zi] *= ev.demand_multiplier
        if ev.phase == "after":           # spill-over to nearby transit hubs
            for nb in ("Z06", "Z07"):
                if nb in zone_ids and nb != ev.zone_id:
                    lam[s0:s1, list(zone_ids).index(nb)] *= 1.3
    return lam


def drop_probabilities(zones: pd.DataFrame, dist_km: np.ndarray) -> dict:
    """P(drop zone | pickup zone, period) using a gravity model: attraction x exp(-distance/3.5km)."""
    out = {}
    zt = zones.zone_type.values
    for period, attr in DROP_ATTRACTION.items():
        a = np.array([attr[t] for t in zt]) * zones.demand_weight.values
        w = a[None, :] * np.exp(-dist_km / 3.5)
        np.fill_diagonal(w, np.diag(w) * 1.6)   # many short trips stay inside the zone
        out[period] = w / w.sum(axis=1, keepdims=True)
    return out


def sample_requests(lam: np.ndarray, start, zones, dist_km, intra_km, rng,
                    scheduled_share=0.04, id_prefix="BK", minute_offset=0) -> pd.DataFrame:
    """
    Draw booking requests from the intensity array.
    Returns one row per request with pickup/drop zones, trip distance, passengers,
    customer patience and whether it was booked in advance (scheduled).
    """
    from src.data_generation.chennai import random_point_in_polygon
    import h3

    counts = rng.poisson(lam)
    n_total = int(counts.sum())
    slot_idx, zone_idx = np.nonzero(counts)
    reps = counts[slot_idx, zone_idx]
    slot_rep = np.repeat(slot_idx, reps)
    zone_rep = np.repeat(zone_idx, reps)
    minute = slot_rep * SLOT_MIN + rng.integers(0, SLOT_MIN, n_total) + minute_offset
    order = np.argsort(minute, kind="stable")
    minute, zone_rep = minute[order], zone_rep[order]

    dropP = drop_probabilities(zones, dist_km)
    hours = (minute // 60) % 24
    periods = np.array([period_of_hour(h) for h in range(24)])[hours]
    drop = np.empty(n_total, dtype=int)
    for p in DROP_ATTRACTION:
        m = periods == p
        if m.any():
            cum = dropP[p][zone_rep[m]].cumsum(axis=1)
            u = rng.random(m.sum())[:, None]
            drop[m] = (u > cum).sum(axis=1)
    drop = np.minimum(drop, len(zones) - 1)

    same = drop == zone_rep
    trip_km = np.where(same,
                       0.9 + rng.gamma(3.0, intra_km[zone_rep] / 3.0),
                       dist_km[zone_rep, drop] * rng.lognormal(0, 0.12, n_total))
    passengers = rng.choice([1, 2, 3], size=n_total, p=[0.6, 0.3, 0.1])
    patience = np.clip(rng.normal(11.0, 3.0, n_total), 5.0, 20.0)
    scheduled = rng.random(n_total) < scheduled_share
    lead_min = np.where(scheduled, rng.integers(60, 360, n_total), 0)

    polys = zones.polygon.values
    centres = list(zip(zones.lat.values, zones.lon.values))
    p_lat = np.empty(n_total); p_lon = np.empty(n_total)
    d_lat = np.empty(n_total); d_lon = np.empty(n_total)
    for i in range(n_total):
        p_lat[i], p_lon[i] = random_point_in_polygon(polys[zone_rep[i]], rng, centres[zone_rep[i]])
        d_lat[i], d_lon[i] = random_point_in_polygon(polys[drop[i]], rng, centres[drop[i]])
    df = pd.DataFrame({
        "booking_id": [f"{id_prefix}{i + 1:07d}" for i in range(n_total)],
        "request_minute": minute.astype(int),
        "request_ts": start + pd.to_timedelta(minute, unit="m"),
        "pickup_zone_idx": zone_rep, "drop_zone_idx": drop,
        "pickup_zone_id": zones.zone_id.values[zone_rep], "drop_zone_id": zones.zone_id.values[drop],
        "pickup_lat": p_lat.round(6), "pickup_lon": p_lon.round(6),
        "drop_lat": d_lat.round(6), "drop_lon": d_lon.round(6),
        "trip_distance_km": trip_km.round(3), "passengers": passengers,
        "customer_patience_min": patience.round(1),
        "booking_type": np.where(scheduled, "scheduled", "on_demand"),
        "scheduled_lead_min": lead_min,
    })
    df["pickup_h3_res9"] = [h3.latlng_to_cell(a, b, 9) for a, b in zip(df.pickup_lat, df.pickup_lon)]
    return df


# ---------------------------------------------------------------------------
# Fleet, drivers and shifts
# ---------------------------------------------------------------------------
@dataclass
class FleetTables:
    vehicles: pd.DataFrame
    drivers: pd.DataFrame
    shifts: pd.DataFrame


SHIFT_TYPES = {
    # name: (start hour, length hours, share of drivers, break window start hour, break window end hour)
    # Breaks are placed outside the morning and evening peaks, as a fleet operator would plan them.
    "early":   (6.0, 9.0, 0.42, 11.0, 12.5),
    "general": (10.0, 9.0, 0.13, 14.5, 15.5),
    "late":    (14.5, 9.0, 0.45, 15.75, 16.75),
}


def generate_fleet(n: int, zones: pd.DataFrame, hubs, start, n_days, rng) -> FleetTables:
    hub_zone = [h.zone_id for h in hubs]
    models = rng.choice(["EA-74 (7.4 kWh)", "EA-80 (8.0 kWh)"], size=n, p=[0.6, 0.4])
    cap = np.where(np.char.startswith(models.astype(str), "EA-74"), 7.4, 8.0)
    age_years = rng.integers(0, 4, n)
    soh = np.clip(1.0 - 0.025 * age_years - rng.gamma(2.0, 0.008, n), 0.80, 1.0)
    vehicle_factor = rng.lognormal(0, 0.05, n).clip(0.88, 1.15)
    vehicles = pd.DataFrame({
        "vehicle_id": [f"NV{i + 1:03d}" for i in range(n)],
        "model": models, "battery_capacity_kwh": cap,
        "soh_pct": (soh * 100).round(1),
        "commission_year": 2026 - age_years,
        "odometer_start_km": (age_years * rng.normal(24000, 3000, n) + rng.uniform(500, 6000, n)).round(0),
        "home_hub_id": [hubs[i % len(hubs)].hub_id for i in range(n)],
        "assigned_driver_id": [f"DRV{i + 1:03d}" for i in range(n)],
        "efficiency_factor_hidden": vehicle_factor.round(3),   # NOT given to models
    })
    names = list(SHIFT_TYPES)
    shares = np.array([SHIFT_TYPES[k][2] for k in names])
    stype = rng.choice(names, size=n, p=shares / shares.sum())
    # Drivers take their auto home and charge it overnight (home or nearest depot),
    # so each shift starts in the driver's home zone.
    driver_home = rng.choice(zones.zone_id.values, size=n, p=(zones.demand_weight / zones.demand_weight.sum()).values)
    vehicles["home_zone_id"] = driver_home
    drivers = pd.DataFrame({
        "driver_id": [f"DRV{i + 1:03d}" for i in range(n)],
        "display_name": [f"Driver {i + 1:03d}" for i in range(n)],
        "vehicle_id": vehicles.vehicle_id.values,
        "shift_type": stype,
        "experience_years": rng.integers(1, 15, n),
        "rating": np.clip(rng.normal(4.6, 0.2, n), 3.8, 5.0).round(2),
        "reposition_acceptance_propensity": np.clip(rng.beta(8, 2, n), 0.4, 0.99).round(2),
        "home_zone_id": driver_home,
        "weekly_off_day": rng.integers(0, 7, n),   # 0 = Monday
    })
    rows = []
    for i, d in drivers.iterrows():
        h0, length, _, b0, b1 = SHIFT_TYPES[d.shift_type]
        for day in range(n_days):
            date = start + pd.Timedelta(days=day)
            if date.dayofweek == d.weekly_off_day:
                continue
            if rng.random() < 0.03:   # random leave
                continue
            st = day * 1440 + int(h0 * 60 + rng.normal(0, 12))
            en = st + int(length * 60 + rng.normal(0, 15))
            bs = day * 1440 + int(rng.uniform(b0, b1) * 60)
            bl = int(rng.choice([30, 40, 45]))
            rows.append((f"SH{len(rows) + 1:06d}", d.driver_id, d.vehicle_id, date.date().isoformat(),
                         st, en, bs, bs + bl))
    shifts = pd.DataFrame(rows, columns=["shift_id", "driver_id", "vehicle_id", "date",
                                         "start_minute", "end_minute", "break_start_minute", "break_end_minute"])
    return FleetTables(vehicles, drivers, shifts)
