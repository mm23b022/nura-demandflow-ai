"""
Load the synthetic CSV files and rebuild the simulation "world".

Used by the notebooks, the experiment runner and the FastAPI backend, so all
three work from exactly the same files in data/synthetic/.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkt

from src.config import DATA_DIR, AppConfig, get_config
from src.data_generation.chennai import ChargingHub
from src.simulation.engine import SimContext

SLOT_MIN = 15
SLOTS_PER_DAY = 96

REQUIRED_FILES = [
    "vehicles.csv", "drivers.csv", "zones.csv", "bookings.csv", "vehicle_locations.csv",
    "battery_telemetry.csv", "charging_sessions.csv", "driver_shifts.csv", "scheduled_bookings.csv",
    "traffic_conditions.csv", "weather_conditions.csv",
]


def check_files(data_dir: Path = DATA_DIR) -> list[str]:
    """Return the list of missing required files (empty list = all present)."""
    return [f for f in REQUIRED_FILES if not (Path(data_dir) / f).exists()]


def read_csv(name: str, data_dir: Path = DATA_DIR, **kw) -> pd.DataFrame:
    path = Path(data_dir) / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate the data first:  python generate_synthetic_data.py")
    return pd.read_csv(path, **kw)


def load_zones(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    z = read_csv("zones.csv", data_dir)
    z["polygon"] = z.polygon_wkt.apply(wkt.loads)
    return z


def load_bookings(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return read_csv("bookings.csv", data_dir, parse_dates=["request_ts", "assigned_ts", "pickup_ts", "dropoff_ts"])


def manifest(data_dir: Path = DATA_DIR) -> dict:
    p = Path(data_dir) / "dataset_manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def demand_counts(bookings: pd.DataFrame, zone_ids: list[str], start: pd.Timestamp, n_slots: int) -> np.ndarray:
    """Number of booking REQUESTS per [15-min slot, zone]. Requests (not completed trips) = true demand.
    Scheduled bookings are excluded: they are known in advance and handled separately."""
    b = bookings[bookings.booking_type == "on_demand"]
    slot = ((b.request_ts - start) / pd.Timedelta(minutes=SLOT_MIN)).astype(int).values
    zi = pd.Categorical(b.pickup_zone_id, categories=zone_ids).codes
    counts = np.zeros((n_slots, len(zone_ids)))
    ok = (slot >= 0) & (slot < n_slots) & (zi >= 0)
    np.add.at(counts, (slot[ok], zi[ok]), 1)
    return counts


@dataclass
class World:
    ctx: SimContext
    zones: pd.DataFrame
    vehicles: pd.DataFrame
    drivers: pd.DataFrame
    shifts: pd.DataFrame            # minute-based shift table for the simulator
    requests: pd.DataFrame          # bookings in simulator format
    bookings: pd.DataFrame
    weather: pd.DataFrame
    traffic: pd.DataFrame
    events: pd.DataFrame
    start: pd.Timestamp
    n_days: int
    zone_cycle_min: np.ndarray      # typical minutes a vehicle is busy per trip started in a zone
    manifest: dict


def bookings_to_requests(b: pd.DataFrame, zone_ids: list[str], start: pd.Timestamp) -> pd.DataFrame:
    zid = {z: i for i, z in enumerate(zone_ids)}
    r = b[["booking_id", "request_ts", "pickup_zone_id", "drop_zone_id", "pickup_lat", "pickup_lon",
           "drop_lat", "drop_lon", "trip_distance_km", "passengers", "customer_patience_min",
           "booking_type", "scheduled_lead_min", "pickup_h3_res9"]].copy()
    r["request_minute"] = ((r.request_ts - start) / pd.Timedelta(minutes=1)).astype(int)
    r["pickup_zone_idx"] = r.pickup_zone_id.map(zid)
    r["drop_zone_idx"] = r.drop_zone_id.map(zid)
    return r.sort_values("request_minute", kind="stable").reset_index(drop=True)


def load_world(data_dir: Path = DATA_DIR, cfg: AppConfig | None = None) -> World:
    cfg = cfg or get_config()
    data_dir = Path(data_dir)
    missing = check_files(data_dir)
    if missing:
        raise FileNotFoundError(f"Missing files in {data_dir}: {missing}. Run: python generate_synthetic_data.py")
    zones = load_zones(data_dir)
    zone_ids = list(zones.zone_id)
    n = len(zones)
    mat = read_csv("zone_travel_matrix.csv", data_dir)
    dist = mat.pivot(index="from_zone_id", columns="to_zone_id", values="road_distance_km").loc[zone_ids, zone_ids].to_numpy(copy=True)
    intra = np.clip(0.42 * np.sqrt(zones.area_km2.values), 1.3, 3.8)
    np.fill_diagonal(dist, intra)
    hubs_df = read_csv("charging_hubs.csv", data_dir)
    hubs = [ChargingHub(r.hub_id, r.zone_id, r.lat, r.lon, int(r.n_chargers)) for r in hubs_df.itertuples()]
    weather = read_csv("weather_conditions.csv", data_dir, parse_dates=["timestamp"])
    traffic = read_csv("traffic_conditions.csv", data_dir, parse_dates=["timestamp"])
    events = read_csv("special_events.csv", data_dir, parse_dates=["start_ts", "end_ts"])
    start = weather.timestamp.min().normalize()
    n_days = int(len(weather) // 24)
    cong = traffic.pivot(index="timestamp", columns="zone_id", values="congestion_index")[zone_ids].to_numpy(copy=True)
    bookings = load_bookings(data_dir)
    counts = demand_counts(bookings, zone_ids, start, n_days * SLOTS_PER_DAY)
    vehicles = read_csv("vehicles.csv", data_dir)
    drivers = read_csv("drivers.csv", data_dir)
    sh = read_csv("driver_shifts.csv", data_dir,
                  parse_dates=["planned_start_ts", "planned_end_ts", "break_start_ts", "break_end_ts"])
    to_min = lambda s: ((s - start) / pd.Timedelta(minutes=1)).astype(int)
    shifts = pd.DataFrame({"shift_id": sh.shift_id, "driver_id": sh.driver_id, "vehicle_id": sh.vehicle_id,
                           "date": sh.date, "start_minute": to_min(sh.planned_start_ts),
                           "end_minute": to_min(sh.planned_end_ts),
                           "break_start_minute": to_min(sh.break_start_ts),
                           "break_end_minute": to_min(sh.break_end_ts)})
    done = bookings[bookings.status == "completed"]
    cyc = (done.pickup_eta_min + done.trip_duration_min).groupby(done.pickup_zone_id).mean()
    zone_cycle = cyc.reindex(zone_ids).fillna(cyc.mean()).values
    ctx = SimContext(zones=zones, dist_km=dist, intra_km=intra, cong=cong,
                     rain_hourly=weather.rain_mm.values, temp_hourly=weather.temperature_c.values,
                     hubs=hubs, start=start, demand_counts=counts, events=events,
                     matrix_source=str(mat.source.iloc[0]), config=cfg)
    ctx.zone_cycle_min = zone_cycle
    return World(ctx=ctx, zones=zones, vehicles=vehicles, drivers=drivers, shifts=shifts,
                 requests=bookings_to_requests(bookings, zone_ids, start), bookings=bookings,
                 weather=weather, traffic=traffic, events=events, start=start, n_days=n_days,
                 zone_cycle_min=zone_cycle, manifest=manifest(data_dir))


@lru_cache(maxsize=2)
def cached_world(data_dir: str = str(DATA_DIR)) -> World:
    return load_world(Path(data_dir))
