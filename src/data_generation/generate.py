"""
Generate the full SYNTHETIC Chennai e-auto dataset.

Pipeline
--------
1. Zones (real Chennai neighbourhood centres) + Voronoi boundaries + H3 ids
2. Road distance / time matrix between zones (OSRM on OpenStreetMap, or labelled fallback)
3. Weather, special events, traffic congestion
4. Demand intensity -> booking requests (Poisson process)
5. Fleet: vehicles, drivers, shifts
6. Run the fleet simulator for the whole period with NO repositioning
   (today's status quo). The simulator decides which bookings are completed,
   cancelled or unserved, and produces GPS pings, battery telemetry,
   charging sessions and per-leg energy records that are all consistent.
7. Write CSV files + manifest + GeoJSON.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_LABEL, DATASET_VERSION, AppConfig, get_config
from src.data_generation import chennai, demand
from src.simulation.engine import FleetSimulator, SimContext


def intra_zone_km(zones: pd.DataFrame) -> np.ndarray:
    """Typical trip length inside a zone grows with the zone's size."""
    return np.clip(0.42 * np.sqrt(zones.area_km2.values), 1.3, 3.8)


def build_world(cfg: AppConfig, use_osrm: bool = True, log=print):
    g = cfg.generator
    rng = np.random.default_rng(g.seed)
    start = pd.Timestamp(g.start_date)
    zones = chennai.zones_dataframe()
    hubs = chennai.charging_hubs(zones, cfg.battery.chargers_per_hub)
    log(f"[1/6] {len(zones)} zones, {len(hubs)} charging hubs")
    matrix = chennai.travel_matrix(zones, use_osrm=use_osrm)
    log(f"[2/6] travel matrix source: {matrix.source.iloc[0]}")
    n = len(zones)
    dist = matrix.road_distance_km.values.reshape(n, n).copy()
    intra = intra_zone_km(zones)
    np.fill_diagonal(dist, intra)
    weather = demand.generate_weather(start, g.n_days, rng)
    events = demand.generate_events(start, g.n_days, zones)
    traffic = demand.generate_traffic(start, g.n_days, zones, weather, rng)
    log(f"[3/6] weather ({len(weather)} h), {events.event_id.nunique()} events, traffic ({len(traffic)} rows)")
    lam = demand.demand_intensity(start, g.n_days, zones, weather, events, g.city_daily_requests, rng)
    requests = demand.sample_requests(lam, start, zones, dist, intra, rng, g.scheduled_share)
    log(f"[4/6] {len(requests):,} booking requests sampled")
    fleet = demand.generate_fleet(g.n_vehicles, zones, hubs, start, g.n_days, rng)
    log(f"[5/6] {len(fleet.vehicles)} vehicles, {len(fleet.drivers)} drivers, {len(fleet.shifts):,} shifts")
    ctx = SimContext(
        zones=zones, dist_km=dist, intra_km=intra,
        cong=demand.congestion_array(traffic, list(zones.zone_id)),
        rain_hourly=weather.rain_mm.values, temp_hourly=weather.temperature_c.values,
        hubs=hubs, start=start,
        demand_counts=np.zeros((g.n_days * demand.SLOTS_PER_DAY, n)),
        events=events, matrix_source=matrix.source.iloc[0], config=cfg)
    return dict(ctx=ctx, zones=zones, hubs=hubs, matrix=matrix, weather=weather, events=events,
                traffic=traffic, lam=lam, requests=requests, fleet=fleet, start=start)


def generate_dataset(out_dir: Path, cfg: AppConfig | None = None, use_osrm: bool = True, log=print) -> dict:
    cfg = cfg or get_config()
    g = cfg.generator
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    w = build_world(cfg, use_osrm, log)
    ctx, fleet, start = w["ctx"], w["fleet"], w["start"]
    sim = FleetSimulator(ctx, fleet.vehicles, fleet.shifts, w["requests"], 0, g.n_days * 1440,
                         strategy=None, seed=g.seed + 1, record_history=True,
                         location_ping_min=g.location_ping_minutes, telemetry_min=g.telemetry_minutes)
    log(f"[6/6] simulating {g.n_days} days of operations (no repositioning = status quo)...")
    for d in range(g.n_days):
        sim.run(until=(d + 1) * 1440)
        if (d + 1) % 7 == 0 or d == g.n_days - 1:
            log(f"      day {d + 1}/{g.n_days} done ({time.time() - t0:.0f}s)")

    # ------------------------------------------------------------ write files
    zones = w["zones"]
    zones_out = zones.drop(columns=["polygon"]).copy()
    zones_out["has_charging_hub"] = zones_out.has_charging_hub.astype(bool)
    zones_out.to_csv(out_dir / "zones.csv", index=False)
    (out_dir / "zones.geojson").write_text(json.dumps(chennai.zones_geojson(zones)))
    w["matrix"].to_csv(out_dir / "zone_travel_matrix.csv", index=False)
    pd.DataFrame([{"hub_id": h.hub_id, "zone_id": h.zone_id, "lat": h.lat, "lon": h.lon,
                   "n_chargers": h.n_chargers, "charger_power_kw": cfg.battery.charger_power_kw}
                  for h in w["hubs"]]).to_csv(out_dir / "charging_hubs.csv", index=False)

    fleet.vehicles.to_csv(out_dir / "vehicles.csv", index=False)
    fleet.drivers.to_csv(out_dir / "drivers.csv", index=False)

    b = sim.bookings_frame()
    b = b.drop(columns=["pickup_zone_idx", "drop_zone_idx", "request_minute"])
    sched = b[b.booking_type == "scheduled"].copy()
    b.to_csv(out_dir / "bookings.csv", index=False)

    sr = pd.DataFrame(sim.sched_records, columns=["k", "commit_minute", "v", "commit_status"])
    sched_out = pd.DataFrame({
        "scheduled_id": [f"SC{i + 1:05d}" for i in range(len(sched))],
        "booking_id": sched.booking_id.values,
        "created_ts": sched.request_ts - pd.to_timedelta(sched.scheduled_lead_min, unit="m"),
        "scheduled_pickup_ts": sched.request_ts.values,
        "pickup_zone_id": sched.pickup_zone_id.values, "drop_zone_id": sched.drop_zone_id.values,
        "assigned_vehicle_id": sched.vehicle_id.values, "assigned_driver_id": sched.driver_id.values,
        "final_status": sched.status.values,
    })
    sched_out.to_csv(out_dir / "scheduled_bookings.csv", index=False)

    pd.DataFrame(sim.location_pings, columns=["timestamp", "vehicle_id", "lat", "lon", "zone_id", "status", "soc_pct"]
                 ).to_csv(out_dir / "vehicle_locations.csv", index=False)
    pd.DataFrame(sim.telemetry, columns=["timestamp", "vehicle_id", "soc_pct", "soh_pct", "battery_temp_c",
                                         "pack_voltage_v", "odometer_km", "energy_used_cum_kwh", "status"]
                 ).to_csv(out_dir / "battery_telemetry.csv", index=False)
    cs = pd.DataFrame(sim.charging_sessions, columns=["vehicle_id", "hub_id", "zone_id", "start_minute", "end_minute",
                                                      "start_soc_pct", "end_soc_pct", "energy_added_kwh", "session_type"])
    cs.insert(0, "session_id", [f"CH{i + 1:06d}" for i in range(len(cs))])
    cs["start_ts"] = start + pd.to_timedelta(cs.start_minute, unit="m")
    cs["end_ts"] = start + pd.to_timedelta(cs.end_minute, unit="m")
    cs = cs.drop(columns=["start_minute", "end_minute"])
    cs.to_csv(out_dir / "charging_sessions.csv", index=False)

    sh = fleet.shifts.copy()
    acts = sim.shift_actual
    sh["planned_start_ts"] = start + pd.to_timedelta(sh.start_minute, unit="m")
    sh["planned_end_ts"] = start + pd.to_timedelta(sh.end_minute, unit="m")
    sh["break_start_ts"] = start + pd.to_timedelta(sh.break_start_minute, unit="m")
    sh["break_end_ts"] = start + pd.to_timedelta(sh.break_end_minute, unit="m")
    # map simulator shift rows back to the full shift table
    row_map = dict(zip(sim.shifts.shift_id, sim.shifts.index))
    def actual(sid, key):
        r = row_map.get(sid)
        a = acts.get(r) if r is not None else None
        return None if a is None else a.get(key)
    sh["actual_start_ts"] = [start + pd.Timedelta(minutes=x) if x is not None else pd.NaT
                             for x in (actual(s, "actual_start") for s in sh.shift_id)]
    sh["actual_end_ts"] = [start + pd.Timedelta(minutes=x) if x is not None else pd.NaT
                           for x in (actual(s, "actual_end") for s in sh.shift_id)]
    sh["trips_completed"] = [actual(s, "trips") or 0 for s in sh.shift_id]
    sh = sh[["shift_id", "driver_id", "vehicle_id", "date", "planned_start_ts", "planned_end_ts",
             "break_start_ts", "break_end_ts", "actual_start_ts", "actual_end_ts", "trips_completed"]]
    sh.to_csv(out_dir / "driver_shifts.csv", index=False)

    w["traffic"].to_csv(out_dir / "traffic_conditions.csv", index=False)
    w["weather"].to_csv(out_dir / "weather_conditions.csv", index=False)
    w["events"].to_csv(out_dir / "special_events.csv", index=False)

    legs = pd.DataFrame(sim.legs, columns=["leg_id", "vehicle_id", "leg_type", "start_minute", "from_zone_id",
                                           "to_zone_id", "distance_km", "duration_min", "avg_speed_kmph",
                                           "congestion_index", "passengers", "load_kg", "start_soc_pct", "soh",
                                           "battery_capacity_kwh", "ambient_temp_c", "rain_mm", "energy_kwh"])
    legs.insert(4, "start_ts", start + pd.to_timedelta(legs.start_minute, unit="m"))
    legs = legs.drop(columns=["start_minute"])
    legs["leg_id"] = [f"LG{i:07d}" for i in legs.leg_id]
    legs.to_csv(out_dir / "trip_energy_log.csv", index=False)

    # Hidden ground truth: the expected demand (Poisson intensity) per 15 min x zone.
    # NEVER used as a model feature. Used only to (a) show the irreducible noise floor of
    # forecasting in notebook 02 and (b) draw fresh demand days for the experiments.
    hidden = out_dir / "hidden_ground_truth"
    hidden.mkdir(exist_ok=True)
    np.save(hidden / "expected_demand_lambda.npy", w["lam"])
    (hidden / "README.txt").write_text(
        "expected_demand_lambda.npy: array [n_slots (15 min), n_zones] of the EXPECTED number of booking "
        "requests the generator used before random (Poisson) sampling. Evaluation/experiments only - "
        "never use it as a model input.\n")

    metrics = sim.metrics()
    manifest = {
        "data_label": DATA_LABEL,
        "dataset_version": DATASET_VERSION,
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "seed": g.seed, "start_date": g.start_date, "n_days": g.n_days,
        "n_vehicles": g.n_vehicles, "travel_matrix_source": w["matrix"].source.iloc[0],
        "history_strategy": "A - no repositioning (status quo)",
        "rows": {p.name: sum(1 for _ in open(p)) - 1 for p in sorted(out_dir.glob("*.csv"))},
        "history_kpis": metrics,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (out_dir / "_SYNTHETIC_DATA_NOTICE.txt").write_text(
        f"{DATA_LABEL}\n\nEvery file in this folder was produced by generate_synthetic_data.py "
        "with a fixed random seed. Zone centres use real Chennai neighbourhood locations and "
        "zone-to-zone road distances come from OpenStreetMap via OSRM, but all bookings, vehicles, "
        "drivers, battery readings and events are invented. They do not describe NURA Electric "
        "Mobility's real fleet, customers or performance.\n")
    log(f"Done in {time.time() - t0:.0f}s. KPIs of the status-quo history: {metrics}")
    return manifest
