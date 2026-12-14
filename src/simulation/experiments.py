"""
Strategy comparison experiments (A vs B vs C).

Fairness rules
--------------
- Every strategy in one (scenario, seed) pair sees the SAME booking request stream,
  the same starting fleet, shifts, traffic and weather, and the same random draws for
  driver rejections, customer cancellations and recommendation acceptance.
- Scenario days are taken from the TEST period (the last 7 days), which the ML
  models never saw during training.
- For each seed, a fresh demand day is drawn from the generator's expected-demand
  intensity of that day (so results are not tied to one lucky random draw).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.data_generation.demand import sample_requests
from src.data_processing.loader import World
from src.optimisation.strategies import make_strategy
from src.simulation.engine import FleetSimulator

SLOTS_PER_DAY = 96


@dataclass
class Scenario:
    key: str
    label: str
    day: int                    # day index in the dataset
    demand_scale: float = 1.0
    fleet_scale: float = 1.0
    start_hour: int = 5
    end_hour: int = 24


def default_scenarios(world: World) -> dict[str, Scenario]:
    """Pick scenario days from the test period (last 7 days)."""
    first_test = world.n_days - 7
    days = list(range(first_test, world.n_days))
    dates = [world.start + pd.Timedelta(days=d) for d in days]
    weekdays = [d for d, dt in zip(days, dates) if dt.dayofweek < 5]
    weekends = [d for d, dt in zip(days, dates) if dt.dayofweek >= 5]
    rain = world.weather.rain_mm.values.reshape(world.n_days, 24)
    rainy = max(days, key=lambda d: rain[d, 6:22].sum())
    ev_days = sorted({int((e.start_ts - world.start).days) for e in world.events.itertuples()} & set(days))
    normal = weekdays[1] if len(weekdays) > 1 else days[0]
    sc = {
        "weekday_normal": Scenario("weekday_normal", "Normal weekday", normal),
        "weekend": Scenario("weekend", "Weekend day", weekends[0] if weekends else days[-1]),
        "rainy_day": Scenario("rainy_day", "Rainiest test day", rainy),
        "demand_surge": Scenario("demand_surge", "Weekday with +25% demand", normal, demand_scale=1.25),
        "small_fleet": Scenario("small_fleet", "Weekday with 150 autos", normal, fleet_scale=0.75),
    }
    if ev_days:
        sc["event_day"] = Scenario("event_day", "Special-event day", ev_days[0])
    return sc


def load_lambda(data_dir=DATA_DIR):
    p = data_dir / "hidden_ground_truth" / "expected_demand_lambda.npy"
    return np.load(p) if p.exists() else None


def scenario_requests(world: World, sc: Scenario, seed: int, lam: np.ndarray | None) -> pd.DataFrame:
    """Booking requests for one scenario day. Fresh draw from the expected demand if available."""
    if lam is None or seed == 0:
        r = world.requests
        r = r[(r.request_minute >= sc.day * 1440) & (r.request_minute < (sc.day + 1) * 1440)].copy()
        if sc.demand_scale > 1:
            rng = np.random.default_rng(seed + 999)
            extra = r.sample(frac=sc.demand_scale - 1, random_state=seed, replace=True).copy()
            extra["request_minute"] = (extra.request_minute + rng.integers(-7, 8, len(extra))).clip(
                sc.day * 1440, (sc.day + 1) * 1440 - 1)
            extra["booking_id"] = [f"SX{i:07d}" for i in range(len(extra))]
            r = pd.concat([r, extra])
        return r.sort_values("request_minute", kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(10_000 + 97 * seed + sc.day)
    lam_day = lam[sc.day * SLOTS_PER_DAY:(sc.day + 1) * SLOTS_PER_DAY] * sc.demand_scale
    ctx = world.ctx
    r = sample_requests(lam_day, world.start + pd.Timedelta(days=sc.day), world.zones, ctx.dist_km, ctx.intra_km,
                        rng, world.ctx.config.generator.scheduled_share, id_prefix=f"S{seed}_",
                        minute_offset=sc.day * 1440)
    r["request_ts"] = world.start + pd.to_timedelta(r.request_minute, unit="m")
    return r


def fleet_for(world: World, sc: Scenario, seed: int):
    v = world.vehicles
    if sc.fleet_scale < 1:
        keep = v.sample(frac=sc.fleet_scale, random_state=seed + 7).vehicle_id
        v = v[v.vehicle_id.isin(keep)]
    return v.reset_index(drop=True)


def run_one(world, sc: Scenario, strategy, seed: int, requests: pd.DataFrame, vehicles: pd.DataFrame,
            record=False) -> FleetSimulator:
    t0 = sc.day * 1440 + sc.start_hour * 60
    t1 = sc.day * 1440 + min(sc.end_hour, 24) * 60
    sim = FleetSimulator(world.ctx, vehicles, world.shifts, requests, t0, t1, strategy=strategy,
                         seed=1000 + seed, record_history=record)
    return sim.run()


def run_experiments(world: World, forecaster, energy, scenario_keys=None, strategies=("A", "B", "C"),
                    seeds=(1, 2, 3), log=print) -> pd.DataFrame:
    scs = default_scenarios(world)
    keys = scenario_keys or list(scs)
    lam = load_lambda()
    base_fc = None
    if "CH" in strategies:
        from src.forecasting.models import DemandForecaster
        base_fc = DemandForecaster.baseline(world)
    rows = []
    for key in keys:
        sc = scs[key]
        for seed in seeds:
            req = scenario_requests(world, sc, seed, lam)
            veh = fleet_for(world, sc, seed)
            for s in strategies:
                strat = make_strategy(s, forecaster, energy, base_fc)
                t = time.time()
                sim = run_one(world, sc, strat, seed, req, veh)
                m = sim.metrics()
                m.update({"scenario": key, "scenario_label": sc.label, "day": sc.day,
                          "date": str((world.start + pd.Timedelta(days=sc.day)).date()), "seed": seed,
                          "strategy": strat.name, "strategy_label": strat.label,
                          "fleet_size": len(veh), "runtime_s": round(time.time() - t, 1)})
                rows.append(m)
                log(f"{key:<15} seed={seed} {strat.name:<24} completion={m['completion_rate_pct']:5.1f}% "
                    f"unserved={m['unserved']:4d} wait={m['avg_wait_min']} repos={m['repositioning_moves']} "
                    f"({m['runtime_s']}s)")
    return pd.DataFrame(rows)


METRIC_INFO = {
    "unserved": ("Unserved requests", "lower"),
    "avg_wait_min": ("Average customer wait (min)", "lower"),
    "completion_rate_pct": ("Completed bookings (%)", "higher"),
    "fleet_utilisation_pct": ("Fleet utilisation (%)", "higher"),
    "avg_idle_min_per_driver_hour": ("Driver idle minutes per hour", "lower"),
    "empty_km": ("Empty km (pickup + reposition + charging)", "lower"),
    "reposition_km": ("Repositioning km", "lower"),
    "reposition_energy_kwh": ("Repositioning energy (kWh)", "lower"),
    "driver_earnings_per_hour_inr": ("Driver earnings per hour (INR)", "higher"),
    "battery_reserve_violations": ("Battery reserve violations", "lower"),
    "unnecessary_moves": ("Unnecessary repositioning moves", "lower"),
    "repositioning_moves": ("Repositioning moves", "-"),
}


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation per scenario x strategy."""
    cols = list(METRIC_INFO)
    g = results.groupby(["scenario", "strategy"])[cols]
    mean = g.mean().round(2)
    std = g.std().round(2)
    return mean.join(std, rsuffix="_sd")


def overall_table(results: pd.DataFrame) -> pd.DataFrame:
    """Average over all scenarios and seeds, one row per metric, one column per strategy."""
    t = results.groupby("strategy")[list(METRIC_INFO)].mean().T.round(2)
    t.insert(0, "metric", [METRIC_INFO[m][0] for m in t.index])
    t.insert(1, "better", [METRIC_INFO[m][1] for m in t.index])
    return t
