"""Impossible-state checks: no double booking, valid states, shifts respected."""
import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.simulation.engine import IDLE, OFFLINE, ON_TRIP, TO_PICKUP, FleetSimulator


def test_no_vehicle_or_driver_has_overlapping_trips():
    b = pd.read_csv(DATA_DIR / "bookings.csv", parse_dates=["assigned_ts", "dropoff_ts"])
    c = b[b.status == "completed"].sort_values(["vehicle_id", "assigned_ts"])
    for key in ("vehicle_id", "driver_id"):
        g = c.sort_values([key, "assigned_ts"])
        nxt = g.groupby(key).assigned_ts.shift(-1)
        assert ((nxt.isna()) | (nxt >= g.dropoff_ts)).all(), f"overlapping trips for the same {key}"


def test_trips_only_inside_shifts():
    b = pd.read_csv(DATA_DIR / "bookings.csv", parse_dates=["assigned_ts"])
    sh = pd.read_csv(DATA_DIR / "driver_shifts.csv", parse_dates=["actual_start_ts", "actual_end_ts", "planned_end_ts"])
    c = b[b.status == "completed"].sample(2000, random_state=1)
    m = c.merge(sh, on="driver_id")
    ok = (m.assigned_ts >= m.actual_start_ts) & (m.assigned_ts <= m.planned_end_ts + pd.Timedelta(minutes=30))
    assert ok.groupby(m.booking_id).any().all()


def test_state_invariants_every_minute(world):
    from src.optimisation.strategies import ReactiveHeuristic
    from src.simulation.experiments import default_scenarios, load_lambda, scenario_requests
    sc = default_scenarios(world)["weekday_normal"]
    req = scenario_requests(world, sc, 2, load_lambda())
    sim = FleetSimulator(world.ctx, world.vehicles, world.shifts, req, sc.day * 1440 + 300, sc.day * 1440 + 660,
                         strategy=ReactiveHeuristic(), seed=5)
    while sim.t < sim.t1:
        sim.step()
        busy = np.isin(sim.status, (TO_PICKUP, ON_TRIP))
        assert (sim.booking[busy] >= 0).all(), "busy vehicle without a booking"
        assert (sim.booking[sim.status == IDLE] == -1).all(), "idle vehicle still holds a booking"
        assert (sim.booking[sim.status == OFFLINE] == -1).all()
        held = sim.booking[sim.booking >= 0]
        assert len(held) == len(set(held)), "one booking assigned to two vehicles"
        assert ((sim.soc >= 0) & (sim.soc <= 1.0 + 1e-9)).all()
    done = sim.r_status == "completed"
    assert (sim.r_drop_t[done] > sim.r_pickup_t[done]).all()
