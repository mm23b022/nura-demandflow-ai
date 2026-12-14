"""The three strategies are compared fairly and results are reproducible."""
import pytest

from src.optimisation.strategies import make_strategy
from src.simulation.experiments import default_scenarios, fleet_for, load_lambda, run_one, scenario_requests


@pytest.fixture(scope="module")
def short_scenario(world):
    sc = default_scenarios(world)["weekday_normal"]
    sc.start_hour, sc.end_hour = 6, 11
    return sc


def test_same_inputs_for_every_strategy(world, short_scenario):
    lam = load_lambda()
    r1 = scenario_requests(world, short_scenario, 1, lam)
    r2 = scenario_requests(world, short_scenario, 1, lam)
    assert r1.booking_id.tolist() == r2.booking_id.tolist()
    assert fleet_for(world, short_scenario, 1).vehicle_id.tolist() == fleet_for(world, short_scenario, 1).vehicle_id.tolist()


def test_strategies_run_on_identical_demand(world, models, short_scenario):
    fc, en = models
    req = scenario_requests(world, short_scenario, 1, load_lambda())
    veh = fleet_for(world, short_scenario, 1)
    out = {}
    for s in ("A", "B", "C"):
        sim = run_one(world, short_scenario, make_strategy(s, fc, en), 1, req, veh)
        out[s] = sim.metrics()
    assert out["A"]["requests"] == out["B"]["requests"] == out["C"]["requests"]
    assert out["A"]["repositioning_moves"] == 0
    assert out["C"]["repositioning_moves"] > 0


def test_simulation_is_deterministic(world, models, short_scenario):
    fc, en = models
    req = scenario_requests(world, short_scenario, 2, load_lambda())
    veh = fleet_for(world, short_scenario, 2)
    m1 = run_one(world, short_scenario, make_strategy("C", fc, en), 2, req, veh).metrics()
    m2 = run_one(world, short_scenario, make_strategy("C", fc, en), 2, req, veh).metrics()
    assert m1 == m2
