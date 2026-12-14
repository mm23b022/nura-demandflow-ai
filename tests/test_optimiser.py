"""Repositioning assignment constraints (OR-Tools and greedy fallback)."""
import numpy as np
import pytest

from src.optimisation.repositioning import candidate_moves, eligible_drivers, optimise, to_recommendations
from src.optimisation.supply_demand import effective_supply, imbalance_table
from src.simulation.engine import IDLE


@pytest.fixture(scope="module")
def setup(morning_sim, models):
    fc, energy = models
    sim = morning_sim
    oc, bc = sim.cfg.optimisation, sim.cfg.battery
    H = oc.horizon_min
    imb = imbalance_table(sim, sim.t, fc.predict_at(sim.demand_counts, sim.t // 15, sim.ctx), H)
    d = eligible_drivers(sim, sim.t, oc, bc)
    cm = candidate_moves(sim, sim.t, d[d.eligible], imb, energy, oc, H)
    return sim, imb, d, cm, oc, H


def _check(sim, imb, res, oc):
    a = res["assignments"]
    assert a.vehicle_idx.is_unique, "driver with two destinations"
    assert all(sim.status[v] == IDLE for v in a.vehicle_idx), "non-idle (e.g. passenger on board) driver moved"
    assert (a.km <= oc.max_reposition_km).all() and (a.eta_min <= oc.max_reposition_eta_min).all()
    assert a.is_safe.all()
    out = a.groupby("from_idx").size()
    for z, n in out.items():
        assert n <= np.floor(imb.surplus_autos.iloc[z] + 1e-6), "more drivers moved out than the zone's surplus"
    into = a.groupby("to_idx").size()
    for z, n in into.items():
        cap = np.ceil(imb.expected_shortage.iloc[z] / imb.trips_per_auto.iloc[z] * oc.max_share_of_shortage) + 1
        assert n <= cap, "too many drivers sent to one zone"
        assert imb.demand_gap.iloc[z] > 0, "driver sent to a zone without a predicted shortage"


def test_solver_respects_constraints(setup):
    sim, imb, d, cm, oc, H = setup
    res = optimise(sim, sim.t, imb, cm, oc, H, use_solver=True)
    assert res["method"].startswith("OR-Tools")
    assert len(res["assignments"]) > 0
    _check(sim, imb, res, oc)


def test_fallback_heuristic_respects_constraints(setup):
    sim, imb, d, cm, oc, H = setup
    res = optimise(sim, sim.t, imb, cm, oc, H, use_solver=False)
    assert res["method"] == "greedy fallback heuristic"
    _check(sim, imb, res, oc)


def test_not_everyone_goes_to_the_same_zone(setup):
    sim, imb, d, cm, oc, H = setup
    a = optimise(sim, sim.t, imb, cm, oc, H)["assignments"]
    if len(a) >= 4:
        assert a.to_idx.nunique() >= 2


def test_every_recommendation_has_a_reason(setup):
    sim, imb, d, cm, oc, H = setup
    res = optimise(sim, sim.t, imb, cm, oc, H)
    recs = to_recommendations(sim, sim.t, res, imb, H)
    assert recs and all(len(r["reason"]) > 40 and r["soc_after_pct"] >= sim.cfg.battery.min_reserve_pct for r in recs)
    for r in recs:
        for k in ("predicted_demand", "current_supply", "expected_shortage", "distance_km", "travel_time_min",
                  "energy_kwh", "soc_after_pct", "dest_zone_id"):
            assert r[k] is not None


def test_higher_unserved_weight_means_more_moves(setup):
    import copy
    sim, imb, d, cm, oc, H = setup
    lo, hi = copy.deepcopy(oc), copy.deepcopy(oc)
    lo.w_unserved, hi.w_unserved = 2, 120
    n_lo = len(optimise(sim, sim.t, imb, cm, lo, H)["assignments"])
    n_hi = len(optimise(sim, sim.t, imb, cm, hi, H)["assignments"])
    assert n_hi >= n_lo


def test_effective_supply_ignores_unavailable(morning_sim):
    sup = effective_supply(morning_sim, morning_sim.t, 60)
    assert (sup.effective_supply >= sup.idle_available - 1e-3).all()
    assert (sup.effective_supply <= sup.idle_available + sup.arriving_from_trips + sup.arriving_repositioning + 1e-3).all()


def test_scheduled_and_ineligible_drivers_excluded(morning_sim):
    d = eligible_drivers(morning_sim, morning_sim.t, morning_sim.cfg.optimisation, morning_sim.cfg.battery)
    bad = d[~d.eligible]
    assert (bad.exclusion_reason.str.len() > 0).all()
