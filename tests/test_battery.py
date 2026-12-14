"""Battery consumption and reserve constraints."""
import numpy as np

from src.common.energy_physics import energy_wh_per_km, true_energy_kwh
from src.config import get_config


def test_physics_monotonic():
    base = energy_wh_per_km(20, 1.2, 70, 0.95, 30)
    assert energy_wh_per_km(20, 2.0, 70, 0.95, 30) > base        # congestion
    assert energy_wh_per_km(20, 1.2, 280, 0.95, 30) > base       # passengers
    assert energy_wh_per_km(20, 1.2, 70, 0.80, 30) > base        # older battery
    assert true_energy_kwh(10, 20, 1.2, 70, 0.95, 30) > true_energy_kwh(5, 20, 1.2, 70, 0.95, 30)
    assert 45 < base < 100


def test_energy_model_flags_unsafe_moves(models):
    _, energy = models
    X = energy.build_features(["NV001", "NV001"], [6.0, 6.0], 1.8, [60, 16], 0.95, 7.4)
    a = energy.assess(X)
    assert bool(a.is_safe.iloc[0]) and not bool(a.is_safe.iloc[1])
    assert (a.energy_kwh > 0).all() and (a.energy_kwh < 1.5).all()


def test_candidate_moves_respect_reserve(morning_sim, models):
    from src.optimisation.repositioning import candidate_moves, eligible_drivers
    from src.optimisation.supply_demand import imbalance_table
    fc, energy = models
    sim = morning_sim
    cfg = sim.cfg
    imb = imbalance_table(sim, sim.t, fc.predict_at(sim.demand_counts, sim.t // 15, sim.ctx), 60)
    d = eligible_drivers(sim, sim.t, cfg.optimisation, cfg.battery)
    cm = candidate_moves(sim, sim.t, d[d.eligible], imb, energy, cfg.optimisation, 60)
    assert len(cm) > 0
    margin = 1 + cfg.battery.energy_safety_margin
    assert (cm.soc_pct - cm.battery_pct_used * margin >= cfg.battery.min_reserve_pct - 1e-6).all()


def test_low_battery_drivers_never_eligible(morning_sim):
    from src.optimisation.repositioning import eligible_drivers
    sim = morning_sim
    cfg = sim.cfg
    saved = sim.soc.copy()
    try:
        idle = np.nonzero(sim.status == 1)[0][:3]
        sim.soc[idle] = 0.18
        d = eligible_drivers(sim, sim.t, cfg.optimisation, cfg.battery)
        assert not d[d.vehicle_idx.isin(idle)].eligible.any()
    finally:
        sim.soc[:] = saved


def test_history_reserve_violations_are_rare(world):
    m = world.manifest["history_kpis"]
    assert m["battery_reserve_violations"] <= 0.001 * m["requests"]


def test_charging_increases_soc(world):
    import pandas as pd
    from src.config import DATA_DIR
    ch = pd.read_csv(DATA_DIR / "charging_sessions.csv")
    opp = ch[ch.session_type == "opportunity"]
    if len(opp):
        assert (opp.end_soc_pct > opp.start_soc_pct).all()
    assert get_config().battery.min_reserve_pct > 0
