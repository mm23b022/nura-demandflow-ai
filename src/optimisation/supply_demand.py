"""
Component D - supply-demand imbalance (transparent, deterministic).

For each zone and a look-ahead window H (default 30 min):

  effective_supply = idle autos that can really take a booking (battery + shift OK)
                   + autos that will FREE UP in the zone during H, weighted by how much
                     of the window is left when they arrive:  (H - minutes_to_free) / H
  (autos on break, charging, low on battery, ending their shift, or reserved for a
   scheduled booking count as 0)

  service_capacity = effective_supply x trips_per_auto
                     trips_per_auto = first trip (up to 1.0) + extra trips x 0.45
                     (after a trip, an auto stays in the same zone only ~45 % of the time)

  demand_gap = forecast_demand - service_capacity
     > 0  -> expected shortage (requests likely to go unserved or wait long)
     < 0  -> surplus autos

No ML is forced here: the ML forecast feeds in, the rest is explicit arithmetic
that an operations manager can check by hand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation.engine import (BREAK, CHARGE_QUEUE, CHARGING, IDLE, ON_TRIP, REPOSITIONING,
                                   TO_CHARGER, TO_PICKUP)


def effective_supply(sim, t: int, horizon: int = 30) -> pd.DataFrame:
    cfg = sim.cfg
    n_z = sim.ctx.n_z
    reserve = cfg.battery.min_reserve_pct / 100.0
    usable_soc_min = reserve + 0.10                          # need ~10 % for a typical trip + pickup
    shift_ok = (sim.shift_end - t) >= min(horizon, 20)
    free_commit = (sim.commit_time - t) > horizon            # not reserved for a scheduled pickup in H

    cols = {k: np.zeros(n_z) for k in ["idle_available", "idle_low_battery", "idle_other",
                                       "arriving_from_trips", "arriving_repositioning", "unavailable"]}
    eff = np.zeros(n_z)
    for v in range(sim.n):
        st = sim.status[v]
        if st == IDLE:
            z = sim.zone[v]
            if sim.pending_recs.get(v) is not None:
                # still idle; counted where it is now (the optimiser accounts for pending moves separately)
                pass
            if sim.soc[v] < usable_soc_min:
                cols["idle_low_battery"][z] += 1
            elif not shift_ok[v] or not free_commit[v] or sim.end_pending[v]:
                cols["idle_other"][z] += 1
            else:
                cols["idle_available"][z] += 1
                eff[z] += 1.0
        elif st in (ON_TRIP, TO_PICKUP, REPOSITIONING):
            # minutes until this auto becomes free and in which zone
            if st == TO_PICKUP and sim.booking[v] >= 0:
                b = sim.booking[v]
                z = sim.r_dz[b]
                _, trip_min, _, _ = sim.ctx.travel(t, sim.r_pz[b], z)
                free_in = sim.remaining[v] + float(trip_min)
            else:
                z = sim.dest[v]
                free_in = sim.remaining[v]
            if free_in < horizon and shift_ok[v] and free_commit[v] and not sim.end_pending[v] \
                    and sim.soc[v] >= usable_soc_min + 0.03:
                w = (horizon - free_in) / horizon
                eff[z] += w
                key = "arriving_repositioning" if st == REPOSITIONING else "arriving_from_trips"
                cols[key][z] += w
        elif st in (BREAK, CHARGING, CHARGE_QUEUE, TO_CHARGER):
            cols["unavailable"][sim.zone[v] if st != TO_CHARGER else sim.dest[v]] += 1
    df = pd.DataFrame(cols)
    df.insert(0, "zone_id", sim.ctx.zone_ids)
    df["effective_supply"] = eff.round(3)
    return df


def imbalance_table(sim, t: int, forecast: pd.DataFrame, horizon: int = 30,
                    recent_window_min: int = 15) -> pd.DataFrame:
    """Join forecast with effective supply and compute shortage / surplus per zone."""
    sd = effective_supply(sim, t, horizon)
    col = f"pred_{horizon}"
    fc = forecast.set_index("zone_id")
    sd["forecast_demand"] = fc.loc[sd.zone_id, col].values.round(3)
    if f"p90_{horizon}" in fc.columns:
        sd["forecast_p10"] = fc.loc[sd.zone_id, f"p10_{horizon}"].values.round(3)
        sd["forecast_p90"] = fc.loc[sd.zone_id, f"p90_{horizon}"].values.round(3)
    cycle = getattr(sim.ctx, "zone_cycle_min", np.full(sim.ctx.n_z, 25.0))
    r = horizon / cycle
    sd["trips_per_auto"] = (np.minimum(1.0, r) + np.clip(r - 1.0, 0, None) * 0.45).round(3)
    sd["service_capacity"] = (sd.effective_supply * sd.trips_per_auto).round(3)
    sd["demand_gap"] = (sd.forecast_demand - sd.service_capacity).round(3)
    sd["expected_shortage"] = sd.demand_gap.clip(lower=0).round(3)
    # surplus measured in AUTOS that could leave without creating a shortage
    sd["surplus_autos"] = (sd.effective_supply - sd.forecast_demand / sd.trips_per_auto).clip(lower=0).round(3)
    # current (reactive) view: requests in the last 15 minutes vs idle autos now
    s_now = t // 15
    recent = sim.demand_counts[max(s_now - recent_window_min // 15, 0):s_now].sum(axis=0) + \
        sim.demand_counts[s_now] if s_now < sim.demand_counts.shape[0] else 0
    sd["recent_requests_15m"] = np.asarray(recent).round(0)
    # typical pickup time if a request appears: driving time from the nearest zone with an idle auto
    idle_z = np.nonzero(sd.idle_available.values > 0)[0]
    eta = np.full(sim.ctx.n_z, np.nan)
    if len(idle_z):
        for z in range(sim.ctx.n_z):
            _, m, _, _ = sim.ctx.travel(t, idle_z, np.full(len(idle_z), z))
            eta[z] = float(np.min(m))
    sd["expected_pickup_eta_min"] = np.round(eta, 1)
    sd["status"] = np.where(sd.demand_gap > 0.75, "shortage", np.where(sd.surplus_autos >= 1.0, "surplus", "balanced"))
    sd.insert(1, "zone_name", sim.ctx.zones.zone_name.values)
    return sd
