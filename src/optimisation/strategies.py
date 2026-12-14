"""
The three dispatch strategies compared in the experiments.

A  NoRepositioning      drivers wait where their last trip ended (today's status quo)
B  ReactiveHeuristic    send idle drivers to zones with the biggest CURRENT shortage
                        (requests in the last 15 min minus idle autos), greedy, nearest-first,
                        simple battery rule (SOC >= 30 %), no forecast, no energy model
C  DemandFlowAI         ML forecast (next 30 min) + effective supply + EV-aware OR-Tools optimiser

All strategies share the same simulator, demand stream, dispatcher, driver
acceptance draws and battery rules for bookings, so differences come only from
the repositioning logic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.optimisation.repositioning import (candidate_moves, eligible_drivers, optimise,
                                            to_recommendations)
from src.optimisation.supply_demand import imbalance_table
from src.simulation.engine import IDLE


class NoRepositioning:
    name = "A_no_repositioning"
    label = "A - No repositioning"

    def decide(self, sim, t):
        return []


def recent_requests(sim, t, window=15) -> np.ndarray:
    """On-demand requests that arrived in (t-window, t] per zone."""
    lo = np.searchsorted(sim.r_minute, t - window, side="right")
    hi = np.searchsorted(sim.r_minute, t, side="right")
    m = ~sim.r_sched[lo:hi]
    return np.bincount(sim.r_pz[lo:hi][m], minlength=sim.ctx.n_z).astype(float)


class ReactiveHeuristic:
    name = "B_reactive_heuristic"
    label = "B - Reactive shortage heuristic"

    def __init__(self, min_soc_pct=30.0):
        self.min_soc_pct = min_soc_pct

    def decide(self, sim, t):
        oc = sim.cfg.optimisation
        recent = recent_requests(sim, t)
        idle_now = np.bincount(sim.zone[sim.status == IDLE], minlength=sim.ctx.n_z).astype(float)
        shortage = recent - idle_now
        surplus = idle_now - recent
        if shortage.max() < 1:
            return []
        cand = [v for v in range(sim.n) if sim.status[v] == IDLE and t - sim.idle_since[v] >= oc.min_idle_min_before_move
                and sim.shift_end[v] - t >= oc.min_shift_left_min and sim.soc[v] * 100 >= self.min_soc_pct
                and sim.commit_time[v] - t > 75 and v not in sim.pending_recs and surplus[sim.zone[v]] >= 1]
        cand.sort(key=lambda v: sim.idle_since[v])          # longest-idle first
        recs = []
        for v in cand:
            z = sim.zone[v]
            if surplus[z] < 1:
                continue
            order = np.argsort(-shortage)
            for dz in order:
                if shortage[dz] < 1:
                    break
                if dz == z:
                    continue
                km, eta, _, _ = sim.ctx.travel(t, z, dz)
                if km > oc.max_reposition_km or eta > oc.max_reposition_eta_min:
                    continue
                recs.append({"vehicle_idx": v, "action": "move_to_high_demand", "dest_zone_idx": int(dz),
                             "from_zone_idx": int(z), "dest_zone_id": sim.ctx.zone_ids[dz],
                             "from_zone_id": sim.ctx.zone_ids[z], "distance_km": round(float(km), 2),
                             "travel_time_min": round(float(eta), 1),
                             "reason": f"{int(recent[dz])} requests in last 15 min vs {int(idle_now[dz])} idle autos",
                             "method": "reactive greedy"})
                shortage[dz] -= 1
                surplus[z] -= 1
                break
        return recs


class DemandFlowAI:
    name = "C_demandflow_ai"
    label = "C - NURA DemandFlow AI"

    def __init__(self, forecaster, energy, horizon: int | None = None, use_solver: bool = True,
                 use_forecast: bool = True):
        self.forecaster = forecaster
        self.energy = energy
        self.horizon = horizon
        self.use_solver = use_solver
        self.use_forecast = use_forecast
        self._fc_cache: dict[int, pd.DataFrame] = {}
        self.last: dict = {}
        if not use_forecast:
            self.name, self.label = "C0_optimiser_no_forecast", "C0 - Optimiser without ML forecast (ablation)"

    def forecast(self, sim, t) -> pd.DataFrame:
        slot = t // 15
        if self.use_forecast:
            if slot not in self._fc_cache:
                self._fc_cache = {slot: self.forecaster.predict_at(sim.demand_counts, slot, sim.ctx)}
            return self._fc_cache[slot]
        # ablation: assume the next window looks like the last 15 minutes
        r = recent_requests(sim, t)
        return pd.DataFrame({"zone_id": sim.ctx.zone_ids, "pred_15": r, "pred_30": r * 2, "pred_60": r * 4})

    def decide(self, sim, t, only_vehicles=None):
        oc, bc = sim.cfg.optimisation, sim.cfg.battery
        H = self.horizon or oc.horizon_min
        fc = self.forecast(sim, t)
        imb = imbalance_table(sim, t, fc, H)
        drivers = eligible_drivers(sim, t, oc, bc, only_vehicles)
        elig = drivers[drivers.eligible] if not drivers.empty else drivers
        cm = candidate_moves(sim, t, elig, imb, self.energy, oc, H)
        res = optimise(sim, t, imb, cm, oc, H, self.use_solver)
        recs = to_recommendations(sim, t, res, imb, H)
        # proactive top-up charging for low-battery drivers in quiet zones
        if not drivers.empty:
            for d in drivers.itertuples():
                if d.exclusion_reason == "battery too low to reposition" and imb.status.iloc[d.zone_idx] != "shortage":
                    recs.append({"vehicle_idx": int(d.vehicle_idx), "action": "charge", "dest_zone_idx": -1,
                                 "from_zone_idx": int(d.zone_idx), "from_zone_id": d.zone_id,
                                 "dest_zone_id": None, "dest_zone_name": "Nearest charging hub",
                                 "soc_now_pct": float(d.soc_pct),
                                 "reason": f"Battery {d.soc_pct:.0f}% and {imb.zone_name.iloc[d.zone_idx]} is not short of autos: "
                                           f"top up now so the auto is ready for the next peak.",
                                 "method": "rule"})
        self.last = {"t": t, "forecast": fc, "imbalance": imb, "drivers": drivers, "candidates": cm, "result": res}
        return recs


def make_strategy(name: str, forecaster=None, energy=None, baseline_forecaster=None):
    name = name.upper()
    if name == "CH":
        s = DemandFlowAI(baseline_forecaster, energy)
        s.name, s.label = "CH_optimiser_hist_avg_forecast", "CH - Optimiser with historical-average forecast (ablation)"
        return s
    if name.startswith("A"):
        return NoRepositioning()
    if name.startswith("B"):
        return ReactiveHeuristic()
    if name.startswith("C0"):
        return DemandFlowAI(forecaster, energy, use_forecast=False)
    if name.startswith("C"):
        return DemandFlowAI(forecaster, energy)
    raise ValueError(name)
