"""
Component E - centralised driver repositioning optimiser (Google OR-Tools).

Decision: for every ELIGIBLE idle driver d and candidate zone z, x[d,z] = 1 if d is
recommended to move to z. Not moving ("stay") is the default.

Objective (minimise, weights configurable in OptimisationConfig):
    w_unserved  * expected unserved requests summed over ALL zones (after the moves)
  + sum over moves of ( w_distance * km + w_energy * kWh + w_eta * minutes + w_move )
  + w_overflow * autos sent above a destination's need

Expected unserved in zone z is linearised as  u_z >= D_z - k_z * S'_z,  u_z >= 0, where
    D_z  forecast requests in the window, k_z trips per auto, and
    S'_z = S_z - (autos leaving z) + sum_d x[d,z] * (H - eta_dz)/H
(an auto that arrives late in the window only helps for the part that is left).

Hard constraints:
  - each driver gets at most one destination
  - only eligible drivers (idle, no passenger, battery OK, enough shift left,
    no scheduled pickup soon, idle >= 3 min) are considered
  - every move must keep predicted battery (+15 % margin) above the reserve
  - move distance <= max_reposition_km and ETA <= max_reposition_eta_min
  - autos leaving a zone <= floor(surplus of that zone)  (never strip a zone)
  - autos sent to a zone <= ceil(its shortage / k_z) + 1   (no herding)
If the solver fails or times out, a greedy heuristic with the same rules is used.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from src.simulation.engine import IDLE

try:
    from ortools.linear_solver import pywraplp
    HAS_ORTOOLS = True
except Exception:  # pragma: no cover
    HAS_ORTOOLS = False


def eligible_drivers(sim, t: int, oc, battery_cfg, only_vehicles=None) -> pd.DataFrame:
    """Idle drivers who may receive a repositioning recommendation, with the reason others are excluded."""
    rows = []
    reserve = battery_cfg.min_reserve_pct
    for v in range(sim.n):
        if sim.status[v] != IDLE:
            continue
        if only_vehicles is not None and v not in only_vehicles:
            continue
        reasons = []
        idle_min = t - sim.idle_since[v]
        if idle_min < oc.min_idle_min_before_move:
            reasons.append("just became idle")
        if sim.shift_end[v] - t < oc.min_shift_left_min:
            reasons.append("shift ending soon")
        if sim.commit_time[v] - t < 75:
            reasons.append("scheduled booking soon")
        if sim.end_pending[v]:
            reasons.append("ending shift")
        if sim.soc[v] * 100 < battery_cfg.charge_trigger_pct:
            reasons.append("needs charging")
        elif sim.soc[v] * 100 < reserve + 12:
            reasons.append("battery too low to reposition")
        if v in sim.pending_recs:
            reasons.append("already has a pending recommendation")
        rows.append({"vehicle_idx": v, "vehicle_id": sim.vehicle_ids[v], "driver_id": sim.driver_ids[v],
                     "zone_idx": int(sim.zone[v]), "zone_id": sim.ctx.zone_ids[sim.zone[v]],
                     "soc_pct": round(sim.soc[v] * 100, 1), "soh": sim.soh[v], "capacity_kwh": sim.cap[v],
                     "idle_min": round(idle_min, 1), "shift_left_min": round(sim.shift_end[v] - t, 0),
                     "eligible": not reasons, "exclusion_reason": "; ".join(reasons)})
    return pd.DataFrame(rows)


def candidate_moves(sim, t, drivers: pd.DataFrame, imb: pd.DataFrame, energy, oc, horizon) -> pd.DataFrame:
    """All feasible (driver, destination) pairs with distance, time and predicted energy."""
    if drivers.empty:
        return pd.DataFrame()
    dest = np.nonzero(imb.demand_gap.values > 0.25)[0]
    rows = []
    for d in drivers.itertuples():
        for z in dest:
            if z == d.zone_idx:
                continue
            km, eta, c, _ = sim.ctx.travel(t, d.zone_idx, z)
            km, eta, c = float(km), float(eta), float(c)
            if km > oc.max_reposition_km or eta > oc.max_reposition_eta_min or eta >= horizon:
                continue
            rows.append((d.vehicle_idx, d.vehicle_id, d.driver_id, d.zone_idx, z, km, eta, c, d.soc_pct, d.soh,
                         d.capacity_kwh))
    if not rows:
        return pd.DataFrame()
    cm = pd.DataFrame(rows, columns=["vehicle_idx", "vehicle_id", "driver_id", "from_idx", "to_idx", "km", "eta_min",
                                     "congestion", "soc_pct", "soh", "capacity_kwh"])
    X = energy.build_features(cm.vehicle_id.values, cm.km.values, cm.congestion.values, cm.soc_pct.values,
                              cm.soh.values, cm.capacity_kwh.values, sim.ctx.temp(t), sim.ctx.rain(t))
    ass = energy.assess(X, sim.cfg.battery)
    cm = pd.concat([cm, ass], axis=1)
    cm["arrival_weight"] = ((horizon - cm.eta_min) / horizon).clip(lower=0)
    return cm[cm.is_safe].reset_index(drop=True)


def optimise(sim, t, imb: pd.DataFrame, cm: pd.DataFrame, oc, horizon: int, use_solver: bool = True) -> dict:
    """Solve the assignment. Returns dict(assignments DataFrame, method, status, objective, solve_ms)."""
    n_z = len(imb)
    D = imb.forecast_demand.values
    k = imb.trips_per_auto.values
    S = imb.effective_supply.values
    max_out = np.floor(imb.surplus_autos.values + 1e-6).astype(int)
    max_in = np.ceil(imb.expected_shortage.values / np.maximum(k, 1e-6) * oc.max_share_of_shortage).astype(int) + 1
    if cm.empty:
        return {"assignments": cm, "method": "none", "status": "no feasible moves", "objective": 0.0, "solve_ms": 0}
    cm = cm[max_out[cm.from_idx.values] > 0].reset_index(drop=True)
    if cm.empty:
        return {"assignments": cm, "method": "none", "status": "no zone has spare autos", "objective": 0.0, "solve_ms": 0}
    move_cost = (oc.w_distance * cm.km + oc.w_energy * cm.energy_kwh + oc.w_eta * cm.eta_min + oc.w_move).values
    t0 = time.time()
    if use_solver and HAS_ORTOOLS:
        res = _solve_mip(cm, D, k, S, max_out, max_in, move_cost, oc)
        if res is not None:
            sel, obj, status = res
            out = cm.iloc[sel].copy()
            return {"assignments": out, "method": "OR-Tools MIP (SCIP)", "status": status,
                    "objective": obj, "solve_ms": round((time.time() - t0) * 1000, 1)}
    sel = greedy_heuristic(cm, D, k, S, max_out, max_in, move_cost, oc)
    return {"assignments": cm.iloc[sel].copy(), "method": "greedy fallback heuristic", "status": "heuristic",
            "objective": None, "solve_ms": round((time.time() - t0) * 1000, 1)}


def _solve_mip(cm, D, k, S, max_out, max_in, move_cost, oc):
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        return None
    solver.SetTimeLimit(int(oc.solver_time_limit_s * 1000))
    n_z = len(D)
    x = [solver.BoolVar(f"x{i}") for i in range(len(cm))]
    u = [solver.NumVar(0, solver.infinity(), f"u{z}") for z in range(n_z)]
    o = [solver.NumVar(0, solver.infinity(), f"o{z}") for z in range(n_z)]
    by_vehicle, into, out_of = {}, {z: [] for z in range(n_z)}, {z: [] for z in range(n_z)}
    for i, r in enumerate(cm.itertuples()):
        by_vehicle.setdefault(r.vehicle_idx, []).append(i)
        into[r.to_idx].append(i)
        out_of[r.from_idx].append(i)
    for idxs in by_vehicle.values():                       # one destination per driver
        solver.Add(sum(x[i] for i in idxs) <= 1)
    w = cm.arrival_weight.values
    for z in range(n_z):
        if out_of[z]:                                      # never strip a zone below its own need
            solver.Add(sum(x[i] for i in out_of[z]) <= int(max_out[z]))
        if into[z]:                                        # avoid sending too many to one place
            solver.Add(sum(x[i] for i in into[z]) <= int(max_in[z]))
        supply = S[z] - sum(x[i] for i in out_of[z]) + sum(w[i] * x[i] for i in into[z])
        solver.Add(u[z] >= D[z] - k[z] * supply)            # expected unserved after moves
        need = max(D[z] / max(k[z], 1e-6) - S[z], 0)
        if into[z]:
            solver.Add(o[z] >= sum(w[i] * x[i] for i in into[z]) - need)
    obj = oc.w_unserved * sum(u) + sum(move_cost[i] * x[i] for i in range(len(cm))) + oc.w_overflow * sum(o)
    solver.Minimize(obj)
    st = solver.Solve()
    if st not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return None
    sel = [i for i in range(len(cm)) if x[i].solution_value() > 0.5]
    return sel, round(solver.Objective().Value(), 3), "optimal" if st == pywraplp.Solver.OPTIMAL else "feasible (time limit)"


def greedy_heuristic(cm, D, k, S, max_out, max_in, move_cost, oc):
    """Fallback: repeatedly take the move with the biggest net benefit until none is positive."""
    S = S.astype(float).copy()
    out_left, in_left = max_out.copy(), max_in.copy()
    used, sel = set(), []
    benefit_unserved = lambda z, s: oc.w_unserved * max(D[z] - k[z] * s, 0)
    while True:
        best, best_gain = None, 0.0
        for i, r in enumerate(cm.itertuples()):
            if i in sel or r.vehicle_idx in used or out_left[r.from_idx] <= 0 or in_left[r.to_idx] <= 0:
                continue
            gain = (benefit_unserved(r.to_idx, S[r.to_idx]) - benefit_unserved(r.to_idx, S[r.to_idx] + r.arrival_weight)
                    + benefit_unserved(r.from_idx, S[r.from_idx]) - benefit_unserved(r.from_idx, S[r.from_idx] - 1)
                    - move_cost[i])
            if gain > best_gain:
                best, best_gain = i, gain
        if best is None:
            break
        r = cm.iloc[best]
        sel.append(best); used.add(r.vehicle_idx)
        out_left[r.from_idx] -= 1; in_left[r.to_idx] -= 1
        S[r.to_idx] += r.arrival_weight; S[r.from_idx] -= 1
    return sel


def to_recommendations(sim, t, result: dict, imb: pd.DataFrame, horizon: int) -> list[dict]:
    """Turn solver output into driver-facing recommendation dicts (each with a reason)."""
    recs = []
    reserve = sim.cfg.battery.min_reserve_pct
    for r in result["assignments"].itertuples():
        dst = imb.iloc[r.to_idx]
        src = imb.iloc[r.from_idx]
        kind = "move_to_emerging_demand" if dst.recent_requests_15m < 0.8 * dst.forecast_demand * 15 / horizon \
            else "move_to_high_demand"
        reason = (f"{dst.zone_name}: {dst.forecast_demand:.1f} requests forecast in the next {horizon} min but only "
                  f"{dst.effective_supply:.1f} effective autos (expected shortage {dst.expected_shortage:.1f}). "
                  f"{src.zone_name} has {src.surplus_autos:.1f} spare autos. Move is {r.km:.1f} km / {r.eta_min:.0f} min, "
                  f"uses about {r.energy_kwh:.2f} kWh ({r.battery_pct_used:.1f}% battery) and leaves "
                  f"{r.remaining_soc_pct:.0f}% (reserve {reserve:.0f}%).")
        recs.append({
            "vehicle_idx": int(r.vehicle_idx), "action": kind,
            "from_zone_idx": int(r.from_idx), "from_zone_id": src.zone_id, "from_zone_name": src.zone_name,
            "dest_zone_idx": int(r.to_idx), "dest_zone_id": dst.zone_id, "dest_zone_name": dst.zone_name,
            "dest_lat": float(sim.ctx.zones.lat.values[r.to_idx]), "dest_lon": float(sim.ctx.zones.lon.values[r.to_idx]),
            "predicted_demand": float(dst.forecast_demand), "current_supply": float(dst.effective_supply),
            "expected_shortage": float(dst.expected_shortage), "distance_km": round(float(r.km), 2),
            "travel_time_min": round(float(r.eta_min), 1), "energy_kwh": float(r.energy_kwh),
            "battery_pct_used": float(r.battery_pct_used), "soc_now_pct": float(r.soc_pct),
            "soc_after_pct": float(r.remaining_soc_pct), "reason": reason,
            "method": result["method"], "horizon_min": horizon,
            "distance_source": sim.ctx.matrix_source,
        })
    return recs
