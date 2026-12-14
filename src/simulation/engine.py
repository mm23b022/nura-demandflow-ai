"""
Minute-by-minute fleet simulation engine.

The SAME engine is used for:
1. generating the synthetic history (Strategy A, no repositioning), so that
   bookings, GPS pings, battery telemetry and charging sessions are all
   consistent with each other, and
2. the strategy comparison experiments (A vs B vs C), and
3. the live simulation behind the dashboard.

Vehicle states
--------------
OFFLINE        driver not on shift
IDLE           available for bookings / repositioning
TO_PICKUP      driving empty to a customer
ON_TRIP        carrying a passenger (never redirected)
REPOSITIONING  driving empty to a recommended zone (not dispatchable while moving)
TO_CHARGER     driving to a charging hub
CHARGE_QUEUE   waiting for a free charger
CHARGING       charging
BREAK          driver break

Consistency rules enforced by the engine (and checked by tests):
- a vehicle holds at most one booking at a time
- energy is subtracted as a vehicle moves, added only while charging
- the dispatcher never assigns a trip that would push the battery under the reserve
  (actual consumption can still differ from the estimate -> "reserve violations" are counted)
- drivers only work inside their shifts and take a break
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.common.energy_physics import (DRIVER_KG, FREE_FLOW_SPEED_KMPH, PASSENGER_KG,
                                       nominal_energy_kwh, true_energy_kwh)
from src.config import AppConfig, get_config

OFFLINE, IDLE, TO_PICKUP, ON_TRIP, REPOSITIONING, TO_CHARGER, CHARGE_QUEUE, CHARGING, BREAK = range(9)
STATUS_NAMES = ["offline", "idle", "to_pickup", "on_trip", "repositioning", "to_charger",
                "charge_queue", "charging", "break"]
SLOT_MIN = 15


@dataclass
class SimContext:
    """Static world information shared by all simulation runs."""
    zones: pd.DataFrame                  # zones table (with polygon column)
    dist_km: np.ndarray                  # [n_z, n_z] road distance, diagonal = typical intra-zone km
    intra_km: np.ndarray                 # [n_z] typical trip length inside a zone
    cong: np.ndarray                     # [n_slots_total, n_z] congestion index per 15 min
    rain_hourly: np.ndarray              # [n_hours_total] mm/h
    temp_hourly: np.ndarray              # [n_hours_total] deg C
    hubs: list                           # charging hubs (ChargingHub)
    start: pd.Timestamp                  # timestamp of minute 0
    demand_counts: np.ndarray            # [n_slots_total, n_z] observed request counts (history)
    events: pd.DataFrame | None = None
    matrix_source: str = "osrm_road_network"
    config: AppConfig = field(default_factory=get_config)

    @property
    def zone_ids(self) -> list[str]:
        return list(self.zones.zone_id.values)

    @property
    def n_z(self) -> int:
        return len(self.zones)

    def congestion(self, t: int, zi) -> np.ndarray:
        s = min(int(t) // SLOT_MIN, self.cong.shape[0] - 1)
        return self.cong[s, zi]

    def travel(self, t, i, j):
        """Road km, minutes, mean congestion and speed between zone i and j at minute t (vectorised)."""
        i = np.asarray(i); j = np.asarray(j)
        km = np.where(i == j, 0.55 * self.intra_km[i], self.dist_km[i, j])
        c = (self.congestion(t, i) + self.congestion(t, j)) / 2.0
        speed = FREE_FLOW_SPEED_KMPH / c
        minutes = km / speed * 60.0 * self.config.dispatch.auto_speed_factor + 1.0
        return km, minutes, c, speed

    def temp(self, t):
        return float(self.temp_hourly[min(int(t) // 60, len(self.temp_hourly) - 1)])

    def rain(self, t):
        return float(self.rain_hourly[min(int(t) // 60, len(self.rain_hourly) - 1)])


class FleetSimulator:
    def __init__(self, ctx: SimContext, vehicles: pd.DataFrame, shifts: pd.DataFrame,
                 requests: pd.DataFrame, t_start: int, t_end: int, strategy=None,
                 seed: int = 7, record_history: bool = False, manual_mode: bool = False,
                 location_ping_min: int = 15, telemetry_min: int = 30):
        self.ctx = ctx
        self.cfg = ctx.config
        self.t0, self.t1, self.t = t_start, t_end, t_start
        self.strategy = strategy
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.record_history = record_history
        self.manual_mode = manual_mode
        self.location_ping_min, self.telemetry_min = location_ping_min, telemetry_min
        self.demand_counts = ctx.demand_counts.copy()   # sim writes its own requests here
        # history before t_start is kept (forecast lags); the simulated window starts empty
        self.demand_counts[t_start // SLOT_MIN:] = 0
        zid = {z: k for k, z in enumerate(ctx.zone_ids)}
        self.zone_index = zid

        # ---------------- vehicles ----------------
        v = vehicles.reset_index(drop=True)
        n = len(v)
        self.n = n
        self.vehicle_ids = v.vehicle_id.values
        self.driver_ids = v.assigned_driver_id.values
        self.cap = v.battery_capacity_kwh.values.astype(float)
        self.soh = v.soh_pct.values.astype(float) / 100.0
        self.usable = self.cap * self.soh
        self.vfactor = v.efficiency_factor_hidden.values.astype(float)
        self.home_zone = np.array([zid[z] for z in v.home_zone_id.values])
        self.status = np.full(n, OFFLINE)
        self.zone = self.home_zone.copy()
        self.dest = self.home_zone.copy()
        self.remaining = np.zeros(n)
        self.leg_total = np.zeros(n)
        self.leg_energy_rate = np.zeros(n)     # kWh per minute on the current leg
        self.leg_km_rate = np.zeros(n)
        self.soc = np.full(n, 0.95)
        self.idle_since = np.full(n, t_start, dtype=float)
        self.booking = np.full(n, -1)
        self.cancel_at = np.full(n, -1.0)       # minutes into pickup leg when the customer cancels
        self.end_pending = np.zeros(n, bool)
        self.lat = ctx.zones.lat.values[self.zone] + self.rng.normal(0, 0.004, n)
        self.lon = ctx.zones.lon.values[self.zone] + self.rng.normal(0, 0.004, n)
        self.from_lat, self.from_lon = self.lat.copy(), self.lon.copy()
        self.to_lat, self.to_lon = self.lat.copy(), self.lon.copy()
        self.odometer = v.odometer_start_km.values.astype(float).copy()
        self.energy_cum = np.zeros(n)
        self.charge_hub = np.full(n, -1)
        self.charge_start = np.zeros(n)
        self.charge_start_soc = np.zeros(n)
        self.below_reserve = np.zeros(n, bool)
        self.last_shift_end = np.full(n, t_start - 8 * 60.0)
        self.repos_arrival = np.full(n, -1.0)
        self.commit_req = np.full(n, -1)
        self.commit_time = np.full(n, np.inf)
        # shift state
        self.shift_end = np.full(n, -1.0)
        self.break_start = np.full(n, np.inf)
        self.break_len = np.zeros(n)
        self.break_until = np.zeros(n)
        self.break_taken = np.ones(n, bool)
        self.shift_row = np.full(n, -1)
        # counters
        self.min_on_shift = np.zeros(n); self.min_busy = np.zeros(n); self.min_idle = np.zeros(n)
        self.min_repos = np.zeros(n); self.min_charging = np.zeros(n)
        self.km_empty = np.zeros(n); self.km_paid = np.zeros(n); self.km_repos = np.zeros(n)
        self.kwh_repos = np.zeros(n); self.earnings = np.zeros(n)
        self.reserve_violations = 0
        self.unnecessary_moves = 0
        self.n_repositions = 0
        self.leg_type = np.array([""] * n, dtype=object)

        hubs = ctx.hubs
        self.hub_zone = np.array([zid[h.zone_id] for h in hubs])
        self.hub_free = np.array([h.n_chargers for h in hubs])
        self.hub_lat = np.array([h.lat for h in hubs]); self.hub_lon = np.array([h.lon for h in hubs])

        # ---------------- shifts ----------------
        sh = shifts[(shifts.end_minute > t_start) & (shifts.start_minute < t_end)].copy()
        vid = {x: k for k, x in enumerate(self.vehicle_ids)}
        sh["vi"] = sh.vehicle_id.map(vid)
        sh = sh.dropna(subset=["vi"])
        self.shifts = sh.reset_index(drop=True)
        self.shift_starts: dict[int, list[int]] = {}
        for k, r in self.shifts.iterrows():
            st = max(int(r.start_minute), t_start)
            self.shift_starts.setdefault(st, []).append(k)
        self.shift_actual = {}   # shift row -> dict(actual_start, actual_end, trips)

        # ---------------- requests ----------------
        rq = requests[(requests.request_minute >= t_start) & (requests.request_minute < t_end)].reset_index(drop=True)
        self.req = rq
        m = len(rq)
        self.r_minute = rq.request_minute.values.astype(int)
        self.r_pz = rq.pickup_zone_idx.values.astype(int)
        self.r_dz = rq.drop_zone_idx.values.astype(int)
        self.r_km = rq.trip_distance_km.values.astype(float)
        self.r_pax = rq.passengers.values.astype(int)
        self.r_pat = rq.customer_patience_min.values.astype(float)
        self.r_sched = (rq.booking_type.values == "scheduled")
        # pre-drawn per-request randomness -> identical across strategies (fair comparison)
        self.r_u_reject = self.rng.random((m, 6))
        self.r_u_cancel = self.rng.random(m)
        self.r_u_cancel_t = self.rng.random(m)
        self.r_status = np.array(["pending"] * m, dtype=object)
        self.r_vehicle = np.full(m, -1)
        self.r_assign_t = np.full(m, np.nan); self.r_pickup_t = np.full(m, np.nan)
        self.r_drop_t = np.full(m, np.nan); self.r_eta = np.full(m, np.nan)
        self.r_fare = np.zeros(m); self.r_energy = np.full(m, np.nan)
        self.r_rejects = np.zeros(m, int); self.r_trip_min = np.full(m, np.nan)
        self.r_pickup_km = np.full(m, np.nan)
        self.req_by_minute: dict[int, list[int]] = {}
        for k in range(m):
            if self.r_sched[k]:
                # scheduled bookings: a vehicle is committed 45 minutes before pickup
                self.req_by_minute.setdefault(max(t_start, self.r_minute[k] - 45), []).append(-(k + 1))
            else:
                self.req_by_minute.setdefault(self.r_minute[k], []).append(k)
        self.queue: list[int] = []

        # ---------------- logs ----------------
        self.legs: list[tuple] = []
        self.charging_sessions: list[tuple] = []
        self.location_pings: list[tuple] = []
        self.telemetry: list[tuple] = []
        self.recommendations: list[dict] = []
        self.pending_recs: dict[int, dict] = {}     # vehicle -> pending recommendation
        self.timeline: list[dict] = []
        self.sched_records: list[tuple] = []
        self._rec_counter = 0

    # ------------------------------------------------------------------ helpers
    def _start_leg(self, v, kind, dest_zone, km, minutes, cong, speed, pax=0, to_lat=None, to_lon=None):
        """Start a driving leg: energy is drawn from the TRUE physics model with noise."""
        t = self.t
        load = DRIVER_KG + PASSENGER_KG * pax
        e = float(true_energy_kwh(km, speed, cong, load, self.soh[v], self.ctx.temp(t),
                                  self.vfactor[v], self.rng))
        minutes = max(float(minutes), 1.0)
        self.remaining[v] = minutes
        self.leg_total[v] = minutes
        self.leg_energy_rate[v] = e / minutes
        self.leg_km_rate[v] = km / minutes
        self.dest[v] = dest_zone
        self.leg_type[v] = kind
        self.from_lat[v], self.from_lon[v] = self.lat[v], self.lon[v]
        if to_lat is None:
            to_lat = self.ctx.zones.lat.values[dest_zone] + self.rng.normal(0, 0.004)
            to_lon = self.ctx.zones.lon.values[dest_zone] + self.rng.normal(0, 0.004)
        self.to_lat[v], self.to_lon[v] = to_lat, to_lon
        if kind in ("pickup", "reposition", "to_charger"):
            self.km_empty[v] += km
        if kind == "reposition":
            self.km_repos[v] += km
            self.kwh_repos[v] += e
        if kind == "trip":
            self.km_paid[v] += km
        if self.record_history:
            self.legs.append((len(self.legs) + 1, self.vehicle_ids[v], kind, t, self.ctx.zone_ids[self.zone[v]],
                              self.ctx.zone_ids[dest_zone], round(km, 3), round(minutes, 2), round(speed, 2),
                              round(float(cong), 3), pax, load, round(self.soc[v] * 100, 2), round(self.soh[v], 3),
                              self.cap[v], round(self.ctx.temp(t), 1), round(self.ctx.rain(t), 2), round(e, 4)))
        return e

    def _fare(self, km):
        r = self.cfg.revenue
        return r.base_fare_inr + max(0.0, km - r.base_km) * r.per_km_inr

    def _set_idle(self, v):
        self.status[v] = IDLE
        self.idle_since[v] = self.t
        self.leg_type[v] = ""

    def _drop_pending(self, v, status: str):
        """Close a pending recommendation (it must never stay 'pending' forever)."""
        r = self.pending_recs.pop(v, None)
        if r is not None and r.get("status") == "pending":
            r["status"] = status

    def _go_offline(self, v):
        if self.status[v] in (CHARGING,):
            self._end_charging(v)
        if self.status[v] == CHARGE_QUEUE:
            self.charge_hub[v] = -1
        row = self.shift_row[v]
        if row >= 0 and row in self.shift_actual:
            self.shift_actual[row]["actual_end"] = self.t
        self.status[v] = OFFLINE
        self.end_pending[v] = False
        self.shift_end[v] = -1
        self.last_shift_end[v] = self.t
        self._drop_pending(v, "expired")

    def _end_charging(self, v):
        h = self.charge_hub[v]
        if h >= 0:
            self.hub_free[h] += 1
            self.charging_sessions.append((self.vehicle_ids[v], self.ctx.hubs[h].hub_id, self.ctx.zone_ids[self.hub_zone[h]],
                                           self.charge_start[v], self.t, round(self.charge_start_soc[v] * 100, 2),
                                           round(self.soc[v] * 100, 2),
                                           round((self.soc[v] - self.charge_start_soc[v]) * self.usable[v], 3),
                                           "opportunity"))
        self.charge_hub[v] = -1

    # ------------------------------------------------------------------ main loop
    def run(self, until: int | None = None):
        until = self.t1 if until is None else min(until, self.t1)
        while self.t < until:
            self.step()
        return self

    def step(self):
        t = self.t
        self._shift_events(t)
        self._advance(t)
        self._charging(t)
        self._idle_rules(t)
        self._new_requests(t)
        self._scheduled_departures(t)
        self._dispatch(t)
        self._resolve_pending_recs(t)
        if self.strategy is not None and (t - self.t0) % self.cfg.optimisation.reposition_interval_min == 0:
            self._reposition(t)
        self._accounting(t)
        if self.record_history:
            self._record(t)
        self.t += 1

    # ------------------------------------------------------------------ steps
    def _shift_events(self, t):
        for k in self.shift_starts.get(t, []):
            r = self.shifts.loc[k]
            v = int(r.vi)
            if self.status[v] != OFFLINE:
                continue
            # overnight / between-shift depot charging
            gap_h = (t - self.last_shift_end[v]) / 60.0
            start_soc = self.soc[v]
            new_soc = min(1.0, self.soc[v] + gap_h * 3.0 / self.usable[v]) if gap_h > 0 else self.soc[v]
            new_soc = max(new_soc, min(1.0, self.rng.uniform(0.92, 1.0))) if gap_h >= 6 else new_soc
            if new_soc > start_soc + 0.01 and self.record_history:
                # home / depot charger ~3 kW: the session ends when the energy is in, not at the next shift
                charge_min = (new_soc - start_soc) * self.usable[v] / 3.0 * 60
                session_start = self.last_shift_end[v] + 20
                session_end = min(t, session_start + charge_min)
                self.charging_sessions.append((self.vehicle_ids[v], f"HOME-{self.ctx.zone_ids[self.home_zone[v]]}",
                                               self.ctx.zone_ids[self.home_zone[v]], session_start, session_end,
                                               round(start_soc * 100, 2), round(new_soc * 100, 2),
                                               round((new_soc - start_soc) * self.usable[v], 3), "overnight_home_or_depot"))
            self.soc[v] = new_soc
            self.zone[v] = self.home_zone[v]
            hz = self.home_zone[v]
            self.lat[v] = self.ctx.zones.lat.values[hz] + self.rng.normal(0, 0.003)
            self.lon[v] = self.ctx.zones.lon.values[hz] + self.rng.normal(0, 0.003)
            self._set_idle(v)
            self.shift_end[v] = r.end_minute
            self.break_start[v] = r.break_start_minute
            self.break_len[v] = r.break_end_minute - r.break_start_minute
            self.break_taken[v] = False
            self.shift_row[v] = k
            self.shift_actual[k] = {"actual_start": t, "actual_end": None, "trips": 0}
        # shift ends
        ending = np.nonzero((self.shift_end >= 0) & (self.shift_end <= t) & (self.status != OFFLINE))[0]
        for v in ending:
            if self.status[v] in (TO_PICKUP, ON_TRIP):
                self.end_pending[v] = True
            elif self.status[v] == REPOSITIONING:
                self.end_pending[v] = True
            else:
                self._go_offline(v)

    def _advance(self, t):
        moving = np.isin(self.status, (TO_PICKUP, ON_TRIP, REPOSITIONING, TO_CHARGER))
        if not moving.any():
            return
        idx = np.nonzero(moving)[0]
        step = np.minimum(1.0, self.remaining[idx])
        self.soc[idx] -= self.leg_energy_rate[idx] * step / self.usable[idx]
        self.energy_cum[idx] += self.leg_energy_rate[idx] * step
        self.odometer[idx] += self.leg_km_rate[idx] * step
        self.remaining[idx] -= 1.0
        frac = np.clip(1 - self.remaining[idx] / np.maximum(self.leg_total[idx], 1e-6), 0, 1)
        self.lat[idx] = self.from_lat[idx] + (self.to_lat[idx] - self.from_lat[idx]) * frac
        self.lon[idx] = self.from_lon[idx] + (self.to_lon[idx] - self.from_lon[idx]) * frac
        # reserve violations (counted once per crossing)
        reserve = self.cfg.battery.min_reserve_pct / 100.0
        crossed = (self.soc < reserve) & ~self.below_reserve
        self.reserve_violations += int(crossed.sum())
        self.below_reserve |= crossed
        self.below_reserve &= ~(self.soc > reserve + 0.05)
        self.soc = np.maximum(self.soc, 0.0)

        # customer cancellations while driving to pickup
        for v in idx:
            if self.status[v] == TO_PICKUP and self.cancel_at[v] >= 0 and \
                    (self.leg_total[v] - self.remaining[v]) >= self.cancel_at[v]:
                b = self.booking[v]
                self.r_status[b] = "cancelled_by_customer"
                self.booking[v] = -1
                self.cancel_at[v] = -1
                # stop where it is; stays in its origin zone
                self.remaining[v] = 0
                self._after_free(v)
        done = idx[self.remaining[idx] <= 0]
        for v in done:
            if self.status[v] not in (TO_PICKUP, ON_TRIP, REPOSITIONING, TO_CHARGER):
                continue
            self.lat[v], self.lon[v] = self.to_lat[v], self.to_lon[v]
            st = self.status[v]
            if st == TO_PICKUP:
                b = self.booking[v]
                self.zone[v] = self.r_pz[b]
                self.r_pickup_t[b] = t
                c = (self.ctx.congestion(t, self.r_pz[b]) + self.ctx.congestion(t, self.r_dz[b])) / 2
                speed = FREE_FLOW_SPEED_KMPH / c
                minutes = self.r_km[b] / speed * 60 * self.cfg.dispatch.auto_speed_factor + 1.5
                req = self.req.iloc[b]
                e = self._start_leg(v, "trip", self.r_dz[b], self.r_km[b], minutes, c, speed, self.r_pax[b],
                                    req.drop_lat, req.drop_lon)
                self.r_energy[b] = e
                self.r_trip_min[b] = minutes
                self.status[v] = ON_TRIP
            elif st == ON_TRIP:
                b = self.booking[v]
                self.zone[v] = self.dest[v]
                self.r_drop_t[b] = t
                self.r_status[b] = "completed"
                fare = self._fare(self.r_km[b])
                self.r_fare[b] = fare
                self.earnings[v] += fare * self.cfg.revenue.driver_share
                row = self.shift_row[v]
                if row in self.shift_actual:
                    self.shift_actual[row]["trips"] += 1
                if self.r_sched[b]:
                    self.commit_req[v] = -1
                    self.commit_time[v] = np.inf
                self.booking[v] = -1
                self._after_free(v)
            elif st == REPOSITIONING:
                self.zone[v] = self.dest[v]
                self.repos_arrival[v] = t
                self._after_free(v)
            elif st == TO_CHARGER:
                self.zone[v] = self.dest[v]
                h = self.charge_hub[v]
                if self.hub_free[h] > 0:
                    self.hub_free[h] -= 1
                    self.status[v] = CHARGING
                    self.charge_start[v] = t
                    self.charge_start_soc[v] = self.soc[v]
                else:
                    self.status[v] = CHARGE_QUEUE

    def _after_free(self, v):
        if self.end_pending[v]:
            self._go_offline(v)
        else:
            self._set_idle(v)

    def _charging(self, t):
        b = self.cfg.battery
        # queue -> charger
        for v in np.nonzero(self.status == CHARGE_QUEUE)[0]:
            h = self.charge_hub[v]
            if self.hub_free[h] > 0:
                self.hub_free[h] -= 1
                self.status[v] = CHARGING
                self.charge_start[v] = t
                self.charge_start_soc[v] = self.soc[v]
        ch = np.nonzero(self.status == CHARGING)[0]
        if len(ch):
            self.soc[ch] = np.minimum(1.0, self.soc[ch] + b.charger_power_kw * b.charger_efficiency / 60.0 / self.usable[ch])
            for v in ch[self.soc[ch] >= b.charge_target_pct / 100.0]:
                self._end_charging(v)
                self._set_idle(v)

    def _idle_rules(self, t):
        idle = self.status == IDLE
        b = self.cfg.battery
        low = idle & (self.soc < b.charge_trigger_pct / 100.0) & (self.commit_req < 0)
        for v in np.nonzero(low)[0]:
            self._send_to_charger(v, t)
        brk_now = idle & ~low & ~self.break_taken & (t >= self.break_start) & (self.commit_time - t > 60)
        if brk_now.any():
            ix = np.nonzero(brk_now)[0]
            self.status[ix] = BREAK
            self.break_until[ix] = t + self.break_len[ix]
            self.break_taken[ix] = True
            for v in ix:
                self._drop_pending(v, "superseded")
        brk = np.nonzero((self.status == BREAK) & (self.break_until <= t))[0]
        for v in brk:
            self._set_idle(v)
        # unnecessary-repositioning check: arrived 20+ min ago and still not dispatched
        chk = np.nonzero((self.repos_arrival >= 0) & (t - self.repos_arrival >= 20))[0]
        for v in chk:
            if self.status[v] in (IDLE, BREAK):
                self.unnecessary_moves += 1
            self.repos_arrival[v] = -1

    def _send_to_charger(self, v, t):
        z = self.zone[v]
        km, minutes, c, speed = self.ctx.travel(t, np.full(len(self.hub_zone), z), self.hub_zone)
        h = int(np.argmin(minutes))
        self.charge_hub[v] = h
        self.status[v] = TO_CHARGER
        self._drop_pending(v, "superseded")
        self._start_leg(v, "to_charger", self.hub_zone[h], float(km[h]), float(minutes[h]), float(c[h]),
                        float(speed[h]), 0, self.hub_lat[h], self.hub_lon[h])

    def _new_requests(self, t):
        for k in self.req_by_minute.get(t, []):
            if k >= 0:
                self.queue.append(k)
                s = self.r_minute[k] // SLOT_MIN
                if s < self.demand_counts.shape[0]:
                    self.demand_counts[s, self.r_pz[k]] += 1
            else:
                self._commit_scheduled(-k - 1, t)

    def _candidates(self, t, pz, trip_km, trip_minutes_est, for_sched_time=None):
        """Vehicles that can serve a pickup in zone pz now. Returns (indices, eta, pickup_km)."""
        d = self.cfg.dispatch
        ok = (self.status == IDLE) & (~self.end_pending)
        if for_sched_time is None:
            ok &= self.commit_req < 0
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return idx, np.array([]), np.array([])
        km, eta, c, speed = self.ctx.travel(t, self.zone[idx], np.full(len(idx), pz))
        need = nominal_energy_kwh(km + trip_km, c) * (1 + self.cfg.battery.energy_safety_margin)
        soc_after = self.soc[idx] - need / self.usable[idx]
        finish = t + eta + trip_minutes_est
        good = (soc_after >= self.cfg.battery.min_reserve_pct / 100.0) & (finish <= self.shift_end[idx] + 20)
        if for_sched_time is None:
            good &= eta <= d.max_pickup_eta_min
        return idx[good], eta[good], km[good]

    def _dispatch(self, t):
        if not self.queue:
            return
        d = self.cfg.dispatch
        still = []
        for k in self.queue:
            pz = self.r_pz[k]
            c = (self.ctx.congestion(t, pz) + self.ctx.congestion(t, self.r_dz[k])) / 2
            trip_min = self.r_km[k] / (FREE_FLOW_SPEED_KMPH / c) * 60 * d.auto_speed_factor + 1.5
            cand, eta, pkm = self._candidates(t, pz, self.r_km[k], trip_min)
            assigned = False
            if len(cand):
                order = np.lexsort((self.idle_since[cand], eta))
                for attempt, o in enumerate(order[:6]):
                    v = cand[o]
                    if self.r_u_reject[k, attempt] < d.driver_reject_prob:
                        self.r_rejects[k] += 1
                        continue
                    self._assign(v, k, t, float(eta[o]), float(pkm[o]))
                    assigned = True
                    break
            if not assigned:
                if t - self.r_minute[k] >= d.request_retry_min:
                    self.r_status[k] = "rejected_by_drivers" if self.r_rejects[k] > 0 and len(cand) else "unserved_no_vehicle"
                else:
                    still.append(k)
        self.queue = still

    def _assign(self, v, k, t, eta, pkm):
        self._drop_pending(v, "superseded")
        self.booking[v] = k
        self.r_vehicle[k] = v
        self.r_assign_t[k] = t
        wait_so_far = t - self.r_minute[k]
        self.r_eta[k] = eta
        self.r_pickup_km[k] = pkm
        self.r_status[k] = "assigned"
        self.repos_arrival[v] = -1
        # customer cancellation: more likely when the total wait exceeds their patience
        total_wait = wait_so_far + eta
        p_cancel = 0.03 + 0.55 / (1 + np.exp(-(total_wait - self.r_pat[k]) / 1.5))
        if (not self.r_sched[k]) and self.r_u_cancel[k] < p_cancel:
            self.cancel_at[v] = max(0.5, eta * self.r_u_cancel_t[k] * 0.8)
        else:
            self.cancel_at[v] = -1
        c = self.ctx.congestion(t, self.zone[v])
        req = self.req.iloc[k]
        self.status[v] = TO_PICKUP
        self._start_leg(v, "pickup", self.r_pz[k], pkm, eta, float(np.mean(c)), FREE_FLOW_SPEED_KMPH / float(np.mean(c)),
                        0, req.pickup_lat, req.pickup_lon)

    # ---------------- scheduled bookings ----------------
    def _commit_scheduled(self, k, t):
        pz = self.r_pz[k]
        c = (self.ctx.congestion(t, pz) + self.ctx.congestion(t, self.r_dz[k])) / 2
        trip_min = self.r_km[k] / (FREE_FLOW_SPEED_KMPH / c) * 60 + 1.5
        pickup_time = self.r_minute[k]
        ok = (self.status != OFFLINE) & (self.commit_req < 0) & (~self.end_pending) & \
             (self.shift_end >= pickup_time + trip_min + 10) & (self.soc > 0.45)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            self.r_status[k] = "unserved_no_vehicle"
            self.sched_records.append((k, t, -1, "failed_no_vehicle"))
            return
        km, eta, _, _ = self.ctx.travel(t, self.zone[idx], np.full(len(idx), pz))
        v = idx[int(np.argmin(eta + 5 * (self.status[idx] != IDLE)))]
        self.commit_req[v] = k
        self.commit_time[v] = pickup_time
        self.r_status[k] = "committed"
        self.r_vehicle[k] = v
        self.sched_records.append((k, t, v, "committed"))

    def _scheduled_departures(self, t):
        for v in np.nonzero((self.commit_req >= 0) & (self.status == IDLE))[0]:
            k = self.commit_req[v]
            if self.r_status[k] != "committed":
                continue
            km, eta, _, _ = self.ctx.travel(t, self.zone[v], self.r_pz[k])
            if t >= self.r_minute[k] - float(eta) - 1:
                self._assign(v, k, t, float(eta), float(km))
        # give up on scheduled bookings that are very late
        for v in np.nonzero(self.commit_req >= 0)[0]:
            k = self.commit_req[v]
            if self.r_status[k] == "committed" and t > self.r_minute[k] + 20:
                self.r_status[k] = "unserved_no_vehicle"
                self.commit_req[v] = -1
                self.commit_time[v] = np.inf

    # ---------------- repositioning ----------------
    def _reposition(self, t):
        recs = self.strategy.decide(self, t) or []
        for r in recs:
            v = r["vehicle_idx"]
            if self.status[v] != IDLE:
                continue
            self._rec_counter += 1
            r = dict(r)
            r.update({"rec_id": f"REC{self._rec_counter:06d}", "created_minute": t,
                      "expires_minute": t + self.cfg.optimisation.recommendation_ttl_min,
                      "status": "pending", "strategy": self.strategy.name,
                      "vehicle_id": self.vehicle_ids[v], "driver_id": self.driver_ids[v]})
            # each driver decides independently; the random draw depends only on
            # (seed, vehicle, minute) so strategies are compared on equal terms
            u = np.random.default_rng([self.seed, int(v), int(t)]).random()
            r["_u"] = u
            r["auto_decide_minute"] = t + (6 + int(u * 4) if self.manual_mode else 0)
            self.recommendations.append(r)
            if r.get("action") == "stay":
                r["status"] = "info"
                continue
            self._drop_pending(v, "superseded")
            self.pending_recs[v] = r
        self._resolve_pending_recs(t)

    def _resolve_pending_recs(self, t):
        for v in list(self.pending_recs):
            r = self.pending_recs[v]
            if self.status[v] != IDLE:
                r["status"] = "superseded"
                del self.pending_recs[v]
                continue
            if t >= r["expires_minute"]:
                r["status"] = "expired"
                del self.pending_recs[v]
                continue
            if r.get("manual_decision") is not None:
                accept = r["manual_decision"] == "accept"
            elif t >= r["auto_decide_minute"]:
                p = min(0.99, self.cfg.dispatch.driver_accept_reposition_prob)
                accept = r["_u"] < p
            else:
                continue
            del self.pending_recs[v]
            if accept:
                r["status"] = "accepted"
                self.execute_move(v, r, t)
            else:
                r["status"] = "declined"

    def execute_move(self, v, r, t):
        dz = r["dest_zone_idx"]
        if r.get("action") == "charge":
            self._send_to_charger(v, t)
            return
        km, minutes, c, speed = self.ctx.travel(t, self.zone[v], dz)
        self.status[v] = REPOSITIONING
        self.n_repositions += 1
        self._start_leg(v, "reposition", dz, float(km), float(minutes), float(c), float(speed), 0,
                        r.get("dest_lat"), r.get("dest_lon"))

    def manual_decision(self, rec_id: str, decision: str) -> bool:
        for v, r in self.pending_recs.items():
            if r["rec_id"] == rec_id:
                r["manual_decision"] = decision
                self._resolve_pending_recs(self.t)
                return True
        return False

    # ---------------- accounting ----------------
    def _accounting(self, t):
        on = self.status != OFFLINE
        self.min_on_shift += on
        self.min_busy += np.isin(self.status, (TO_PICKUP, ON_TRIP))
        self.min_idle += self.status == IDLE
        self.min_repos += self.status == REPOSITIONING
        self.min_charging += np.isin(self.status, (CHARGING, CHARGE_QUEUE, TO_CHARGER))
        if (t - self.t0) % SLOT_MIN == 0:
            counts = np.bincount(self.status, minlength=9)
            self.timeline.append({"minute": t, **{STATUS_NAMES[i]: int(counts[i]) for i in range(9)}})

    def _record(self, t):
        ts = self.ctx.start + pd.Timedelta(minutes=t)
        on = np.nonzero(self.status != OFFLINE)[0]
        if t % self.location_ping_min == 0:
            for v in on:
                self.location_pings.append((ts, self.vehicle_ids[v], round(self.lat[v], 6), round(self.lon[v], 6),
                                            self.ctx.zone_ids[self.zone[v]], STATUS_NAMES[self.status[v]],
                                            round(self.soc[v] * 100, 2)))
        if t % self.telemetry_min == 0:
            for v in on:
                load = 1.0 if self.status[v] in (TO_PICKUP, ON_TRIP, REPOSITIONING, TO_CHARGER) else 0.0
                cell_temp = self.ctx.temp(t) + 4.0 + 6.0 * load + (5.0 if self.status[v] == CHARGING else 0.0)
                voltage = 48.0 + 8.0 * self.soc[v] + self.rng.normal(0, 0.15)
                self.telemetry.append((ts, self.vehicle_ids[v], round(self.soc[v] * 100, 2), round(self.soh[v] * 100, 2),
                                       round(cell_temp + self.rng.normal(0, 0.8), 1), round(voltage, 2),
                                       round(self.odometer[v], 2), round(self.energy_cum[v], 3),
                                       STATUS_NAMES[self.status[v]]))

    # ---------------- results ----------------
    def bookings_frame(self) -> pd.DataFrame:
        df = self.req.copy()
        start = self.ctx.start
        def to_ts(a):
            return [start + pd.Timedelta(minutes=float(x)) if not np.isnan(x) else pd.NaT for x in a]
        df["status"] = self.r_status
        # anything still waiting when the simulation window closes
        df.loc[df.status.isin(["pending", "assigned", "committed"]), "status"] = "open_at_sim_end"
        df["vehicle_id"] = [self.vehicle_ids[v] if v >= 0 else None for v in self.r_vehicle]
        df["driver_id"] = [self.driver_ids[v] if v >= 0 else None for v in self.r_vehicle]
        df["driver_rejections"] = self.r_rejects
        df["assigned_ts"] = to_ts(self.r_assign_t)
        df["pickup_eta_min"] = np.round(self.r_eta, 2)
        df["pickup_distance_km"] = np.round(self.r_pickup_km, 3)
        df["pickup_ts"] = to_ts(self.r_pickup_t)
        df["dropoff_ts"] = to_ts(self.r_drop_t)
        df["customer_wait_min"] = np.round(np.maximum(self.r_pickup_t - self.r_minute, 0), 2)
        df["trip_duration_min"] = np.round(self.r_trip_min, 2)
        df["fare_inr"] = np.round(self.r_fare, 2)
        df["energy_kwh"] = np.round(self.r_energy, 4)
        return df

    def metrics(self) -> dict:
        b = self.bookings_frame()
        b = b[self.r_minute < self.t]                          # only requests that have happened so far
        n_open = int((b.status == "open_at_sim_end").sum())   # still waiting/in progress right now
        n = len(b)
        comp = b.status == "completed"
        hours = self.min_on_shift.sum() / 60.0
        recs = [r for r in self.recommendations if r.get("action") != "stay"]
        return {
            "requests": int(n),
            "open_at_end": n_open,
            "completed": int(comp.sum()),
            "completion_rate_pct": round(float(100 * comp.mean()), 2) if n else 0.0,
            "unserved": int(b.status.isin(["unserved_no_vehicle", "rejected_by_drivers"]).sum()),
            "cancelled_by_customer": int((b.status == "cancelled_by_customer").sum()),
            "avg_wait_min": round(float(b.loc[comp, "customer_wait_min"].mean()), 2) if comp.any() else None,
            "p90_wait_min": round(float(b.loc[comp, "customer_wait_min"].quantile(0.9)), 2) if comp.any() else None,
            "fleet_utilisation_pct": round(float(100 * self.min_busy.sum() / max(self.min_on_shift.sum(), 1)), 2),
            "avg_idle_min_per_driver_hour": round(float(60 * self.min_idle.sum() / max(self.min_on_shift.sum(), 1)), 2),
            "empty_km": round(float(self.km_empty.sum()), 1),
            "paid_km": round(float(self.km_paid.sum()), 1),
            "reposition_km": round(float(self.km_repos.sum()), 1),
            "reposition_energy_kwh": round(float(self.kwh_repos.sum()), 2),
            "repositioning_moves": int(self.n_repositions),
            "unnecessary_moves": int(self.unnecessary_moves),
            "driver_earnings_per_hour_inr": round(float(self.earnings.sum() / max(hours, 1e-6)), 2),
            "battery_reserve_violations": int(self.reserve_violations),
            "recommendations_issued": len(recs),
            "recommendations_accepted": sum(r["status"] == "accepted" for r in recs),
            "on_shift_hours": round(float(hours), 1),
        }

    def snapshot(self) -> pd.DataFrame:
        """Current state of every vehicle (used by the live dashboard and planners)."""
        return pd.DataFrame({
            "vehicle_id": self.vehicle_ids, "driver_id": self.driver_ids,
            "status": [STATUS_NAMES[s] for s in self.status],
            "zone_id": [self.ctx.zone_ids[z] for z in self.zone],
            "dest_zone_id": [self.ctx.zone_ids[z] for z in self.dest],
            "lat": self.lat.round(6), "lon": self.lon.round(6),
            "soc_pct": (self.soc * 100).round(1), "soh_pct": (self.soh * 100).round(1),
            "battery_capacity_kwh": self.cap, "remaining_min": np.maximum(self.remaining, 0).round(1),
            "idle_min": np.where(self.status == IDLE, self.t - self.idle_since, 0).round(1),
            "shift_end_minute": self.shift_end, "has_scheduled_commitment": self.commit_req >= 0,
            "odometer_km": self.odometer.round(1),
        })
