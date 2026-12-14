"""All REST endpoints. Every number returned is computed from the synthetic data, the live
simulation or saved experiment/model files - there are no hard-coded dashboard values."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import DATA_DIR, DATA_LABEL, DATASET_VERSION, MODELS_DIR, OSRM_URL, PROJECT_ROOT, REPORTS_DIR
from src.data_generation.chennai import zones_geojson
from src.optimisation.repositioning import eligible_drivers
from src.optimisation.supply_demand import imbalance_table
from src.routing.osrm import REPOSITION_LABEL, get_route
from src.simulation.engine import IDLE, STATUS_NAMES
from src.simulation.experiments import default_scenarios
from server.services.serialize import clean
from server.services.state import SPEEDS, get_state

router = APIRouter(prefix="/api")


def S():
    st = get_state()
    if st.world is None:
        raise HTTPException(503, f"Dataset not loaded: {st.load_error}. Run: python generate_synthetic_data.py")
    return st


def live():
    st = S()
    if st.live.sim is None:
        raise HTTPException(503, "Live simulation not started")
    return st.live


# ---------------------------------------------------------------- meta
@router.get("/health")
def health():
    st = get_state()
    return {"status": "ok" if st.world is not None else "no_data", "data_label": DATA_LABEL,
            "error": st.load_error}


@router.get("/meta")
def meta():
    st = S()
    w = st.world
    return clean({"data_label": DATA_LABEL, "dataset_version": DATASET_VERSION, "manifest": w.manifest,
                  "models": st.model_info(), "n_vehicles": len(w.vehicles), "n_zones": len(w.zones),
                  "history_start": str(w.start.date()), "history_days": w.n_days,
                  "travel_matrix_source": w.ctx.matrix_source, "osrm_url": OSRM_URL,
                  "scenarios": {k: {"label": s.label, "date": str((w.start + pd.Timedelta(days=s.day)).date())}
                                for k, s in default_scenarios(w).items()}})


@router.get("/zones")
def zones():
    w = S().world
    return clean({"geojson": zones_geojson(w.zones),
                  "zones": w.zones.drop(columns=["polygon", "polygon_wkt"]),
                  "charging_hubs": [{"hub_id": h.hub_id, "zone_id": h.zone_id, "lat": h.lat, "lon": h.lon,
                                     "n_chargers": h.n_chargers} for h in w.ctx.hubs]})


# ---------------------------------------------------------------- live operations
def _forecast_now(st, sim):
    return st.forecaster.predict_at(sim.demand_counts, sim.t // 15, sim.ctx)


def _timeline(sim):
    """Per 15-minute operational series for today's live run."""
    rows = []
    n_req = np.searchsorted(sim.r_minute, sim.t)
    mins = sim.r_minute[:n_req]
    stat = sim.r_status[:n_req]
    for tl in sim.timeline:
        m = tl["minute"]
        sel = (mins >= m - 15) & (mins < m)
        rows.append({"minute": m, "time": (sim.ctx.start + pd.Timedelta(minutes=m)).strftime("%H:%M"),
                     "requests": int(sel.sum()),
                     "completed": int((sel & (stat == "completed")).sum()),
                     "unserved": int((sel & np.isin(stat, ["unserved_no_vehicle", "rejected_by_drivers"])).sum()),
                     "cancelled": int((sel & (stat == "cancelled_by_customer")).sum()),
                     "in_progress": int((sel & np.isin(stat, ["pending", "assigned", "committed"])).sum()),
                     "idle": tl["idle"], "busy": tl["to_pickup"] + tl["on_trip"],
                     "repositioning": tl["repositioning"], "charging": tl["charging"] + tl["charge_queue"] + tl["to_charger"]})
    return rows


@router.get("/overview")
def overview():
    st, lv = S(), live()
    with lv.lock:
        sim = lv.sim
        counts = np.bincount(sim.status, minlength=9)
        H = st.cfg.optimisation.horizon_min
        fc = _forecast_now(st, sim)
        imb = imbalance_table(sim, sim.t, fc, H)
        m = sim.metrics()
        recs_active = sum(1 for r in sim.pending_recs.values())
        recs_today = [r for r in sim.recommendations if r.get("action") not in ("stay",)]
        timeline = _timeline(sim)
        out = {
            "clock": lv.clock(), "data_label": DATA_LABEL,
            "fleet": {"total": int(sim.n), "on_shift": int(sim.n - counts[0]),
                      "available": int(counts[IDLE]), "busy": int(counts[2] + counts[3]),
                      "repositioning": int(counts[4]), "charging": int(counts[5] + counts[6] + counts[7]),
                      "break": int(counts[8]), "offline": int(counts[0]),
                      "by_status": {STATUS_NAMES[i]: int(c) for i, c in enumerate(counts)}},
            "predicted_demand": {f"next_{h}_min": round(float(fc[f"pred_{h}"].sum()), 1) for h in (15, 30, 60)},
            "shortage_zones": clean(imb[imb.status == "shortage"].sort_values("demand_gap", ascending=False)[
                ["zone_id", "zone_name", "forecast_demand", "effective_supply", "demand_gap"]].head(6)),
            "n_shortage_zones": int((imb.status == "shortage").sum()),
            "n_surplus_zones": int((imb.status == "surplus").sum()),
            "active_recommendations": recs_active,
            "recommendations_today": len(recs_today),
            "recommendations_accepted": sum(r["status"] == "accepted" for r in recs_today),
            "kpis_today": m, "timeline": timeline, "horizon_min": H,
        }
    return clean(out)


def _check_h(h):
    if h not in (15, 30, 60):
        raise HTTPException(422, "horizon must be 15, 30 or 60")


@router.get("/map")
def live_map(horizon: int = 60):
    _check_h(horizon)
    st, lv = S(), live()
    with lv.lock:
        sim = lv.sim
        fc = _forecast_now(st, sim)
        imb = imbalance_table(sim, sim.t, fc, horizon)
        for h in (15, 30, 60):
            imb[f"pred_{h}"] = fc[f"pred_{h}"].values.round(2)
        snap = sim.snapshot()
        lo = np.searchsorted(sim.r_minute, sim.t - 60)
        hi = np.searchsorted(sim.r_minute, sim.t)
        recent = sim.req.iloc[lo:hi]
        heat = [[float(a), float(b), 1.0] for a, b in zip(recent.pickup_lat, recent.pickup_lon)]
        pend = [{"vehicle_id": r["vehicle_id"], "from": [float(sim.lat[v]), float(sim.lon[v])],
                 "to": [r.get("dest_lat"), r.get("dest_lon")], "dest_zone_name": r.get("dest_zone_name")}
                for v, r in sim.pending_recs.items() if r.get("dest_lat") is not None]
        moving = [{"vehicle_id": sim.vehicle_ids[v], "from": [float(sim.lat[v]), float(sim.lon[v])],
                   "to": [float(sim.to_lat[v]), float(sim.to_lon[v])], "kind": sim.leg_type[v]}
                  for v in np.nonzero(np.isin(sim.status, (2, 3, 4)))[0]]
    return clean({"clock": lv.clock(), "horizon_min": horizon, "zones": imb, "vehicles": snap[snap.status != "offline"],
                  "recent_requests_heat": heat, "pending_moves": pend, "moving": moving})


@router.get("/forecast")
def forecast():
    st, lv = S(), live()
    with lv.lock:
        fc = _forecast_now(st, lv.sim)
        fc["zone_name"] = lv.sim.ctx.zones.zone_name.values
        recent = lv.sim.demand_counts[max(lv.sim.t // 15 - 8, 0):lv.sim.t // 15]
    return clean({"clock": lv.clock(), "model": st.forecaster.info(), "forecast": fc,
                  "recent_15min_counts": {z: recent[:, i].tolist() for i, z in enumerate(lv.sim.ctx.zone_ids)}})


@router.get("/supply-demand")
def supply_demand(horizon: int = 60):
    _check_h(horizon)
    st, lv = S(), live()
    with lv.lock:
        imb = imbalance_table(lv.sim, lv.sim.t, _forecast_now(st, lv.sim), horizon)
    return clean({"clock": lv.clock(), "horizon_min": horizon, "table": imb})


# ---------------------------------------------------------------- drivers & recommendations
@router.get("/drivers/idle")
def idle_drivers():
    st, lv = S(), live()
    with lv.lock:
        sim = lv.sim
        d = eligible_drivers(sim, sim.t, st.cfg.optimisation, st.cfg.battery)
        if not d.empty:
            d["zone_name"] = sim.ctx.zones.zone_name.values[d.zone_idx.values]
            d["pending_rec_id"] = [sim.pending_recs.get(v, {}).get("rec_id") for v in d.vehicle_idx]
    return clean({"clock": lv.clock(), "drivers": d})


def _rec_view(sim, r):
    keys = ["rec_id", "status", "action", "vehicle_id", "driver_id", "from_zone_id", "from_zone_name", "dest_zone_id",
            "dest_zone_name", "dest_lat", "dest_lon", "predicted_demand", "current_supply", "expected_shortage",
            "distance_km", "travel_time_min", "energy_kwh", "battery_pct_used", "soc_now_pct", "soc_after_pct",
            "reason", "method", "horizon_min", "created_minute", "expires_minute", "strategy", "distance_source"]
    out = {k: r.get(k) for k in keys}
    to_t = lambda m: None if m is None else (sim.ctx.start + pd.Timedelta(minutes=float(m))).strftime("%H:%M")
    out["created_time"] = to_t(r.get("created_minute"))
    out["expires_time"] = to_t(r.get("expires_minute"))
    v = r.get("vehicle_idx")
    if v is not None:
        out["current_lat"], out["current_lon"] = float(sim.lat[v]), float(sim.lon[v])
    return out


@router.get("/recommendations")
def recommendations(status: str | None = None, limit: int = 100):
    lv = live()
    with lv.lock:
        sim = lv.sim
        recs = [r for r in sim.recommendations if r.get("action") != "stay"]
        if status:
            recs = [r for r in recs if r["status"] == status]
        recs = recs[-limit:][::-1]
        counts = pd.Series([r["status"] for r in sim.recommendations if r.get("action") != "stay"]).value_counts().to_dict()
        out = [_rec_view(sim, r) for r in recs]
    return clean({"clock": lv.clock(), "recommendations": out, "status_counts": counts,
                  "route_label": REPOSITION_LABEL})


class Decision(BaseModel):
    decision: str = Field(pattern="^(accept|decline)$")


@router.post("/recommendations/{rec_id}/decision")
def decide(rec_id: str, body: Decision):
    lv = live()
    with lv.lock:
        ok = lv.sim.manual_decision(rec_id, body.decision)
        rec = next((r for r in lv.sim.recommendations if r.get("rec_id") == rec_id), None)
    if not ok:
        raise HTTPException(409, "Recommendation is no longer pending (expired, superseded or already decided)")
    return clean({"ok": True, "recommendation": _rec_view(lv.sim, rec)})


@router.post("/recommendations/evaluate/{vehicle_id}")
def evaluate_driver(vehicle_id: str):
    """Post-trip mode: evaluate ONE idle driver now (move or stay), coordinated with the current fleet state."""
    st, lv = S(), live()
    with lv.lock:
        sim = lv.sim
        idx = np.nonzero(sim.vehicle_ids == vehicle_id)[0]
        if not len(idx):
            raise HTTPException(404, "unknown vehicle")
        v = int(idx[0])
        if sim.status[v] != IDLE:
            return {"vehicle_id": vehicle_id, "action": "none",
                    "reason": f"Driver is '{STATUS_NAMES[sim.status[v]]}' - only idle drivers without a passenger are evaluated."}
        strat = sim.strategy if hasattr(sim.strategy, "forecaster") else None
        if strat is None:
            return {"vehicle_id": vehicle_id, "action": "none", "reason": "Live strategy has no optimiser (A or B)."}
        recs = strat.decide(sim, sim.t, only_vehicles={v})
        if not recs:
            d = strat.last["drivers"]
            why = d.exclusion_reason.iloc[0] if len(d) and d.exclusion_reason.iloc[0] else \
                "No nearby zone has a shortage big enough to justify the move."
            return {"vehicle_id": vehicle_id, "action": "stay", "reason": f"Stay in {sim.ctx.zones.zone_name.values[sim.zone[v]]}: {why}"}
        # register as a pending recommendation (same path as the periodic optimiser)
        sim._rec_counter += 1
        r = dict(recs[0])
        r.update({"rec_id": f"REC{sim._rec_counter:06d}", "created_minute": sim.t,
                  "expires_minute": sim.t + st.cfg.optimisation.recommendation_ttl_min, "status": "pending",
                  "strategy": strat.name, "vehicle_id": sim.vehicle_ids[v], "driver_id": sim.driver_ids[v],
                  "_u": 1.0, "auto_decide_minute": sim.t + 10_000})
        sim.recommendations.append(r)
        sim.pending_recs[v] = r
        return clean(_rec_view(sim, r))


@router.get("/route")
def route(rec_id: str | None = None, from_lat: float | None = None, from_lon: float | None = None,
          to_lat: float | None = None, to_lon: float | None = None, vehicle_id: str | None = None):
    st, lv = S(), live()
    with lv.lock:
        sim = lv.sim
        cong = 1.5
        if rec_id:
            r = next((x for x in sim.recommendations if x.get("rec_id") == rec_id), None)
            if r is None:
                raise HTTPException(404, "unknown recommendation")
            if r.get("dest_lat") is None:
                raise HTTPException(400, "recommendation has no fixed destination (charging)")
            v = r["vehicle_idx"]
            origin, dest = (float(sim.lat[v]), float(sim.lon[v])), (r["dest_lat"], r["dest_lon"])
            vehicle_id = sim.vehicle_ids[v]
            cong = float(sim.ctx.congestion(sim.t, sim.zone[v]))
        else:
            if None in (from_lat, from_lon, to_lat, to_lon):
                raise HTTPException(400, "give rec_id or from_lat/from_lon/to_lat/to_lon")
            origin, dest = (from_lat, from_lon), (to_lat, to_lon)
    rt = get_route(origin, dest, congestion=cong)
    rt["label"] = REPOSITION_LABEL
    rt["line_style"] = {"color": "#10B981", "dash": "8 8"} if rt["verified_road_route"] else \
        {"color": "#F59E0B", "dash": "2 6"}
    if vehicle_id:
        with lv.lock:
            v = int(np.nonzero(sim.vehicle_ids == vehicle_id)[0][0])
            X = st.energy.build_features([vehicle_id], rt["distance_km"], cong, sim.soc[v] * 100, sim.soh[v], sim.cap[v],
                                         sim.ctx.temp(sim.t), sim.ctx.rain(sim.t))
        rt["energy"] = clean(st.energy.assess(X, st.cfg.battery).iloc[0].to_dict())
    return clean(rt)


# ---------------------------------------------------------------- vehicles & energy
@router.get("/vehicles")
def vehicles():
    st, lv = S(), live()
    w = st.world
    with lv.lock:
        sim = lv.sim
        snap = sim.snapshot()
        reserve = st.cfg.battery.min_reserve_pct
        # predicted energy for a typical 5 km move / 6 km trip at current traffic, per vehicle
        cong = sim.ctx.congestion(sim.t, sim.zone)
        X5 = st.energy.build_features(list(sim.vehicle_ids), 5.0, cong, sim.soc * 100, sim.soh, sim.cap,
                                      sim.ctx.temp(sim.t), sim.ctx.rain(sim.t))
        a5 = st.energy.assess(X5, st.cfg.battery)
        snap["kwh_per_5km_move"] = a5.energy_kwh.values
        snap["soc_after_5km_move"] = a5.remaining_soc_pct.values
        snap["can_reposition_5km"] = a5.is_safe.values & (snap.status == "idle").values
        snap["battery_warning"] = np.where(snap.soc_pct < reserve, "below reserve",
                                           np.where(snap.soc_pct < st.cfg.battery.charge_trigger_pct, "needs charge",
                                                    np.where(snap.soc_pct < reserve + 15, "low", "ok")))
        snap["eligible_for_repositioning"] = False
        d = eligible_drivers(sim, sim.t, st.cfg.optimisation, st.cfg.battery)
        if not d.empty:
            elig = set(d[d.eligible].vehicle_id)
            snap["eligible_for_repositioning"] = snap.vehicle_id.isin(elig)
            reasons = dict(zip(d.vehicle_id, d.exclusion_reason))
            snap["eligibility_note"] = snap.vehicle_id.map(reasons).fillna("")
    meta = w.vehicles[["vehicle_id", "model", "commission_year", "home_zone_id"]]
    snap = snap.merge(meta, on="vehicle_id", how="left")
    return clean({"clock": lv.clock(), "vehicles": snap, "reserve_pct": reserve,
                  "energy_model": st.energy.info()})


@router.get("/vehicles/{vehicle_id}/telemetry")
def vehicle_telemetry(vehicle_id: str, days: int = 2):
    tele = pd.read_csv(DATA_DIR / "battery_telemetry.csv")
    t = tele[tele.vehicle_id == vehicle_id]
    if t.empty:
        raise HTTPException(404, "unknown vehicle")
    t = t.tail(days * 40)
    ch = pd.read_csv(DATA_DIR / "charging_sessions.csv")
    return clean({"vehicle_id": vehicle_id, "telemetry": t, "charging_sessions": ch[ch.vehicle_id == vehicle_id].tail(10),
                  "note": "From the synthetic history (data/synthetic)."})


class EnergyQuery(BaseModel):
    vehicle_id: str
    distance_km: float = Field(gt=0, le=60)
    congestion: float | None = Field(default=None, ge=1.0, le=3.0)
    passengers: int = Field(default=0, ge=0, le=3)
    soc_pct: float | None = Field(default=None, ge=0, le=100)


@router.post("/energy/predict")
def energy_predict(q: EnergyQuery):
    st, lv = S(), live()
    with lv.lock:
        sim = lv.sim
        idx = np.nonzero(sim.vehicle_ids == q.vehicle_id)[0]
        if not len(idx):
            raise HTTPException(404, "unknown vehicle")
        v = int(idx[0])
        cong = q.congestion or float(sim.ctx.congestion(sim.t, sim.zone[v]))
        soc = q.soc_pct if q.soc_pct is not None else sim.soc[v] * 100
        X = st.energy.build_features([q.vehicle_id], q.distance_km, cong, soc, sim.soh[v], sim.cap[v],
                                     sim.ctx.temp(sim.t), sim.ctx.rain(sim.t), q.passengers, int(q.passengers > 0))
    res = st.energy.assess(X, st.cfg.battery).iloc[0].to_dict()
    return clean({**res, "inputs": X.iloc[0].to_dict(), "reserve_pct": st.cfg.battery.min_reserve_pct,
                  "safety_margin": st.cfg.battery.energy_safety_margin, "model": st.energy.info()["model_name"]})


# ---------------------------------------------------------------- simulation control
class SimControl(BaseModel):
    action: str = Field(pattern="^(start|pause|resume|reset|speed|step)$")
    speed: int | None = None
    scenario: str | None = None
    strategy: str | None = Field(default=None, pattern="^(A|B|C|CH|C0)$")
    seed: int | None = None
    minutes: int | None = None


@router.get("/sim/state")
def sim_state():
    return clean(live().clock())


@router.post("/sim/control")
def sim_control(c: SimControl):
    lv = live()
    if c.action in ("start", "resume"):
        lv.start()
    elif c.action == "pause":
        lv.pause()
    elif c.action == "speed":
        if c.speed not in SPEEDS:
            raise HTTPException(400, f"speed must be one of {SPEEDS}")
        lv.speed = c.speed
    elif c.action == "reset":
        if c.scenario and c.scenario not in default_scenarios(S().world):
            raise HTTPException(400, "unknown scenario")
        was = lv.running
        lv.pause()
        lv.reset(c.scenario, c.strategy, c.seed)
        if was:
            lv.start()
    elif c.action == "step":
        lv.step_minutes(int(c.minutes or 15))
    return clean(lv.clock())


# ---------------------------------------------------------------- simulation lab & experiments
class LabRun(BaseModel):
    scenario: str = "weekday_normal"
    fleet_size: int = Field(200, ge=50, le=400)
    seed: int = Field(1, ge=0, le=99)
    strategies: list[str] = ["A", "B", "C"]


@router.post("/lab/run")
def lab_run(body: LabRun):
    st = S()
    if body.scenario not in default_scenarios(st.world):
        raise HTTPException(400, "unknown scenario")
    if body.fleet_size > len(st.world.vehicles):
        raise HTTPException(400, f"fleet_size can be at most {len(st.world.vehicles)} (the generated fleet)")
    job = st.start_job("lab", body.model_dump())
    return {"job_id": job["job_id"]}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, include_result: bool = False):
    st = get_state()
    job = st.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    out = {k: v for k, v in job.items() if k != "result"}
    if include_result:
        out["result"] = job["result"]
    return clean(out)


@router.get("/experiments/summary")
def experiments_summary():
    p = REPORTS_DIR / "experiment_results.csv"
    if not p.exists():
        return {"available": False, "message": "Run: python scripts/run_experiments.py"}
    df = pd.read_csv(p)
    from src.simulation.experiments import METRIC_INFO
    overall = df.groupby("strategy")[list(METRIC_INFO)].mean().round(3)
    by_sc = df.groupby(["scenario", "strategy"])[list(METRIC_INFO)].mean().round(3).reset_index()
    return clean({"available": True, "runs": len(df), "seeds": sorted(df.seed.unique().tolist()),
                  "scenarios": sorted(df.scenario.unique().tolist()), "overall": overall.reset_index(),
                  "by_scenario": by_sc, "metric_info": METRIC_INFO,
                  "generated_at": pd.Timestamp(p.stat().st_mtime, unit="s").isoformat()})


# ---------------------------------------------------------------- models
def _csv(path: Path):
    return clean(pd.read_csv(path)) if path.exists() else None


@router.get("/models")
def models():
    st = S()
    info = st.model_info()
    fi = {}
    for h, m in st.forecaster.a["models"].items():
        if hasattr(m, "feature_importances_"):
            imp = np.asarray(m.feature_importances_, dtype=float)
            fi[str(h)] = dict(zip(st.forecaster.a["feature_columns"], (imp / max(imp.sum(), 1e-9)).round(4)))
        elif hasattr(m, "coef_"):
            fi[str(h)] = {"note": "Linear model - coefficients", **dict(zip(st.forecaster.a["feature_columns"], np.round(m.coef_, 4)))}
    em = st.energy.a["model"]
    efi = dict(zip(st.energy.a["feature_columns"], np.round(em.feature_importances_ / max(em.feature_importances_.sum(), 1e-9), 4))) \
        if hasattr(em, "feature_importances_") else {}
    files = {p.name: {"bytes": p.stat().st_size, "modified": pd.Timestamp(p.stat().st_mtime, unit="s").isoformat()}
             for p in sorted(MODELS_DIR.glob("*")) if p.is_file()}
    return clean({"info": info, "demand_comparison": _csv(MODELS_DIR / "demand_model_comparison.csv"),
                  "energy_comparison": _csv(MODELS_DIR / "energy_model_comparison.csv"),
                  "demand_feature_importance": fi, "energy_feature_importance": efi, "files": files,
                  "dataset": st.world.manifest, "dataset_version": DATASET_VERSION})


@router.get("/models/demand/evaluation")
def demand_evaluation(horizon: int = 60, zone_id: str = "Z02"):
    """Actual vs predicted on the TEST period (last 7 days) - computed from the loaded model."""
    _check_h(horizon)
    st = S()
    key = ("demand", horizon, zone_id)
    if key not in st._eval_cache:
        from src.forecasting.features import FEATURE_COLUMNS, build_training_table
        from src.forecasting.models import HistoricalAverageModel, evaluate
        w = st.world
        if "table" not in st._eval_cache:
            df, _ = build_training_table(w.ctx.demand_counts, w.start, list(w.zones.zone_id), w.weather.rain_mm.values,
                                         w.weather.temperature_c.values, w.events, 28 * 96)
            st._eval_cache["table"] = df[df.slot >= (w.n_days - 7) * 96].reset_index(drop=True)
        te = st._eval_cache["table"].copy()
        # use the artifact's own historical profile so baseline & model see identical inputs
        sod = te.slot.values % 96
        wk = te.is_weekend.values
        te["hist_mean_15"] = st.forecaster.hist[te.zone_code.values, sod, wk]
        pred = np.clip(st.forecaster.a["models"][horizon].predict(te[FEATURE_COLUMNS]), 0, None)
        base = HistoricalAverageModel(horizon).predict(te)
        y = te[f"y_{horizon}"].values
        err = pred - y
        hist_counts, edges = np.histogram(err, bins=30)
        z = te.zone_id.values == zone_id
        series = pd.DataFrame({"time": te.timestamp.values[z], "actual": y[z], "predicted": pred[z].round(3),
                               "baseline": base[z].round(3)}).iloc[:96 * 2]
        by_zone = pd.DataFrame({"zone_id": te.zone_id, "y": y, "p": pred}).groupby("zone_id").apply(
            lambda g: pd.Series(evaluate(g.y, g.p)), include_groups=False).reset_index()
        st._eval_cache[key] = {"horizon": horizon, "zone_id": zone_id, "metrics": evaluate(y, pred),
                               "baseline_metrics": evaluate(y, base),
                               "series": series, "error_hist": {"counts": hist_counts, "edges": edges.round(2)},
                               "scatter": pd.DataFrame({"actual": y, "predicted": pred.round(2)}).sample(
                                   min(1500, len(y)), random_state=0),
                               "by_zone": by_zone, "model_name": st.forecaster.a["model_names"][horizon],
                               "test_period": f"last 7 days of the synthetic history"}
    return clean(st._eval_cache[key])


@router.get("/models/energy/evaluation")
def energy_evaluation():
    st = S()
    if "energy" not in st._eval_cache:
        from src.energy_prediction.model import prepare_energy_table
        from src.forecasting.models import evaluate
        df = prepare_energy_table(pd.read_csv(DATA_DIR / "trip_energy_log.csv"))
        te = df[df.start_ts >= df.start_ts.min().normalize() + pd.Timedelta(days=st.world.n_days - 7)]
        p = st.energy.predict_kwh(te)
        err = p - te.energy_kwh.values
        c, e = np.histogram(err, bins=30)
        st._eval_cache["energy"] = {"metrics": evaluate(te.energy_kwh, p), "model_name": st.energy.a.get("model_name"),
                                    "scatter": pd.DataFrame({"actual": te.energy_kwh.values, "predicted": p.round(4),
                                                             "distance_km": te.distance_km.values}).sample(1500, random_state=0),
                                    "error_hist": {"counts": c, "edges": e.round(4)}, "n_test_legs": len(te)}
    return clean(st._eval_cache["energy"])


@router.post("/models/reload")
def models_reload():
    st = S()
    st.reload_models(restart_live=True)
    return clean({"ok": True, "models": st.model_info()})


# ---------------------------------------------------------------- settings & data
@router.get("/settings")
def get_settings():
    return clean(S().settings())


@router.put("/settings")
def put_settings(patch: dict):
    return clean(S().update_settings(patch))


@router.get("/data/files")
def data_files():
    files = []
    for p in sorted(DATA_DIR.glob("*")):
        if p.is_file():
            files.append({"name": p.name, "bytes": p.stat().st_size,
                          "rows": S().world.manifest.get("rows", {}).get(p.name)})
    dd = PROJECT_ROOT / "DATA_DICTIONARY.md"
    return clean({"data_dir": str(DATA_DIR), "files": files, "data_label": DATA_LABEL,
                  "data_dictionary_available": dd.exists(), "manifest": S().world.manifest})


@router.get("/data/download/{name}")
def data_download(name: str):
    if name == "DATA_DICTIONARY.md":
        return FileResponse(PROJECT_ROOT / name, filename=name)
    p = (DATA_DIR / name).resolve()
    if p.parent != DATA_DIR.resolve() or not p.exists():
        raise HTTPException(404, "file not found")
    return FileResponse(p, filename=name)


class GenerateBody(BaseModel):
    days: int = Field(42, ge=14, le=60)
    fleet: int = Field(200, ge=50, le=400)
    seed: int = 42
    use_osrm: bool = True


@router.post("/data/generate")
def data_generate(body: GenerateBody):
    st = get_state()
    job = st.start_job("generate", body.model_dump())
    return {"job_id": job["job_id"], "message": "Generating synthetic data in the background (about 1-2 minutes)."}
