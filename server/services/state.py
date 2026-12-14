"""
Application state shared by all API routes:

- the loaded synthetic world (data/synthetic)
- the ML artifacts (models/*.joblib), or clearly labelled demo baselines
- one LIVE simulation that drives the operations pages (runs in a background thread)
- background jobs: Simulation Lab comparisons and dataset regeneration
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import asdict

import numpy as np
import pandas as pd

from src.config import DATA_DIR, MODELS_DIR, get_config
from src.data_processing.loader import load_world
from src.energy_prediction.model import EnergyPredictor
from src.forecasting.models import DemandForecaster
from src.optimisation.strategies import make_strategy
from src.simulation.engine import STATUS_NAMES, FleetSimulator
from src.simulation.experiments import (default_scenarios, fleet_for, load_lambda, scenario_requests)

SPEEDS = [1, 2, 5, 15, 30, 60]          # simulated minutes per real second


class LiveSimulation:
    """A FleetSimulator stepping in a background thread with pause / speed controls."""

    def __init__(self, app: "AppState"):
        self.app = app
        self.lock = threading.RLock()
        self.sim: FleetSimulator | None = None
        self.running = False
        self.speed = 1
        self.scenario_key = "weekday_normal"
        self.strategy_code = "C"
        self.seed = 1
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def reset(self, scenario_key=None, strategy_code=None, seed=None, warm_until_hour: float = 7.5):
        w = self.app.world
        with self.lock:
            self.scenario_key = scenario_key or self.scenario_key
            self.strategy_code = strategy_code or self.strategy_code
            self.seed = seed or self.seed
            sc = default_scenarios(w)[self.scenario_key]
            req = scenario_requests(w, sc, self.seed, load_lambda())
            veh = fleet_for(w, sc, self.seed)
            strat = make_strategy(self.strategy_code, self.app.forecaster, self.app.energy,
                                  DemandForecaster.baseline(w) if self.strategy_code == "CH" else None)
            self.scenario = sc
            self.sim = FleetSimulator(w.ctx, veh, w.shifts, req, sc.day * 1440 + sc.start_hour * 60,
                                      (sc.day + 1) * 1440, strategy=strat, seed=1000 + self.seed, manual_mode=True)
            # fast-forward so the dashboard opens on a busy morning
            self.sim.run(until=sc.day * 1440 + int(warm_until_hour * 60))

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        self.running = True

    def pause(self):
        self.running = False

    def shutdown(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            if self.running and self.sim is not None:
                with self.lock:
                    if self.sim.t < self.sim.t1:
                        self.sim.step()
                    else:
                        self.running = False
                time.sleep(1.0 / max(self.speed, 0.1))
            else:
                time.sleep(0.2)

    def step_minutes(self, minutes: int):
        with self.lock:
            self.sim.run(until=self.sim.t + minutes)

    # ---------------- read helpers ----------------
    def clock(self) -> dict:
        s = self.sim
        ts = s.ctx.start + pd.Timedelta(minutes=s.t)
        return {"sim_minute": int(s.t), "sim_time": ts.isoformat(), "time_label": ts.strftime("%a %d %b %Y, %H:%M"),
                "running": self.running, "speed": self.speed, "speeds": SPEEDS, "scenario": self.scenario_key,
                "scenario_label": self.scenario.label, "strategy": self.sim.strategy.name,
                "strategy_label": self.sim.strategy.label, "seed": self.seed,
                "progress": round((s.t - s.t0) / max(s.t1 - s.t0, 1), 4), "finished": s.t >= s.t1}


class AppState:
    def __init__(self):
        self.cfg = get_config()
        self.lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.world = None
        self.load_error = None
        self.live = LiveSimulation(self)
        self.reload()

    # ------------------------------------------------------------------ loading
    def reload(self, restart_live=True):
        try:
            self.world = load_world(DATA_DIR, self.cfg)
            self.load_error = None
        except Exception as exc:  # dataset missing -> API returns a clear message
            self.world = None
            self.load_error = str(exc)
            return
        self.reload_models(restart_live=restart_live)

    def reload_models(self, restart_live=True):
        """(Re)load model artifacts from models/. Call after retraining in Jupyter."""
        w = self.world
        self.forecaster = DemandForecaster.load(MODELS_DIR / "demand_forecaster.joblib", world=w)
        self.energy = EnergyPredictor.load(MODELS_DIR / "energy_model.joblib")
        self._eval_cache = {}
        if restart_live:
            was_running = self.live.running
            self.live.reset()
            if was_running or self.live._thread is None:
                self.live.start()

    def model_info(self) -> dict:
        return {"demand": self.forecaster.info(), "energy": self.energy.info()}

    # ------------------------------------------------------------------ settings
    def settings(self) -> dict:
        return asdict(self.cfg)

    def update_settings(self, patch: dict) -> dict:
        allowed = {"battery": {"min_reserve_pct", "charge_trigger_pct", "energy_safety_margin"},
                   "optimisation": {"horizon_min", "max_reposition_km", "max_reposition_eta_min", "w_unserved",
                                    "w_distance", "w_energy", "w_eta", "w_move", "w_overflow",
                                    "recommendation_ttl_min", "min_idle_min_before_move", "solver_time_limit_s"},
                   "dispatch": {"driver_accept_reposition_prob", "max_pickup_eta_min"}}
        with self.live.lock:
            for section, fields in patch.items():
                if section not in allowed:
                    continue
                obj = getattr(self.cfg, section)
                for k, v in fields.items():
                    if k in allowed[section]:
                        cur = getattr(obj, k)
                        setattr(obj, k, type(cur)(v))
            if self.cfg.optimisation.horizon_min not in (15, 30, 60):
                self.cfg.optimisation.horizon_min = 60
        return self.settings()

    # ------------------------------------------------------------------ jobs
    def new_job(self, kind: str, params: dict) -> dict:
        jid = uuid.uuid4().hex[:10]
        job = {"job_id": jid, "kind": kind, "params": params, "status": "queued", "progress": 0.0,
               "message": "", "created": time.time(), "result": None}
        self.jobs[jid] = job
        return job

    def run_lab(self, job: dict):
        """Run several strategies on the same scenario and record metrics + movement frames."""
        try:
            job["status"] = "running"
            p = job["params"]
            w = self.world
            sc = default_scenarios(w)[p.get("scenario", "weekday_normal")]
            fleet = int(p.get("fleet_size", len(w.vehicles)))
            sc.fleet_scale = min(1.0, fleet / len(w.vehicles))
            seed = int(p.get("seed", 1))
            strategies = p.get("strategies", ["A", "B", "C"])
            frame_every = int(p.get("frame_every_min", 10))
            req = scenario_requests(w, sc, seed, load_lambda())
            veh = fleet_for(w, sc, seed)
            out = {"scenario": sc.key, "scenario_label": sc.label, "fleet_size": len(veh), "seed": seed,
                   "date": str((w.start + pd.Timedelta(days=sc.day)).date()), "strategies": {}}
            total = len(strategies)
            for i, code in enumerate(strategies):
                strat = make_strategy(code, self.forecaster, self.energy,
                                      DemandForecaster.baseline(w) if code == "CH" else None)
                sim = FleetSimulator(w.ctx, veh, w.shifts, req, sc.day * 1440 + sc.start_hour * 60,
                                     (sc.day + 1) * 1440, strategy=strat, seed=1000 + seed)
                frames, series = [], []
                while sim.t < sim.t1:
                    sim.step()
                    if (sim.t - sim.t0) % frame_every == 0:
                        on = sim.status != 0
                        frames.append({"minute": int(sim.t), "lat": np.round(sim.lat[on], 5).tolist(),
                                       "lon": np.round(sim.lon[on], 5).tolist(),
                                       "status": sim.status[on].astype(int).tolist()})
                    if (sim.t - sim.t0) % 15 == 0:
                        st = np.bincount(sim.status, minlength=9)
                        done = sim.r_status[:np.searchsorted(sim.r_minute, sim.t)]
                        series.append({"minute": int(sim.t), "idle": int(st[1]), "busy": int(st[2] + st[3]),
                                       "repositioning": int(st[4]),
                                       "unserved_cum": int(np.isin(done, ["unserved_no_vehicle", "rejected_by_drivers"]).sum()),
                                       "completed_cum": int((done == "completed").sum())})
                    job["progress"] = round((i + (sim.t - sim.t0) / (sim.t1 - sim.t0)) / total, 3)
                out["strategies"][strat.name] = {"label": strat.label, "metrics": sim.metrics(), "frames": frames,
                                                 "series": series}
            out["status_names"] = STATUS_NAMES
            job["result"] = out
            job["status"] = "done"
            job["progress"] = 1.0
        except Exception as exc:
            job["status"] = "error"
            job["message"] = f"{exc}\n{traceback.format_exc()[-1500:]}"

    def run_generate(self, job: dict):
        try:
            from src.data_generation.generate import generate_dataset
            job["status"] = "running"
            p = job["params"]
            cfg = get_config()
            cfg.generator.n_days = int(p.get("days", cfg.generator.n_days))
            cfg.generator.n_vehicles = int(p.get("fleet", cfg.generator.n_vehicles))
            cfg.generator.seed = int(p.get("seed", cfg.generator.seed))
            logs = []
            self.live.pause()
            manifest = generate_dataset(DATA_DIR, cfg, use_osrm=bool(p.get("use_osrm", True)),
                                        log=lambda m: (logs.append(m), job.update(message=m)))
            self.reload()
            job["result"] = {"manifest": manifest, "log": logs,
                             "note": "Data regenerated. Retrain the models in Jupyter (notebooks 02 and 03) so they "
                                     "match the new data, then press 'Reload models'."}
            job["status"] = "done"
            job["progress"] = 1.0
        except Exception as exc:
            job["status"] = "error"
            job["message"] = f"{exc}\n{traceback.format_exc()[-1500:]}"

    def start_job(self, kind: str, params: dict) -> dict:
        job = self.new_job(kind, params)
        target = {"lab": self.run_lab, "generate": self.run_generate}[kind]
        threading.Thread(target=target, args=(job,), daemon=True).start()
        return job


_STATE: AppState | None = None


def get_state() -> AppState:
    global _STATE
    if _STATE is None:
        _STATE = AppState()
    return _STATE
