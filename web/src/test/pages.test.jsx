// Smoke test: every page renders with mocked API responses (no backend needed).
//   npm test
import { describe, it, expect, vi, beforeAll } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import { MemoryRouter, Routes, Route } from "react-router-dom";
import { ROUTES } from "../App";

const clock = { sim_minute: 0, time_label: "Wed 07 Oct 2026, 08:00", running: false, speed: 1, speeds: [1, 2], scenario: "weekday_normal",
  scenario_label: "Normal weekday", strategy: "C_demandflow_ai", strategy_label: "C - NURA DemandFlow AI", progress: 0.1, finished: false };
const zoneRow = { zone_id: "Z01", zone_name: "Guindy", forecast_demand: 5, effective_supply: 2, demand_gap: 3, status: "shortage",
  pred_15: 1, pred_30: 2, pred_60: 5, idle_available: 1, surplus_autos: 0 };
const kpis = { requests: 10, completed: 8, completion_rate_pct: 80, unserved: 1, avg_wait_min: 6, fleet_utilisation_pct: 30,
  avg_idle_min_per_driver_hour: 20, empty_km: 50, repositioning_moves: 2, driver_earnings_per_hour_inr: 40, battery_reserve_violations: 0, cancelled_by_customer: 1 };
const model = { source: "models/demand_forecaster.joblib", demo_mode: false, trained_at: "2026-12-14T10:00:00", model_names: { 15: "LR", 30: "LightGBM", 60: "XGBoost" }, metrics: {} };
const MOCK = {
  "/sim/state": clock,
  "/meta": { dataset_version: "synthetic-v1.0", models: { demand: model, energy: { demo_mode: false, model_name: "XGBoost", metrics: {} } }, n_vehicles: 200,
    scenarios: { weekday_normal: { label: "Normal weekday", date: "2026-10-07" } } },
  "/overview": { clock, data_label: "SYNTHETIC", fleet: { total: 200, on_shift: 60, available: 20, busy: 30, repositioning: 2, charging: 1, break: 3, offline: 140, by_status: {} },
    predicted_demand: { next_15_min: 10, next_30_min: 20, next_60_min: 40 }, shortage_zones: [zoneRow], n_shortage_zones: 1, n_surplus_zones: 2,
    active_recommendations: 1, recommendations_today: 3, recommendations_accepted: 2, kpis_today: kpis, timeline: [], horizon_min: 60 },
  "/experiments/summary": { available: false },
  "/zones": { geojson: { type: "FeatureCollection", features: [] }, zones: [], charging_hubs: [] },
  "/map": { clock, zones: [zoneRow], vehicles: [], recent_requests_heat: [], pending_moves: [], moving: [] },
  "/forecast": { clock, model, forecast: [zoneRow], recent_15min_counts: {} },
  "/models/demand/evaluation": { metrics: { MAE: 1, RMSE: 1, WAPE_pct: 40, Bias_pct: 0 }, baseline_metrics: { MAE: 1, RMSE: 1, WAPE_pct: 45, Bias_pct: 0 },
    series: [], scatter: [{ actual: 1, predicted: 1 }], error_hist: { counts: [1], edges: [0, 1] }, model_name: "XGBoost" },
  "/models/energy/evaluation": { metrics: { MAE: 0.01 }, scatter: [{ actual: 0.1, predicted: 0.1 }], error_hist: { counts: [1], edges: [0, 1] }, model_name: "XGBoost", n_test_legs: 10 },
  "/models": { info: { demand: model, energy: { demo_mode: false, model_name: "XGBoost", metrics: {}, trained_at: null } }, demand_comparison: [], energy_comparison: [],
    demand_feature_importance: {}, energy_feature_importance: {}, files: {}, dataset: {}, dataset_version: "synthetic-v1.0" },
  "/recommendations": { clock, recommendations: [], status_counts: {}, route_label: "NURA DEMAND ROUTE" },
  "/drivers/idle": { clock, drivers: [] },
  "/vehicles/": { telemetry: [], charging_sessions: [] },
  "/vehicles": { clock, vehicles: [], reserve_pct: 15, energy_model: {} },
  "/settings": { battery: { min_reserve_pct: 15, charge_trigger_pct: 25, energy_safety_margin: 0.15 },
    optimisation: { horizon_min: 60, max_reposition_km: 8, max_reposition_eta_min: 25, recommendation_ttl_min: 12, w_unserved: 30, w_distance: 1, w_energy: 2, w_eta: 0.1, w_move: 2, w_overflow: 4 },
    dispatch: { driver_accept_reposition_prob: 0.8, max_pickup_eta_min: 18 } },
  "/data/files": { data_dir: "data/synthetic", files: [], data_label: "SYNTHETIC" },
};

beforeAll(() => {
  globalThis.fetch = vi.fn(async (url) => {
    const path = String(url).replace(/^.*\/api/, "").split("?")[0];
    const key = Object.keys(MOCK).sort((a, b) => b.length - a.length).find((k) => path.startsWith(k));
    const body = key ? MOCK[key] : { telemetry: [] };
    return { ok: true, status: 200, statusText: "OK", text: async () => JSON.stringify(body) };
  });
  globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
});

describe("pages render", () => {
  for (const [path, Page] of ROUTES) {
    it(`renders ${path}`, async () => {
      render(<MemoryRouter initialEntries={[path]}><Routes><Route path={path} element={<Page />} /></Routes></MemoryRouter>);
      const h = await screen.findByRole("heading", { level: 1 }, { timeout: 4000 });
      expect(h).toBeTruthy();
      cleanup();
    });
  }
});
