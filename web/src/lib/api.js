import { useEffect, useRef, useState, useCallback } from "react";

export const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/+$/, "");

export async function api(path, opts = {}) {
  const res = await fetch(`${API_BASE}/api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) throw new Error((data && (data.detail?.[0]?.msg || data.detail)) || res.statusText);
  return data;
}

/** Fetch `path` and refresh every `intervalMs` (0 = once). Returns {data, error, loading, reload}. */
export function usePoll(path, intervalMs = 0, deps = []) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const alive = useRef(true);
  const load = useCallback(async () => {
    if (!path) return;
    try {
      const d = await api(path);
      if (alive.current) { setData(d); setError(null); }
    } catch (e) {
      if (alive.current) setError(e.message);
    } finally {
      if (alive.current) setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, ...deps]);
  useEffect(() => {
    alive.current = true;
    setLoading(true);
    load();
    if (!intervalMs) return () => { alive.current = false; };
    const id = setInterval(load, intervalMs);
    return () => { alive.current = false; clearInterval(id); };
  }, [load, intervalMs]);
  return { data, error, loading, reload: load };
}

export const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: d, minimumFractionDigits: d }));
export const fmt0 = (v) => fmt(v, 0);

export const STATUS_COLORS = {
  idle: "#10b981", to_pickup: "#60a5fa", on_trip: "#3b82f6", repositioning: "#34d399",
  to_charger: "#f59e0b", charge_queue: "#f59e0b", charging: "#fbbf24", break: "#a78bfa", offline: "#475569",
};
export const STRATEGY_COLORS = {
  A_no_repositioning: "#8a9099", B_reactive_heuristic: "#d9a441", C_demandflow_ai: "#10b981",
  C0_optimiser_no_forecast: "#5b8def", CH_optimiser_hist_avg_forecast: "#9b7bd9",
};
export const STRATEGY_SHORT = {
  A_no_repositioning: "A · No repositioning", B_reactive_heuristic: "B · Reactive heuristic",
  C_demandflow_ai: "C · DemandFlow AI", C0_optimiser_no_forecast: "C0 · No forecast",
  CH_optimiser_hist_avg_forecast: "CH · Hist-avg forecast",
};
export const ZONE_STATUS_COLORS = { shortage: "#ef4444", surplus: "#10b981", balanced: "#64748b" };
