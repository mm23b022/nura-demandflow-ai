import { useEffect, useRef, useState } from "react";
import { FlaskConical, Play, Pause, BarChart3, Film, Table2 } from "lucide-react";
import { MapContainer, TileLayer, CircleMarker } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend, LineChart, Line } from "recharts";
import { api, usePoll, fmt, fmt0, STRATEGY_COLORS, STRATEGY_SHORT } from "../lib/api";
import { Card, Loading, PageHeader, Button, Table, chartTheme, Note } from "../components/ui";
import { CHENNAI, TILE } from "../components/ZoneMap";

const STATUS_COLS = ["#475569", "#10b981", "#60a5fa", "#3b82f6", "#34d399", "#f59e0b", "#f59e0b", "#fbbf24", "#a78bfa"];
const METRICS = [
  ["unserved", "Unserved requests", "lower"], ["completion_rate_pct", "Completed bookings %", "higher"],
  ["avg_wait_min", "Avg customer wait (min)", "lower"], ["fleet_utilisation_pct", "Fleet utilisation %", "higher"],
  ["avg_idle_min_per_driver_hour", "Idle min / driver-hour", "lower"], ["empty_km", "Empty km", "lower"],
  ["reposition_energy_kwh", "Repositioning kWh", "lower"], ["driver_earnings_per_hour_inr", "Driver ₹ / hour", "higher"],
  ["battery_reserve_violations", "Reserve violations", "lower"], ["unnecessary_moves", "Unnecessary moves", "lower"],
  ["repositioning_moves", "Repositioning moves", "-"],
];

function Playback({ result }) {
  const keys = Object.keys(result.strategies);
  const n = result.strategies[keys[0]].frames.length;
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const timer = useRef(null);
  useEffect(() => {
    if (!playing) return;
    timer.current = setInterval(() => setI((x) => (x + 1 >= n ? (setPlaying(false), x) : x + 1)), 350);
    return () => clearInterval(timer.current);
  }, [playing, n]);
  const minute = result.strategies[keys[0]].frames[i]?.minute || 0;
  const hh = Math.floor((minute % 1440) / 60), mm = minute % 60;
  return (
    <Card title="Live movement of simulated autos" subtitle="Same demand, same fleet - only the repositioning strategy differs. Positions every 10 simulated minutes." icon={Film}
      actions={<><Button size="sm" icon={playing ? Pause : Play} onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</Button>
        <span className="num text-sm w-12 text-right">{String(hh).padStart(2, "0")}:{String(mm).padStart(2, "0")}</span></>}>
      <input type="range" min={0} max={n - 1} value={i} onChange={(e) => setI(Number(e.target.value))} className="w-full accent-emerald mb-3" />
      <div className={`grid gap-3 grid-cols-1 ${keys.length > 2 ? "lg:grid-cols-3" : "lg:grid-cols-2"}`}>
        {keys.map((k) => {
          const f = result.strategies[k].frames[i];
          const s = result.strategies[k].series.filter((x) => x.minute <= minute).slice(-1)[0];
          return (
            <div key={k} className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium" style={{ color: STRATEGY_COLORS[k] }}>{STRATEGY_SHORT[k] || k}</span>
                <span className="text-muted num">served {fmt0(s?.completed_cum)} · unserved {fmt0(s?.unserved_cum)}</span>
              </div>
              <div className="h-72 rounded-xl overflow-hidden border border-line">
                <MapContainer center={CHENNAI} zoom={10.5} zoomSnap={0.5} style={{ height: "100%" }} preferCanvas zoomControl={false} attributionControl={false}>
                  <TileLayer url={TILE} className="dark-tiles" />
                  {f && f.lat.map((la, j) => (
                    <CircleMarker key={j} center={[la, f.lon[j]]} radius={3} pathOptions={{ stroke: false, fillColor: STATUS_COLS[f.status[j]], fillOpacity: 0.95 }} />
                  ))}
                </MapContainer>
              </div>
            </div>
          );
        })}
      </div>
      <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-muted">
        {[["idle", 1], ["to pickup", 2], ["on trip", 3], ["repositioning", 4], ["charging", 7], ["break", 8]].map(([l, c]) => (
          <span key={l} className="inline-flex items-center gap-1.5"><span className="h-2 w-2 rounded-full" style={{ background: STATUS_COLS[c] }} />{l}</span>))}
        <span>Map data © OpenStreetMap contributors</span>
      </div>
    </Card>
  );
}

export default function SimLab() {
  const { data: meta } = usePoll("/meta", 0);
  const { data: summary } = usePoll("/experiments/summary", 0);
  const [form, setForm] = useState({ scenario: "weekday_normal", fleet_size: 200, seed: 1, strategies: ["A", "B", "C"] });
  const [job, setJob] = useState(null);
  const [result, setResult] = useState(null);
  const [metric, setMetric] = useState("unserved");

  useEffect(() => {
    if (!job || job.status === "done" || job.status === "error") return;
    const id = setInterval(async () => {
      const j = await api(`/jobs/${job.job_id}`);
      setJob(j);
      if (j.status === "done") setResult((await api(`/jobs/${job.job_id}?include_result=true`)).result);
    }, 1200);
    return () => clearInterval(id);
  }, [job]);

  const run = async () => {
    setResult(null);
    const r = await api("/lab/run", { method: "POST", body: { ...form, fleet_size: Number(form.fleet_size), seed: Number(form.seed) } });
    setJob({ job_id: r.job_id, status: "queued", progress: 0 });
  };
  const toggle = (s) => setForm({ ...form, strategies: form.strategies.includes(s) ? form.strategies.filter((x) => x !== s) : [...form.strategies, s].sort() });
  if (!meta) return <Loading />;
  const resRows = result ? METRICS.map(([k, l, b]) => ({ metric: l, better: b, ...Object.fromEntries(Object.entries(result.strategies).map(([s, v]) => [s, v.metrics[k]])) })) : [];
  const sumByScenario = summary?.available ? Object.values(summary.by_scenario.reduce((acc, r) => {
    acc[r.scenario] = acc[r.scenario] || { scenario: r.scenario.replace("_", " ") };
    acc[r.scenario][r.strategy] = r[metric];
    return acc;
  }, {})) : [];
  const strategiesInSummary = summary?.available ? Object.keys(STRATEGY_COLORS).filter((s) => summary.by_scenario.some((r) => r.strategy === s)) : [];
  return (
    <div className="space-y-5">
      <PageHeader title="Simulation Lab" subtitle="Run the same simulated day under different strategies and compare. All numbers below come from actual simulation runs." />
      <Card title="New comparison run" icon={FlaskConical}>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3 items-end text-xs">
          <label className="space-y-1 md:col-span-2"><span className="text-muted">Demand scenario</span>
            <select value={form.scenario} onChange={(e) => setForm({ ...form, scenario: e.target.value })} className="w-full h-9 rounded-lg border border-line bg-panel px-2 text-sm">
              {Object.entries(meta.scenarios).map(([k, s]) => <option key={k} value={k}>{s.label} ({s.date})</option>)}</select></label>
          <label className="space-y-1"><span className="text-muted">Fleet size</span>
            <input type="number" min={50} max={meta.n_vehicles} step={10} value={form.fleet_size} onChange={(e) => setForm({ ...form, fleet_size: e.target.value })}
              className="w-full h-9 rounded-lg border border-line bg-white/[0.03] px-2 text-sm num" /></label>
          <label className="space-y-1"><span className="text-muted">Random seed</span>
            <input type="number" min={0} max={99} value={form.seed} onChange={(e) => setForm({ ...form, seed: e.target.value })}
              className="w-full h-9 rounded-lg border border-line bg-white/[0.03] px-2 text-sm num" /></label>
          <Button variant="primary" icon={Play} onClick={run} disabled={job && !["done", "error"].includes(job.status) || !form.strategies.length}>Run simulation</Button>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          {[["A", "A · No repositioning"], ["B", "B · Reactive heuristic"], ["C", "C · DemandFlow AI"], ["C0", "C0 · no forecast (ablation)"], ["CH", "CH · hist-avg forecast (ablation)"]].map(([s, l]) => (
            <button key={s} onClick={() => toggle(s)} className={`h-8 px-3 rounded-lg border text-xs ${form.strategies.includes(s) ? "border-emerald/40 bg-emerald/10 text-emerald" : "border-line text-muted"}`}>{l}</button>))}
        </div>
        {job && job.status !== "done" && (
          <div className="mt-4">
            <div className="flex justify-between text-xs text-muted mb-1"><span>{job.status === "error" ? "Error" : "Simulating 05:00 - 24:00, minute by minute…"}</span><span className="num">{fmt0((job.progress || 0) * 100)}%</span></div>
            <div className="h-1.5 rounded-full bg-white/5 overflow-hidden"><div className="h-full bg-emerald transition-all" style={{ width: `${(job.progress || 0) * 100}%` }} /></div>
            {job.status === "error" && <pre className="mt-2 text-[11px] text-bad whitespace-pre-wrap">{job.message}</pre>}
          </div>
        )}
      </Card>

      {result && (
        <>
          <Card title={`Results · ${result.scenario_label} · ${result.date}`} subtitle={`${result.fleet_size} autos · seed ${result.seed}`} icon={Table2}>
            <Table rowKey="metric" dense maxHeight={460} rows={resRows} columns={[
              { key: "metric", label: "Metric" }, { key: "better", label: "Better", render: (r) => <span className="text-muted">{r.better}</span> },
              ...Object.keys(result.strategies).map((s) => ({ key: s, label: <span style={{ color: STRATEGY_COLORS[s] }}>{STRATEGY_SHORT[s] || s}</span>, align: "right", render: (r) => (Number.isInteger(r[s]) ? fmt0(r[s]) : fmt(r[s], 1)) })),
            ]} />
          </Card>
          <Card title="Cumulative unserved requests through the day" icon={BarChart3}>
            <div className="h-64">
              <ResponsiveContainer>
                <LineChart margin={{ left: -10, right: 10 }}>
                  <CartesianGrid {...chartTheme.grid} vertical={false} />
                  <XAxis dataKey="minute" type="number" domain={["dataMin", "dataMax"]} {...chartTheme.axis}
                    tickFormatter={(m) => `${String(Math.floor((m % 1440) / 60)).padStart(2, "0")}:00`} />
                  <YAxis {...chartTheme.axis} />
                  <Tooltip {...chartTheme.tooltip} labelFormatter={(m) => `${String(Math.floor((m % 1440) / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {Object.entries(result.strategies).map(([s, v]) => (
                    <Line key={s} data={v.series} dataKey="unserved_cum" name={STRATEGY_SHORT[s] || s} stroke={STRATEGY_COLORS[s]} dot={false} strokeWidth={2} />))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Playback result={result} />
        </>
      )}

      <Card title="Full experiment (all scenarios and seeds)" icon={BarChart3}
        subtitle={summary?.available ? `${summary.runs} simulated days · scenarios: ${summary.scenarios.join(", ")} · seeds ${summary.seeds.join(", ")} · from reports/experiment_results.csv` : "Not run yet"}
        actions={summary?.available && <select value={metric} onChange={(e) => setMetric(e.target.value)} className="h-8 rounded-lg border border-line bg-panel px-2 text-xs">
          {METRICS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>}>
        {!summary?.available ? <Note>Run <code>python scripts/run_experiments.py</code> to produce the multi-scenario comparison.</Note> : (
          <div className="h-72">
            <ResponsiveContainer>
              <BarChart data={sumByScenario} margin={{ left: -10 }}>
                <CartesianGrid {...chartTheme.grid} vertical={false} />
                <XAxis dataKey="scenario" {...chartTheme.axis} />
                <YAxis {...chartTheme.axis} />
                <Tooltip {...chartTheme.tooltip} formatter={(v) => fmt(v, 2)} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {strategiesInSummary.map((s) => <Bar key={s} dataKey={s} name={STRATEGY_SHORT[s] || s} fill={STRATEGY_COLORS[s]} radius={[3, 3, 0, 0]} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>
    </div>
  );
}
