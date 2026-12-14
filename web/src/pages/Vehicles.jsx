import { useEffect, useMemo, useState } from "react";
import { BatteryCharging, Calculator, AlertTriangle, Activity, Search } from "lucide-react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, LineChart, Line, ReferenceLine } from "recharts";
import { api, usePoll, fmt, fmt0, STATUS_COLORS } from "../lib/api";
import { Card, Loading, ErrorBox, PageHeader, Badge, Button, Table, SocBar, Kpi, chartTheme, Note } from "../components/ui";

const WARN_TONE = { ok: "good", low: "warn", "needs charge": "warn", "below reserve": "bad" };

export default function Vehicles() {
  const { data, error } = usePoll("/vehicles", 4000);
  const [q, setQ] = useState("");
  const [statusF, setStatusF] = useState("all");
  const [sel, setSel] = useState("NV001");
  const [calc, setCalc] = useState({ distance_km: 6, passengers: 0 });
  const [res, setRes] = useState(null);
  const [tele, setTele] = useState(null);

  useEffect(() => { api(`/vehicles/${sel}/telemetry?days=2`).then(setTele).catch(() => setTele(null)); }, [sel]);
  const runCalc = async () => {
    try { setRes(await api("/energy/predict", { method: "POST", body: { vehicle_id: sel, distance_km: Number(calc.distance_km), passengers: Number(calc.passengers) } })); }
    catch (e) { setRes({ error: e.message }); }
  };
  useEffect(() => { setRes(null); }, [sel]);

  const rows = useMemo(() => (data?.vehicles || []).filter((v) =>
    (statusF === "all" || v.status === statusF) && (!q || `${v.vehicle_id} ${v.driver_id} ${v.zone_id}`.toLowerCase().includes(q.toLowerCase())))
    .sort((a, b) => (a.status === "offline") - (b.status === "offline") || a.soc_pct - b.soc_pct), [data, q, statusF]);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const vs = data.vehicles;
  const onShift = vs.filter((v) => v.status !== "offline");
  const hist = Array.from({ length: 10 }, (_, i) => ({ bin: `${i * 10}-${i * 10 + 10}%`, autos: onShift.filter((v) => Math.min(9, Math.floor(v.soc_pct / 10)) === i).length }));
  const warn = vs.filter((v) => v.battery_warning !== "ok" && v.status !== "offline");
  const v = vs.find((x) => x.vehicle_id === sel);
  return (
    <div className="space-y-5">
      <PageHeader title="Vehicle & Battery Intelligence" subtitle={`Battery state of every auto, the energy model's prediction for a typical move, and who is eligible for repositioning. Reserve: ${data.reserve_pct}% (never planned below).`} />
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <Kpi label="On shift" value={fmt0(onShift.length)} sub={`of ${vs.length} autos`} />
        <Kpi label="Avg SOC (on shift)" value={fmt(onShift.reduce((a, b) => a + b.soc_pct, 0) / Math.max(onShift.length, 1))} unit="%" />
        <Kpi label="Avg SOH (fleet)" value={fmt(vs.reduce((a, b) => a + b.soh_pct, 0) / vs.length)} unit="%" />
        <Kpi label="Charging now" value={fmt0(vs.filter((x) => ["charging", "charge_queue", "to_charger"].includes(x.status)).length)} />
        <Kpi label="Battery warnings" value={fmt0(warn.length)} tone={warn.length ? "warn" : "good"} sub="low / needs charge / below reserve" />
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card title="Fleet" subtitle="Click a vehicle for its energy calculator and history" icon={BatteryCharging} className="xl:col-span-2"
          actions={<div className="flex gap-2">
            <div className="flex items-center gap-1.5 h-8 rounded-lg border border-line px-2"><Search size={13} className="text-faint" />
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="search" className="w-24 bg-transparent text-xs outline-none" /></div>
            <select value={statusF} onChange={(e) => setStatusF(e.target.value)} className="h-8 rounded-lg border border-line bg-panel px-2 text-xs">
              {["all", ...Object.keys(STATUS_COLORS)].map((s) => <option key={s} value={s}>{s}</option>)}</select></div>}>
          <Table rowKey="vehicle_id" rows={rows} maxHeight={520} dense onRowClick={(r) => setSel(r.vehicle_id)} selectedKey={sel} columns={[
            { key: "vehicle_id", label: "Vehicle" }, { key: "model", label: "Model", render: (r) => <span className="text-muted whitespace-nowrap">{r.model.split(" ")[0]}</span> },
            { key: "status", label: "Status", render: (r) => <span className="inline-flex items-center gap-1.5"><span className="h-2 w-2 rounded-full" style={{ background: STATUS_COLORS[r.status] }} />{r.status.replace("_", " ")}</span> },
            { key: "zone_id", label: "Zone" },
            { key: "soc_pct", label: "SOC", render: (r) => <SocBar value={r.soc_pct} reserve={data.reserve_pct} /> },
            { key: "soh_pct", label: "SOH", align: "right", render: (r) => `${fmt(r.soh_pct)}%` },
            { key: "kwh_per_5km_move", label: "kWh / 5 km", align: "right", render: (r) => fmt(r.kwh_per_5km_move, 2) },
            { key: "battery_warning", label: "Battery", render: (r) => <Badge tone={WARN_TONE[r.battery_warning]}>{r.battery_warning}</Badge> },
            { key: "eligible_for_repositioning", label: "Repositioning", render: (r) => r.eligible_for_repositioning ? <Badge tone="good">eligible</Badge> : <span className="text-[11px] text-faint">{r.status === "idle" ? (r.eligibility_note || "-") : "not idle"}</span> },
          ]} />
        </Card>
        <div className="space-y-4">
          <Card title={`Energy calculator · ${sel}`} subtitle={v ? `${v.model} · SOC ${fmt0(v.soc_pct)}% · SOH ${fmt(v.soh_pct)}% · zone ${v.zone_id}` : ""} icon={Calculator}>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1"><span className="text-muted">Distance (km)</span>
                <input type="number" min="0.5" max="60" step="0.5" value={calc.distance_km} onChange={(e) => setCalc({ ...calc, distance_km: e.target.value })}
                  className="w-full h-9 rounded-lg border border-line bg-white/[0.03] px-2 text-sm num" /></label>
              <label className="space-y-1"><span className="text-muted">Passengers</span>
                <select value={calc.passengers} onChange={(e) => setCalc({ ...calc, passengers: e.target.value })} className="w-full h-9 rounded-lg border border-line bg-panel px-2 text-sm">
                  {[0, 1, 2, 3].map((n) => <option key={n}>{n}</option>)}</select></label>
            </div>
            <Button variant="primary" className="mt-3 w-full" onClick={runCalc} icon={Calculator}>Predict energy</Button>
            {res && !res.error && (
              <div className="mt-4 space-y-2 text-sm">
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded-xl border border-line px-3 py-2"><div className="text-[11px] text-muted">Energy</div><div className="num font-semibold">{fmt(res.energy_kwh, 3)} kWh</div></div>
                  <div className="rounded-xl border border-line px-3 py-2"><div className="text-[11px] text-muted">Battery used</div><div className="num font-semibold">{fmt(res.battery_pct_used)}%</div></div>
                  <div className="rounded-xl border border-line px-3 py-2"><div className="text-[11px] text-muted">Battery after</div><div className="num font-semibold">{fmt(res.remaining_soc_pct)}%</div></div>
                  <div className="rounded-xl border border-line px-3 py-2"><div className="text-[11px] text-muted">Safe vs {res.reserve_pct}% reserve</div>
                    <div className="font-semibold">{res.is_safe ? <span className="text-emerald">Yes</span> : <span className="text-bad">No</span>}</div></div>
                </div>
                <p className="text-[11px] text-faint">Model: {res.model}. Safety check adds a {fmt0(res.safety_margin * 100)}% margin to the predicted energy. Uses current traffic in the vehicle's zone.</p>
              </div>
            )}
            {res?.error && <p className="mt-3 text-xs text-bad">{res.error}</p>}
          </Card>
          <Card title="SOC distribution" subtitle="Autos on shift" icon={Activity}>
            <div className="h-44">
              <ResponsiveContainer>
                <BarChart data={hist} margin={{ left: -25 }}>
                  <CartesianGrid {...chartTheme.grid} vertical={false} />
                  <XAxis dataKey="bin" {...chartTheme.axis} tick={{ fontSize: 9 }} />
                  <YAxis {...chartTheme.axis} />
                  <Tooltip {...chartTheme.tooltip} />
                  <Bar dataKey="autos" fill="#10b981" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      </div>
      <Card title={`Battery history · ${sel}`} subtitle="From battery_telemetry.csv (synthetic history, 30-minute readings)" icon={Activity}>
        {tele?.telemetry ? (
          <div className="h-56">
            <ResponsiveContainer>
              <LineChart data={tele.telemetry.map((r) => ({ ...r, t: r.timestamp.slice(5, 16) }))} margin={{ left: -15, right: 10 }}>
                <CartesianGrid {...chartTheme.grid} vertical={false} />
                <XAxis dataKey="t" {...chartTheme.axis} minTickGap={40} />
                <YAxis domain={[0, 100]} {...chartTheme.axis} />
                <Tooltip {...chartTheme.tooltip} />
                <ReferenceLine y={data.reserve_pct} stroke="#ef4444" strokeDasharray="4 4" label={{ value: "reserve", fill: "#ef4444", fontSize: 10 }} />
                <Line dataKey="soc_pct" stroke="#10b981" dot={false} strokeWidth={2} name="SOC %" />
                <Line dataKey="battery_temp_c" stroke="#f59e0b" dot={false} strokeWidth={1} name="battery °C" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : <Loading />}
      </Card>
      {warn.length > 0 && <Note tone="warn"><AlertTriangle size={12} className="inline mr-1" />{warn.length} on-shift autos have a battery warning. Autos below {data.reserve_pct + 12}% are never sent on repositioning moves; below the charge trigger they drive to the nearest hub automatically.</Note>}
    </div>
  );
}
