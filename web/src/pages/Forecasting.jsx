import { useState } from "react";
import { TrendingUp, BarChart3, Sigma, LineChart as LineIcon } from "lucide-react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, LineChart, Line, Legend, ErrorBar, Cell } from "recharts";
import { usePoll, fmt } from "../lib/api";
import { Card, Loading, ErrorBox, PageHeader, Segmented, Table, chartTheme, Badge, Note } from "../components/ui";

export default function Forecasting() {
  const [h, setH] = useState(60);
  const [zone, setZone] = useState("Z02");
  const { data, error } = usePoll("/forecast", 5000);
  const { data: ev } = usePoll(`/models/demand/evaluation?horizon=${h}&zone_id=${zone}`, 0, [h, zone]);
  const { data: models } = usePoll("/models", 0);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const rows = data.forecast.map((r) => ({ ...r, err: r[`p90_${h}`] !== undefined ? [r[`pred_${h}`] - r[`p10_${h}`], r[`p90_${h}`] - r[`pred_${h}`]] : undefined }))
    .sort((a, b) => b[`pred_${h}`] - a[`pred_${h}`]);
  const imp = models?.demand_feature_importance?.[String(h)] || {};
  const impRows = Object.entries(imp).filter(([k]) => k !== "note").map(([k, v]) => ({ feature: k, value: Math.abs(v) })).sort((a, b) => b.value - a.value).slice(0, 12);
  const m = data.model;
  const metrics = m.metrics?.[String(h)] || m.metrics?.[h];
  return (
    <div className="space-y-5">
      <PageHeader title="Demand Forecasting" subtitle="Predicted booking requests for every zone in the next 15, 30 and 60 minutes, made at the current simulated time using only past data.">
        <Segmented value={h} onChange={setH} options={[{ value: 15, label: "15 min" }, { value: 30, label: "30 min" }, { value: 60, label: "60 min" }]} />
      </PageHeader>
      <div className="flex flex-wrap gap-2">
        <Badge tone={m.demo_mode ? "info" : "good"}>{m.demo_mode ? "DEMO MODE - historical-average baseline" : `Model: ${m.model_names[String(h)]}`}</Badge>
        {m.trained_at && <Badge>trained {m.trained_at.replace("T", " ")}</Badge>}
        {metrics?.test && <Badge>test WAPE {fmt(metrics.test.WAPE_pct)}% · baseline {fmt(metrics.test_baseline?.WAPE_pct)}%</Badge>}
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card title={`Forecast by zone - next ${h} min`} subtitle={`At ${data.clock.time_label}. Whiskers: P10-P90 range`} icon={BarChart3} className="xl:col-span-2">
          <div className="h-80">
            <ResponsiveContainer>
              <BarChart data={rows} margin={{ left: -10, right: 5, bottom: 40 }}>
                <CartesianGrid {...chartTheme.grid} vertical={false} />
                <XAxis dataKey="zone_name" {...chartTheme.axis} angle={-40} textAnchor="end" interval={0} height={60} />
                <YAxis {...chartTheme.axis} />
                <Tooltip {...chartTheme.tooltip} formatter={(v) => fmt(v, 2)} />
                <Bar dataKey={`pred_${h}`} name="predicted requests" radius={[4, 4, 0, 0]}>
                  {rows.map((r, i) => <Cell key={i} fill={i < 3 ? "#10b981" : "#0b7a56"} />)}
                  {rows[0]?.err && <ErrorBar dataKey="err" stroke="#94a3a0" width={4} />}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="All horizons" subtitle="Requests expected per zone" icon={TrendingUp}>
          <Table maxHeight={330} dense rowKey="zone_id" columns={[
            { key: "zone_name", label: "Zone" },
            { key: "pred_15", label: "15m", align: "right", render: (r) => fmt(r.pred_15) },
            { key: "pred_30", label: "30m", align: "right", render: (r) => fmt(r.pred_30) },
            { key: "pred_60", label: "60m", align: "right", render: (r) => fmt(r.pred_60) },
          ]} rows={[...data.forecast].sort((a, b) => b.pred_60 - a.pred_60)} />
        </Card>
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card title="Historical vs predicted (test period)" icon={LineIcon} className="xl:col-span-2"
          subtitle={ev ? `${ev.model_name} vs actual requests in the next ${h} min, first 2 test days` : "Loading…"}
          actions={<select value={zone} onChange={(e) => setZone(e.target.value)} className="h-8 rounded-lg border border-line bg-panel px-2 text-xs">
            {data.forecast.map((z) => <option key={z.zone_id} value={z.zone_id}>{z.zone_name}</option>)}
          </select>}>
          {ev ? (
            <div className="h-72">
              <ResponsiveContainer>
                <LineChart data={ev.series.map((r) => ({ ...r, t: r.time.slice(5, 16).replace("T", " ") }))} margin={{ left: -15, right: 5 }}>
                  <CartesianGrid {...chartTheme.grid} vertical={false} />
                  <XAxis dataKey="t" {...chartTheme.axis} minTickGap={50} />
                  <YAxis {...chartTheme.axis} />
                  <Tooltip {...chartTheme.tooltip} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line dataKey="actual" stroke="#cbd5d1" dot={false} strokeWidth={1} />
                  <Line dataKey="predicted" stroke="#10b981" dot={false} strokeWidth={2.2} />
                  <Line dataKey="baseline" stroke="#f59e0b" dot={false} strokeWidth={1.2} strokeDasharray="4 4" name="historical average" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : <Loading />}
        </Card>
        <Card title="Feature importance" subtitle={`${h}-minute model`} icon={Sigma}>
          {impRows.length ? (
            <div className="h-72">
              <ResponsiveContainer>
                <BarChart data={impRows} layout="vertical" margin={{ left: 40 }}>
                  <XAxis type="number" {...chartTheme.axis} hide />
                  <YAxis type="category" dataKey="feature" {...chartTheme.axis} width={120} interval={0} tick={{ fontSize: 10 }} />
                  <Tooltip {...chartTheme.tooltip} formatter={(v) => fmt(v, 3)} />
                  <Bar dataKey="value" fill="#10b981" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : <Note>Feature importance is not available for this model type.</Note>}
          {imp.note && <p className="mt-2 text-[11px] text-faint">{imp.note} (absolute values)</p>}
        </Card>
      </div>
      {ev && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          {[["MAE", ev.metrics.MAE, ev.baseline_metrics.MAE, ""], ["RMSE", ev.metrics.RMSE, ev.baseline_metrics.RMSE, ""],
            ["WAPE", ev.metrics.WAPE_pct, ev.baseline_metrics.WAPE_pct, "%"], ["Bias", ev.metrics.Bias_pct, ev.baseline_metrics.Bias_pct, "%"]].map(([n, a, b, u]) => (
            <div key={n} className="rounded-2xl border border-line bg-panel px-4 py-3">
              <div className="text-[11px] uppercase tracking-wider text-muted">{n} · test, {h} min</div>
              <div className="mt-1 text-xl font-semibold num">{fmt(a, 3)}{u}</div>
              <div className="text-xs text-muted">baseline {fmt(b, 3)}{u}</div>
            </div>
          ))}
        </div>
      )}
      <Note>With about one request per zone per 15 minutes, much of the remaining error is pure chance (see the "noise floor" in notebook 02). Forecasts become more useful at 60 minutes, which is why repositioning uses the 60-minute forecast.</Note>
    </div>
  );
}
