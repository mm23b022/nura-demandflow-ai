import { useState } from "react";
import { Gauge, ScatterChart as ScatterIcon, BarChart3, FileBox, Database, Zap } from "lucide-react";
import { ResponsiveContainer, ScatterChart, Scatter, XAxis, YAxis, Tooltip, CartesianGrid, BarChart, Bar, ReferenceLine } from "recharts";
import { usePoll, fmt, fmt0 } from "../lib/api";
import { Card, Loading, ErrorBox, PageHeader, Segmented, Table, chartTheme, Badge, Note } from "../components/ui";

function Hist({ h, color = "#10b981" }) {
  const data = h.counts.map((c, i) => ({ x: ((h.edges[i] + h.edges[i + 1]) / 2).toFixed(2), n: c }));
  return (
    <div className="h-52"><ResponsiveContainer><BarChart data={data} margin={{ left: -15 }}>
      <CartesianGrid {...chartTheme.grid} vertical={false} />
      <XAxis dataKey="x" {...chartTheme.axis} minTickGap={20} /><YAxis {...chartTheme.axis} />
      <Tooltip {...chartTheme.tooltip} /><Bar dataKey="n" fill={color} name="count" />
    </BarChart></ResponsiveContainer></div>
  );
}

function AvP({ points, max, unit }) {
  return (
    <div className="h-64"><ResponsiveContainer><ScatterChart margin={{ left: -10, right: 10 }}>
      <CartesianGrid {...chartTheme.grid} />
      <XAxis type="number" dataKey="actual" name="actual" domain={[0, max]} {...chartTheme.axis} label={{ value: `actual ${unit}`, position: "insideBottom", offset: -2, fill: "#5f6d6a", fontSize: 10 }} />
      <YAxis type="number" dataKey="predicted" name="predicted" domain={[0, max]} {...chartTheme.axis} />
      <Tooltip {...chartTheme.tooltip} />
      <ReferenceLine segment={[{ x: 0, y: 0 }, { x: max, y: max }]} stroke="#94a3a0" strokeDasharray="4 4" />
      <Scatter data={points} fill="#10b981" fillOpacity={0.35} shape="circle" />
    </ScatterChart></ResponsiveContainer></div>
  );
}

export default function Models() {
  const [h, setH] = useState(60);
  const { data, error } = usePoll("/models", 0);
  const { data: ev } = usePoll(`/models/demand/evaluation?horizon=${h}&zone_id=Z03`, 0, [h]);
  const { data: ee } = usePoll("/models/energy/evaluation", 0);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const dm = data.info.demand, em = data.info.energy;
  const comp = (data.demand_comparison || []).filter((r) => Number(r.horizon ?? r.horizon_min) === h);
  const ecomp = data.energy_comparison || [];
  const fi = data.demand_feature_importance[String(h)] || {};
  const fiRows = Object.entries(fi).filter(([k]) => k !== "note").map(([feature, v]) => ({ feature, v: Math.abs(v) })).sort((a, b) => b.v - a.v).slice(0, 10);
  const efi = Object.entries(data.energy_feature_importance || {}).map(([feature, v]) => ({ feature, v })).sort((a, b) => b.v - a.v);
  const ds = data.dataset || {};
  return (
    <div className="space-y-5">
      <PageHeader title="Model Performance" subtitle="Training and test results for the models the backend has loaded right now. Test = last 7 days of the synthetic history, never used for training or model selection.">
        <Segmented value={h} onChange={setH} options={[{ value: 15, label: "15 min" }, { value: 30, label: "30 min" }, { value: 60, label: "60 min" }]} />
      </PageHeader>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Card title="Demand forecaster" icon={Gauge}>
          <Badge tone={dm.demo_mode ? "info" : "good"}>{dm.demo_mode ? "DEMO MODE" : "trained artifact"}</Badge>
          <dl className="mt-3 space-y-1.5 text-xs">
            {Object.entries(dm.model_names).map(([k, v]) => <div key={k} className="flex justify-between"><dt className="text-muted">{k}-min model</dt><dd>{v}</dd></div>)}
            <div className="flex justify-between"><dt className="text-muted">Trained</dt><dd>{dm.trained_at?.replace("T", " ") || "—"}</dd></div>
            <div className="flex justify-between gap-2"><dt className="text-muted">Source</dt><dd className="truncate text-right" title={dm.source}>{dm.source.split("/").slice(-2).join("/")}</dd></div>
          </dl>
        </Card>
        <Card title="Energy model" icon={Zap}>
          <Badge tone={em.demo_mode ? "info" : "good"}>{em.demo_mode ? "DEMO MODE" : "trained artifact"}</Badge>
          <dl className="mt-3 space-y-1.5 text-xs">
            <div className="flex justify-between"><dt className="text-muted">Algorithm</dt><dd>{em.model_name}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Test MAE</dt><dd className="num">{fmt(em.metrics?.test?.MAE, 4)} kWh</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Test WAPE</dt><dd className="num">{fmt(em.metrics?.test?.WAPE_pct, 2)}% (physics {fmt(em.metrics?.test_baseline?.WAPE_pct, 2)}%)</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Trained</dt><dd>{em.trained_at?.replace("T", " ") || "—"}</dd></div>
          </dl>
        </Card>
        <Card title="Training data" icon={Database}>
          <dl className="space-y-1.5 text-xs">
            <div className="flex justify-between"><dt className="text-muted">Dataset version</dt><dd>{data.dataset_version}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Generated</dt><dd>{ds.generated_at?.replace("T", " ")}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Period</dt><dd>{ds.start_date} · {ds.n_days} days</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Bookings</dt><dd className="num">{fmt0(ds.rows?.["bookings.csv"])}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Energy legs</dt><dd className="num">{fmt0(ds.rows?.["trip_energy_log.csv"])}</dd></div>
            <div className="flex justify-between"><dt className="text-muted">Seed</dt><dd>{ds.seed}</dd></div>
          </dl>
          <p className="mt-2 text-[10px] text-faint">{ds.data_label}</p>
        </Card>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <Card title={`Model comparison - ${h}-minute demand`} subtitle="Validation picks the model; test is reported once" icon={BarChart3}>
          {comp.length ? <Table dense rows={comp} columns={[
            { key: "model", label: "Model" }, { key: "split", label: "Split", render: (r) => <Badge tone={r.split === "test" ? "good" : "default"}>{r.split}</Badge> },
            { key: "MAE", label: "MAE", align: "right", render: (r) => fmt(r.MAE, 3) }, { key: "RMSE", label: "RMSE", align: "right", render: (r) => fmt(r.RMSE, 3) },
            { key: "WAPE_pct", label: "WAPE %", align: "right", render: (r) => fmt(r.WAPE_pct, 2) }, { key: "Bias_pct", label: "Bias %", align: "right", render: (r) => fmt(r.Bias_pct, 2) },
          ]} /> : <Note>No comparison file found (models/demand_model_comparison.csv). Train in notebook 02.</Note>}
        </Card>
        <Card title="Actual vs predicted - demand (test)" subtitle={ev ? `${ev.model_name} · ${h} min · WAPE ${fmt(ev.metrics.WAPE_pct)}% vs baseline ${fmt(ev.baseline_metrics.WAPE_pct)}%` : ""} icon={ScatterIcon}>
          {ev ? <AvP points={ev.scatter} max={Math.max(...ev.scatter.map((p) => Math.max(p.actual, p.predicted)), 1)} unit="requests" /> : <Loading />}
        </Card>
        <Card title="Error distribution - demand (test)" subtitle="prediction minus actual" icon={BarChart3}>{ev ? <Hist h={ev.error_hist} /> : <Loading />}</Card>
        <Card title="Feature importance - demand" subtitle={`${h}-minute model${fi.note ? " (linear: |coefficient|)" : ""}`} icon={BarChart3}>
          <div className="h-64"><ResponsiveContainer><BarChart data={fiRows} layout="vertical" margin={{ left: 30 }}>
            <XAxis type="number" hide /><YAxis type="category" dataKey="feature" {...chartTheme.axis} width={130} interval={0} tick={{ fontSize: 10 }} />
            <Tooltip {...chartTheme.tooltip} formatter={(v) => fmt(v, 3)} /><Bar dataKey="v" fill="#10b981" radius={[0, 4, 4, 0]} />
          </BarChart></ResponsiveContainer></div>
        </Card>
        <Card title="Energy model comparison" icon={Zap}>
          {ecomp.length ? <Table dense rows={ecomp} columns={[
            { key: "model", label: "Model" }, { key: "split", label: "Split", render: (r) => <Badge tone={r.split === "test" ? "good" : "default"}>{r.split}</Badge> },
            { key: "MAE", label: "MAE kWh", align: "right", render: (r) => fmt(r.MAE, 4) }, { key: "RMSE", label: "RMSE", align: "right", render: (r) => fmt(r.RMSE, 4) },
            { key: "WAPE_pct", label: "WAPE %", align: "right", render: (r) => fmt(r.WAPE_pct, 2) },
          ]} /> : <Note>Train in notebook 03.</Note>}
        </Card>
        <Card title="Actual vs predicted - energy (test)" subtitle={ee ? `${ee.model_name} · ${fmt0(ee.n_test_legs)} legs · MAE ${fmt(ee.metrics.MAE, 4)} kWh` : ""} icon={ScatterIcon}>
          {ee ? <AvP points={ee.scatter} max={Math.max(...ee.scatter.map((p) => p.actual)) * 1.05} unit="kWh" /> : <Loading />}
        </Card>
        <Card title="Error distribution - energy (test)" subtitle="kWh, prediction minus actual" icon={BarChart3}>{ee ? <Hist h={ee.error_hist} color="#34d399" /> : <Loading />}</Card>
        <Card title="Feature importance - energy" icon={BarChart3}>
          <div className="h-64"><ResponsiveContainer><BarChart data={efi} layout="vertical" margin={{ left: 30 }}>
            <XAxis type="number" hide /><YAxis type="category" dataKey="feature" {...chartTheme.axis} width={140} interval={0} tick={{ fontSize: 10 }} />
            <Tooltip {...chartTheme.tooltip} formatter={(v) => fmt(v, 3)} /><Bar dataKey="v" fill="#34d399" radius={[0, 4, 4, 0]} />
          </BarChart></ResponsiveContainer></div>
        </Card>
      </div>
      <Card title="Model artifacts in models/" icon={FileBox}>
        <Table dense rows={Object.entries(data.files).map(([name, f]) => ({ name, ...f }))} rowKey="name" columns={[
          { key: "name", label: "File" }, { key: "bytes", label: "Size", align: "right", render: (r) => `${fmt(r.bytes / 1024, 0)} KB` },
          { key: "modified", label: "Modified", render: (r) => r.modified?.replace("T", " ").slice(0, 19) },
        ]} />
      </Card>
    </div>
  );
}
