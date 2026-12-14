import { useEffect, useState } from "react";
import { Settings as Cog, Database, Download, RefreshCw, Cpu, SlidersHorizontal, PlayCircle, Save } from "lucide-react";
import { API_BASE, api, usePoll, fmt0 } from "../lib/api";
import { Card, Loading, PageHeader, Button, Table, Note, Badge } from "../components/ui";

const FIELDS = {
  battery: [["min_reserve_pct", "Minimum battery reserve (%)", 5, 40, 1], ["charge_trigger_pct", "Go-to-charger threshold (%)", 10, 50, 1],
    ["energy_safety_margin", "Safety margin on predicted energy (fraction)", 0, 0.5, 0.05]],
  optimisation: [["horizon_min", "Look-ahead window (15/30/60 min)", 15, 60, 15], ["max_reposition_km", "Max repositioning distance (km)", 1, 20, 0.5],
    ["max_reposition_eta_min", "Max repositioning time (min)", 5, 45, 1], ["recommendation_ttl_min", "Recommendation expiry (min)", 2, 30, 1],
    ["w_unserved", "Weight: expected unserved request", 0, 200, 1], ["w_distance", "Weight: empty km", 0, 10, 0.1],
    ["w_energy", "Weight: kWh used", 0, 20, 0.5], ["w_eta", "Weight: minute of driving", 0, 2, 0.05],
    ["w_move", "Weight: per move", 0, 20, 0.5], ["w_overflow", "Weight: auto above destination need", 0, 50, 1]],
  dispatch: [["driver_accept_reposition_prob", "Driver acceptance probability (simulation)", 0, 1, 0.05],
    ["max_pickup_eta_min", "Max pickup time for bookings (min)", 5, 30, 1]],
};

export default function Settings() {
  const { data: settings, reload } = usePoll("/settings", 0);
  const { data: files, reload: reloadFiles } = usePoll("/data/files", 0);
  const { data: meta, reload: reloadMeta } = usePoll("/meta", 0);
  const [draft, setDraft] = useState(null);
  const [msg, setMsg] = useState(null);
  const [sim, setSim] = useState({ scenario: "weekday_normal", strategy: "C", seed: 1 });
  const [gen, setGen] = useState({ days: 42, fleet: 200, seed: 42 });
  const [genJob, setGenJob] = useState(null);
  useEffect(() => { if (settings) setDraft(JSON.parse(JSON.stringify(settings))); }, [settings]);
  useEffect(() => {
    if (!genJob || ["done", "error"].includes(genJob.status)) return;
    const id = setInterval(async () => {
      const j = await api(`/jobs/${genJob.job_id}?include_result=true`); setGenJob(j);
      if (j.status === "done") { reloadFiles(); reloadMeta(); }
    }, 2000);
    return () => clearInterval(id);
  }, [genJob]); // eslint-disable-line
  if (!draft || !files || !meta) return <Loading />;

  const save = async () => {
    const patch = {};
    Object.keys(FIELDS).forEach((s) => { patch[s] = {}; FIELDS[s].forEach(([k]) => (patch[s][k] = Number(draft[s][k]))); });
    await api("/settings", { method: "PUT", body: patch }); reload();
    setMsg("Settings saved. They apply immediately to the live simulation and the optimiser.");
  };
  const resetSim = async () => {
    await api("/sim/control", { method: "POST", body: { action: "reset", ...sim, seed: Number(sim.seed) } });
    setMsg(`Live simulation restarted: ${meta.scenarios[sim.scenario].label}, strategy ${sim.strategy}.`);
  };
  const reloadModels = async () => {
    const r = await api("/models/reload", { method: "POST" });
    setMsg(`Models reloaded. Demand: ${r.models.demand.source}. Energy: ${r.models.energy.source}.`); reloadMeta();
  };
  const generate = async () => {
    if (!window.confirm("This overwrites data/synthetic with a newly generated dataset. Continue?")) return;
    const r = await api("/data/generate", { method: "POST", body: { ...gen, days: Number(gen.days), fleet: Number(gen.fleet), seed: Number(gen.seed) } });
    setGenJob({ job_id: r.job_id, status: "queued" });
  };

  return (
    <div className="space-y-5">
      <PageHeader title="Settings & Data" subtitle="Change the optimiser and battery rules, restart the live simulation, download the synthetic dataset, regenerate it, and load newly trained models." />
      {msg && <div className="rounded-xl border border-emerald/30 bg-emerald/10 px-4 py-2.5 text-sm text-emerald">{msg}</div>}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card title="Optimisation, battery & simulation settings" icon={SlidersHorizontal} className="xl:col-span-2"
          actions={<Button variant="primary" icon={Save} onClick={save}>Save settings</Button>}>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-3">
            {Object.entries(FIELDS).map(([sec, fs]) => fs.map(([k, label, min, max, step]) => (
              <label key={`${sec}.${k}`} className="space-y-1 text-xs">
                <span className="flex justify-between text-muted"><span>{label}</span><span className="text-faint">{sec}</span></span>
                <input type="number" min={min} max={max} step={step} value={draft[sec][k]}
                  onChange={(e) => setDraft({ ...draft, [sec]: { ...draft[sec], [k]: e.target.value } })}
                  className="w-full h-9 rounded-lg border border-line bg-white/[0.03] px-2 text-sm num" />
              </label>)))}
          </div>
          <div className="mt-4"><Note>Weights use the unit "1 point ≈ 1 empty km". With the default weight of 30 for an unserved request, the optimiser moves a driver only if the expected extra bookings are worth more than the km, energy and time spent. Settings live in memory; to make them permanent edit <code>src/config.py</code> or <code>.env</code>.</Note></div>
        </Card>
        <div className="space-y-4">
          <Card title="Live simulation" icon={PlayCircle}>
            <div className="space-y-3 text-xs">
              <label className="block space-y-1"><span className="text-muted">Scenario (test-period day)</span>
                <select value={sim.scenario} onChange={(e) => setSim({ ...sim, scenario: e.target.value })} className="w-full h-9 rounded-lg border border-line bg-panel px-2 text-sm">
                  {Object.entries(meta.scenarios).map(([k, s]) => <option key={k} value={k}>{s.label} ({s.date})</option>)}</select></label>
              <label className="block space-y-1"><span className="text-muted">Strategy</span>
                <select value={sim.strategy} onChange={(e) => setSim({ ...sim, strategy: e.target.value })} className="w-full h-9 rounded-lg border border-line bg-panel px-2 text-sm">
                  <option value="A">A · No repositioning</option><option value="B">B · Reactive heuristic</option><option value="C">C · DemandFlow AI</option></select></label>
              <label className="block space-y-1"><span className="text-muted">Seed</span>
                <input type="number" value={sim.seed} onChange={(e) => setSim({ ...sim, seed: e.target.value })} className="w-full h-9 rounded-lg border border-line bg-white/[0.03] px-2 text-sm" /></label>
              <Button className="w-full" icon={RefreshCw} onClick={resetSim}>Restart live simulation</Button>
            </div>
          </Card>
          <Card title="Models" icon={Cpu}>
            <div className="space-y-1.5 text-xs">
              <div className="flex justify-between"><span className="text-muted">Demand</span><Badge tone={meta.models.demand.demo_mode ? "info" : "good"}>{meta.models.demand.demo_mode ? "baseline (demo)" : "trained"}</Badge></div>
              <div className="flex justify-between"><span className="text-muted">Energy</span><Badge tone={meta.models.energy.demo_mode ? "info" : "good"}>{meta.models.energy.demo_mode ? "physics (demo)" : meta.models.energy.model_name}</Badge></div>
            </div>
            <Button className="w-full mt-3" icon={RefreshCw} onClick={reloadModels}>Reload models from models/</Button>
            <p className="mt-2 text-[11px] text-faint">After retraining in Jupyter (notebooks 02 and 03), press this to use your new model files without restarting the server.</p>
          </Card>
        </div>
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card title="Synthetic dataset" subtitle={files.data_dir} icon={Database} className="xl:col-span-2">
          <Table dense rowKey="name" maxHeight={420} rows={files.files} columns={[
            { key: "name", label: "File" }, { key: "rows", label: "Rows", align: "right", render: (r) => (r.rows != null ? fmt0(r.rows) : "—") },
            { key: "bytes", label: "Size", align: "right", render: (r) => `${(r.bytes / 1048576).toFixed(2)} MB` },
            { key: "d", label: "", render: (r) => <a href={`${API_BASE}/api/data/download/${r.name}`} className="inline-flex items-center gap-1 text-emerald text-xs hover:underline"><Download size={12} />download</a> },
          ]} />
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <a href={`${API_BASE}/api/data/download/DATA_DICTIONARY.md`} className="inline-flex items-center gap-1 text-xs text-emerald hover:underline"><Download size={12} />DATA_DICTIONARY.md</a>
            <Badge tone="warn">{files.data_label}</Badge>
          </div>
        </Card>
        <Card title="Regenerate dataset" icon={Cog}>
          <div className="grid grid-cols-3 gap-2 text-xs">
            {[["days", "Days", 14, 60], ["fleet", "Autos", 50, 400], ["seed", "Seed", 0, 9999]].map(([k, l, mi, ma]) => (
              <label key={k} className="space-y-1"><span className="text-muted">{l}</span>
                <input type="number" min={mi} max={ma} value={gen[k]} onChange={(e) => setGen({ ...gen, [k]: e.target.value })}
                  className="w-full h-9 rounded-lg border border-line bg-white/[0.03] px-2 text-sm num" /></label>))}
          </div>
          <Button className="w-full mt-3" icon={Database} onClick={generate} disabled={genJob && !["done", "error"].includes(genJob.status)}>Generate new synthetic data</Button>
          {genJob && <p className={`mt-2 text-xs ${genJob.status === "error" ? "text-bad" : "text-muted"}`}>{genJob.status}: {genJob.message || ""}</p>}
          {genJob?.status === "done" && <Note tone="warn">{genJob.result.note}</Note>}
          <p className="mt-2 text-[11px] text-faint">Same as running <code>python generate_synthetic_data.py --days {gen.days} --fleet {gen.fleet} --seed {gen.seed}</code>. Takes about 1-2 minutes.</p>
        </Card>
      </div>
    </div>
  );
}
