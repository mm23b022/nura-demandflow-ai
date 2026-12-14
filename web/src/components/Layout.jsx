import { NavLink, Outlet } from "react-router-dom";
import { useState } from "react";
import clsx from "clsx";
import {
  LayoutDashboard, Map, TrendingUp, Navigation, BatteryCharging, FlaskConical, Gauge, Settings,
  Play, Pause, FastForward, Menu, X, Database, Cpu,
} from "lucide-react";
import { api, usePoll } from "../lib/api";
import { Badge } from "./ui";

const NAV = [
  { to: "/", label: "Executive Overview", icon: LayoutDashboard },
  { to: "/map", label: "Live Demand Map", icon: Map },
  { to: "/forecast", label: "Demand Forecasting", icon: TrendingUp },
  { to: "/repositioning", label: "Driver Repositioning", icon: Navigation },
  { to: "/vehicles", label: "Vehicle & Battery", icon: BatteryCharging },
  { to: "/lab", label: "Simulation Lab", icon: FlaskConical },
  { to: "/models", label: "Model Performance", icon: Gauge },
  { to: "/settings", label: "Settings & Data", icon: Settings },
];

function SimControls() {
  const { data: clock, reload } = usePoll("/sim/state", 1500);
  const send = async (body) => { await api("/sim/control", { method: "POST", body }); reload(); };
  if (!clock) return null;
  return (
    <div className="flex items-center gap-2">
      <div className="hidden md:flex flex-col items-end leading-tight mr-1">
        <span className="text-[11px] text-muted">Simulated time · {clock.scenario_label}</span>
        <span className="num text-sm font-medium">{clock.time_label}</span>
      </div>
      <button onClick={() => send({ action: clock.running ? "pause" : "resume" })} title={clock.running ? "Pause simulation" : "Run simulation"}
        className="grid h-9 w-9 place-items-center rounded-lg border border-line bg-white/[0.03] hover:bg-white/[0.07]">
        {clock.running ? <Pause size={15} /> : <Play size={15} className="text-emerald" />}
      </button>
      <div className="flex items-center rounded-lg border border-line bg-white/[0.02] h-9 px-1">
        <FastForward size={13} className="text-faint mx-1" />
        <select value={clock.speed} onChange={(e) => send({ action: "speed", speed: Number(e.target.value) })}
          className="bg-transparent text-xs text-fg outline-none pr-1" title="Simulated minutes per real second">
          {clock.speeds.map((s) => <option key={s} value={s} className="bg-panel">{s} min/s</option>)}
        </select>
      </div>
      <span className={clsx("h-2 w-2 rounded-full", clock.running ? "bg-emerald pulse-dot" : "bg-faint")} />
    </div>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const { data: meta } = usePoll("/meta", 15000);
  const demo = meta && (meta.models.demand.demo_mode || meta.models.energy.demo_mode);
  return (
    <div className="flex h-full">
      <aside className={clsx("fixed inset-y-0 left-0 z-40 w-64 border-r border-line bg-[#080b0c] transition-transform lg:static lg:translate-x-0",
        open ? "translate-x-0" : "-translate-x-full")}>
        <div className="flex items-center gap-2.5 px-5 h-16 border-b border-line">
          <div className="grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br from-emerald to-forest">
            <svg viewBox="0 0 32 32" className="h-5 w-5"><path d="M8 22V10l8 8 8-8v12" fill="none" stroke="#07090a" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" /></svg>
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-wide">NURA DemandFlow AI</div>
            <div className="text-[11px] text-muted">Chennai e-auto operations</div>
          </div>
          <button className="ml-auto lg:hidden text-muted" onClick={() => setOpen(false)}><X size={18} /></button>
        </div>
        <nav className="p-3 space-y-0.5">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"} onClick={() => setOpen(false)}
              className={({ isActive }) => clsx("flex items-center gap-3 rounded-lg px-3 py-2 text-[13px] transition",
                isActive ? "bg-emerald/10 text-emerald" : "text-muted hover:bg-white/[0.04] hover:text-fg")}>
              <Icon size={16} />{label}
            </NavLink>
          ))}
        </nav>
        <div className="absolute bottom-0 inset-x-0 p-4 space-y-2 border-t border-line">
          <div className="flex items-center gap-2 text-[11px] text-muted"><Database size={12} />{meta?.dataset_version || "…"}</div>
          <div className="flex items-center gap-2 text-[11px] text-muted"><Cpu size={12} />
            {meta ? `${meta.models.demand.demo_mode ? "Baseline" : "ML"} forecaster · ${meta.models.energy.model_name}` : "…"}
          </div>
          <p className="text-[10px] leading-snug text-faint">SYNTHETIC DEMONSTRATION DATA. Not NURA Electric Mobility's real fleet, customers or performance.</p>
        </div>
      </aside>
      {open && <div className="fixed inset-0 z-30 bg-black/60 lg:hidden" onClick={() => setOpen(false)} />}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b border-line bg-ink/85 backdrop-blur px-4 lg:px-6">
          <button className="lg:hidden text-muted" onClick={() => setOpen(true)}><Menu size={20} /></button>
          <Badge tone="warn">SYNTHETIC DATA</Badge>
          {demo && <Badge tone="info">DEMO MODE · baseline models</Badge>}
          <div className="ml-auto"><SimControls /></div>
        </header>
        <main className="flex-1 overflow-y-auto px-4 lg:px-6 py-6">
          <div className="mx-auto max-w-[1500px]"><Outlet /></div>
        </main>
      </div>
    </div>
  );
}
