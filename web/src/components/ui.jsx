import clsx from "clsx";
import { Loader2, AlertTriangle, Info } from "lucide-react";

export function Card({ title, subtitle, icon: Icon, actions, children, className, bodyClass }) {
  return (
    <section className={clsx("rounded-2xl border border-line bg-panel/90 shadow-[0_1px_0_rgba(255,255,255,0.02)_inset] fade-up", className)}>
      {(title || actions) && (
        <header className="flex items-start justify-between gap-3 px-5 pt-4 pb-3">
          <div className="flex items-start gap-2.5 min-w-0">
            {Icon && <Icon size={16} className="mt-0.5 text-emerald shrink-0" />}
            <div className="min-w-0">
              <h3 className="text-[13px] font-semibold tracking-wide text-fg">{title}</h3>
              {subtitle && <p className="text-xs text-muted mt-0.5">{subtitle}</p>}
            </div>
          </div>
          {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
        </header>
      )}
      <div className={clsx("px-5 pb-5", bodyClass)}>{children}</div>
    </section>
  );
}

export function Kpi({ label, value, unit, hint, icon: Icon, tone = "default", sub }) {
  const tones = { default: "text-fg", good: "text-emerald", warn: "text-warn", bad: "text-bad" };
  return (
    <div className="rounded-2xl border border-line bg-panel/90 px-4 py-3.5 fade-up">
      <div className="flex items-center justify-between text-muted">
        <span className="text-[11px] uppercase tracking-[0.08em]">{label}</span>
        {Icon && <Icon size={15} className="text-faint" />}
      </div>
      <div className={clsx("mt-2 text-2xl font-semibold num", tones[tone])}>
        {value}
        {unit && <span className="ml-1 text-sm font-normal text-muted">{unit}</span>}
      </div>
      {sub && <div className="mt-1 text-xs text-muted">{sub}</div>}
      {hint && <div className="mt-1 text-[11px] text-faint">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = "default", className }) {
  const t = {
    default: "bg-white/5 text-muted border-line",
    good: "bg-emerald/10 text-emerald border-emerald/30",
    warn: "bg-warn/10 text-warn border-warn/30",
    bad: "bg-bad/10 text-bad border-bad/30",
    info: "bg-trip/10 text-trip border-trip/30",
  }[tone];
  return <span className={clsx("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap", t, className)}>{children}</span>;
}

export function Button({ children, onClick, variant = "ghost", size = "md", disabled, icon: Icon, className, title, type = "button" }) {
  const v = {
    primary: "bg-emerald text-ink hover:bg-emerald/90 border-emerald",
    ghost: "bg-white/[0.03] text-fg hover:bg-white/[0.07] border-line",
    danger: "bg-bad/10 text-bad hover:bg-bad/20 border-bad/30",
  }[variant];
  const s = { sm: "h-7 px-2.5 text-xs", md: "h-9 px-3.5 text-sm" }[size];
  return (
    <button type={type} title={title} disabled={disabled} onClick={onClick}
      className={clsx("inline-flex items-center justify-center gap-1.5 rounded-lg border font-medium transition disabled:opacity-40 disabled:cursor-not-allowed", v, s, className)}>
      {Icon && <Icon size={size === "sm" ? 13 : 15} />}
      {children}
    </button>
  );
}

export function Segmented({ value, onChange, options }) {
  return (
    <div className="inline-flex rounded-lg border border-line bg-white/[0.02] p-0.5">
      {options.map((o) => {
        const val = typeof o === "object" ? o.value : o;
        const lab = typeof o === "object" ? o.label : o;
        return (
          <button key={val} onClick={() => onChange(val)}
            className={clsx("px-2.5 h-7 text-xs rounded-md transition", value === val ? "bg-emerald/15 text-emerald" : "text-muted hover:text-fg")}>
            {lab}
          </button>
        );
      })}
    </div>
  );
}

export function Loading({ label = "Loading" }) {
  return <div className="flex items-center gap-2 text-sm text-muted py-6"><Loader2 size={16} className="animate-spin" />{label}…</div>;
}

export function ErrorBox({ error }) {
  if (!error) return null;
  return (
    <div className="flex items-start gap-2 rounded-xl border border-bad/30 bg-bad/10 px-4 py-3 text-sm text-bad">
      <AlertTriangle size={16} className="mt-0.5 shrink-0" /><span>{error}</span>
    </div>
  );
}

export function Note({ children, tone = "info" }) {
  return (
    <div className={clsx("flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs leading-relaxed",
      tone === "warn" ? "border-warn/30 bg-warn/5 text-warn" : "border-line bg-white/[0.02] text-muted")}>
      <Info size={14} className="mt-0.5 shrink-0" /><div>{children}</div>
    </div>
  );
}

export function Table({ columns, rows, onRowClick, selectedKey, rowKey, maxHeight = 420, dense }) {
  return (
    <div className="overflow-auto rounded-xl border border-line" style={{ maxHeight }}>
      <table className="w-full text-left text-xs">
        <thead className="sticky top-0 z-10 bg-panel2 text-muted">
          <tr>{columns.map((c) => <th key={c.key} className={clsx("px-3 py-2 font-medium whitespace-nowrap", c.align === "right" && "text-right")}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => {
            const k = rowKey ? r[rowKey] : i;
            return (
              <tr key={k} onClick={onRowClick ? () => onRowClick(r) : undefined}
                className={clsx("border-t border-line/70", onRowClick && "cursor-pointer hover:bg-white/[0.03]", selectedKey !== undefined && selectedKey === k && "bg-emerald/[0.07]")}>
                {columns.map((c) => (
                  <td key={c.key} className={clsx("px-3", dense ? "py-1.5" : "py-2", c.align === "right" && "text-right num", c.className)}>
                    {c.render ? c.render(r) : r[c.key]}
                  </td>
                ))}
              </tr>
            );
          })}
          {!rows.length && <tr><td colSpan={columns.length} className="px-3 py-6 text-center text-muted">Nothing to show</td></tr>}
        </tbody>
      </table>
    </div>
  );
}

export function SocBar({ value, reserve = 15 }) {
  const v = Math.max(0, Math.min(100, value ?? 0));
  const color = v < reserve ? "#ef4444" : v < 30 ? "#f59e0b" : "#10b981";
  return (
    <div className="flex items-center gap-2 min-w-[110px]">
      <div className="relative h-1.5 flex-1 rounded-full bg-white/5 overflow-hidden">
        <div className="h-full rounded-full" style={{ width: `${v}%`, background: color }} />
        <div className="absolute top-0 h-full w-px bg-bad/70" style={{ left: `${reserve}%` }} />
      </div>
      <span className="num w-9 text-right text-[11px] text-muted">{Math.round(v)}%</span>
    </div>
  );
}

export const chartTheme = {
  grid: { stroke: "#1d2527", strokeDasharray: "3 3" },
  axis: { stroke: "#5f6d6a", fontSize: 11, tickLine: false, axisLine: { stroke: "#1d2527" } },
  tooltip: { contentStyle: { background: "#0d1112", border: "1px solid #1d2527", borderRadius: 10, fontSize: 12, color: "#f3f5f4" }, labelStyle: { color: "#94a3a0" }, cursor: { fill: "rgba(255,255,255,0.03)" } },
};

export function PageHeader({ title, subtitle, children }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-3 mb-5">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="text-sm text-muted mt-1 max-w-3xl">{subtitle}</p>}
      </div>
      {children && <div className="flex items-center gap-2 flex-wrap">{children}</div>}
    </div>
  );
}
