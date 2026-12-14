import { Car, CircleCheck, Zap, Activity, AlertTriangle, Navigation, XCircle, Gauge, TrendingUp, Clock } from "lucide-react";
import { ResponsiveContainer, AreaChart, Area, XAxis, YAxis, Tooltip, CartesianGrid, BarChart, Bar, Legend } from "recharts";
import { Link } from "react-router-dom";
import { usePoll, fmt, fmt0 } from "../lib/api";
import { Card, Kpi, Loading, ErrorBox, PageHeader, chartTheme, Badge, Note } from "../components/ui";

export default function Overview() {
  const { data, error } = usePoll("/overview", 2500);
  const { data: exp } = usePoll("/experiments/summary", 0);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const f = data.fleet, k = data.kpis_today;
  const tl = data.timeline;
  const C = exp?.available ? exp.overall.find((r) => r.strategy === "C_demandflow_ai") : null;
  const A = exp?.available ? exp.overall.find((r) => r.strategy === "A_no_repositioning") : null;
  return (
    <div className="space-y-5">
      <PageHeader title="Executive Overview"
        subtitle={`Live simulated operations - ${data.clock.scenario_label}, strategy "${data.clock.strategy_label}". Every number on this page is computed from the running simulation.`} />

      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-3">
        <Kpi label="Total fleet" value={fmt0(f.total)} icon={Car} sub={`${f.on_shift} on shift`} />
        <Kpi label="Available" value={fmt0(f.available)} icon={CircleCheck} tone="good" sub="idle, ready" />
        <Kpi label="Busy" value={fmt0(f.busy)} icon={Activity} sub={`${f.repositioning} repositioning`} />
        <Kpi label="Charging" value={fmt0(f.charging)} icon={Zap} sub={`${f.break} on break`} />
        <Kpi label="Demand next 60 min" value={fmt0(data.predicted_demand.next_60_min)} icon={TrendingUp} sub={`${fmt0(data.predicted_demand.next_30_min)} in 30 min`} />
        <Kpi label="Shortage zones" value={fmt0(data.n_shortage_zones)} icon={AlertTriangle} tone={data.n_shortage_zones ? "warn" : "good"} sub={`${data.n_surplus_zones} with spare autos`} />
        <Kpi label="Active recommendations" value={fmt0(data.active_recommendations)} icon={Navigation} sub={`${data.recommendations_accepted}/${data.recommendations_today} accepted today`} />
        <Kpi label="Unserved today" value={fmt0(k.unserved)} icon={XCircle} tone="bad" sub={`${fmt(k.completion_rate_pct)}% completed`} />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card title="Booking requests by outcome (per 15 min)" subtitle="Today, from simulation start; bars are labelled by the end of each 15-minute window" icon={Activity} className="xl:col-span-2">
          <div className="h-64">
            <ResponsiveContainer>
              <BarChart data={tl} margin={{ left: -15, right: 5 }}>
                <CartesianGrid {...chartTheme.grid} vertical={false} />
                <XAxis dataKey="time" {...chartTheme.axis} minTickGap={24} />
                <YAxis {...chartTheme.axis} />
                <Tooltip {...chartTheme.tooltip} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="completed" stackId="a" fill="#10b981" name="completed" />
                <Bar dataKey="in_progress" stackId="a" fill="#3b82f6" name="in progress" />
                <Bar dataKey="cancelled" stackId="a" fill="#64748b" name="cancelled by customer" />
                <Bar dataKey="unserved" stackId="a" fill="#ef4444" name="unserved" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Today's KPIs" icon={Gauge} subtitle="Simulated day so far">
          <dl className="grid grid-cols-2 gap-y-3 text-sm">
            {[
              ["Requests", fmt0(k.requests)], ["Completed", fmt0(k.completed)],
              ["Avg customer wait", `${fmt(k.avg_wait_min)} min`], ["Fleet utilisation", `${fmt(k.fleet_utilisation_pct)}%`],
              ["Idle min / driver-hour", fmt(k.avg_idle_min_per_driver_hour)], ["Empty km", fmt0(k.empty_km)],
              ["Repositioning moves", fmt0(k.repositioning_moves)], ["Driver earnings / h", `₹${fmt(k.driver_earnings_per_hour_inr)}`],
              ["Battery reserve violations", fmt0(k.battery_reserve_violations)], ["Customer cancellations", fmt0(k.cancelled_by_customer)],
            ].map(([a, b]) => (<div key={a}><dt className="text-[11px] text-muted">{a}</dt><dd className="num font-medium">{b}</dd></div>))}
          </dl>
        </Card>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card title="Fleet status over the day" subtitle="Autos per state, every 15 minutes" icon={Car} className="xl:col-span-2">
          <div className="h-60">
            <ResponsiveContainer>
              <AreaChart data={tl} margin={{ left: -15, right: 5 }}>
                <CartesianGrid {...chartTheme.grid} vertical={false} />
                <XAxis dataKey="time" {...chartTheme.axis} minTickGap={24} />
                <YAxis {...chartTheme.axis} />
                <Tooltip {...chartTheme.tooltip} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area dataKey="busy" stackId="1" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.5} name="busy (pickup + trip)" />
                <Area dataKey="repositioning" stackId="1" stroke="#34d399" fill="#34d399" fillOpacity={0.5} />
                <Area dataKey="idle" stackId="1" stroke="#0b7a56" fill="#0b7a56" fillOpacity={0.45} />
                <Area dataKey="charging" stackId="1" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.45} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Highest predicted shortages" subtitle={`Next ${data.horizon_min} min`} icon={AlertTriangle}
          actions={<Link to="/repositioning" className="text-xs text-emerald hover:underline">Reposition →</Link>}>
          <div className="space-y-2">
            {data.shortage_zones.length === 0 && <p className="text-sm text-muted">No zone is short right now.</p>}
            {data.shortage_zones.map((z) => (
              <div key={z.zone_id} className="flex items-center justify-between rounded-xl border border-line bg-white/[0.02] px-3 py-2">
                <div>
                  <div className="text-sm font-medium">{z.zone_name}</div>
                  <div className="text-[11px] text-muted num">forecast {fmt(z.forecast_demand)} · supply {fmt(z.effective_supply)}</div>
                </div>
                <Badge tone="bad">gap +{fmt(z.demand_gap)}</Badge>
              </div>
            ))}
          </div>
        </Card>
      </div>

      {C && A && (
        <Card title="Measured impact in simulation experiments" icon={Clock}
          subtitle={`Average of ${exp.runs} simulated days (${exp.scenarios.length} scenarios × ${exp.seeds.length} seeds), from reports/experiment_results.csv`}>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Kpi label="Unserved requests / day" value={fmt0(C.unserved)} sub={`vs ${fmt0(A.unserved)} with no repositioning`} tone="good" />
            <Kpi label="Completed bookings" value={fmt(C.completion_rate_pct)} unit="%" sub={`vs ${fmt(A.completion_rate_pct)}%`} tone="good" />
            <Kpi label="Avg customer wait" value={fmt(C.avg_wait_min)} unit="min" sub={`vs ${fmt(A.avg_wait_min)} min`} />
            <Kpi label="Extra empty km / day" value={fmt0(C.empty_km - A.empty_km)} unit="km" sub={`${fmt(C.reposition_energy_kwh)} kWh repositioning`} tone="warn" />
          </div>
          <div className="mt-3"><Note>Synthetic experiment: these figures show the method works in a simulated Chennai, not NURA's real results. See the Simulation Lab and EXPERIMENT_RESULTS.md.</Note></div>
        </Card>
      )}
    </div>
  );
}
