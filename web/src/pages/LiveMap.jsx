import { useMemo, useState } from "react";
import { Layers, MapPin } from "lucide-react";
import { usePoll, fmt, fmt0, STATUS_COLORS } from "../lib/api";
import { Card, Loading, ErrorBox, PageHeader, Segmented, Badge } from "../components/ui";
import ZoneMap, { MapLegend } from "../components/ZoneMap";

export default function LiveMap() {
  const [horizon, setHorizon] = useState(60);
  const [selected, setSelected] = useState(null);
  const [layers, setLayers] = useState({ vehicles: true, heat: true, moves: true });
  const { data: zones } = usePoll("/zones");
  const { data, error } = usePoll(`/map?horizon=${horizon}`, 3000, [horizon]);
  const stats = useMemo(() => {
    const m = {};
    (data?.zones || []).forEach((z) => {
      m[z.zone_id] = { ...z, _label: `forecast ${fmt(z.forecast_demand)} · supply ${fmt(z.effective_supply)} · gap ${z.demand_gap > 0 ? "+" : ""}${fmt(z.demand_gap)}` };
    });
    return m;
  }, [data]);
  if (error) return <ErrorBox error={error} />;
  if (!data || !zones) return <Loading />;
  const z = selected ? stats[selected] : null;
  const routes = [];
  if (layers.moves) {
    data.moving.forEach((m) => routes.push({
      positions: [m.from, m.to], color: m.kind === "reposition" ? "#10b981" : m.kind === "trip" ? "#3b82f6" : "#60a5fa",
      dash: m.kind === "reposition" ? "6 6" : m.kind === "pickup" ? "2 5" : undefined, weight: 2, opacity: 0.7,
      label: `${m.vehicle_id} · ${m.kind}`,
    }));
    data.pending_moves.forEach((m) => routes.push({ positions: [m.from, m.to], color: "#10b981", dash: "2 6", weight: 2, opacity: 0.9, label: `Suggested: ${m.vehicle_id} → ${m.dest_zone_name}` }));
  }
  const counts = data.vehicles.reduce((a, v) => ((a[v.status] = (a[v.status] || 0) + 1), a), {});
  return (
    <div className="space-y-5">
      <PageHeader title="Live Chennai Demand Map" subtitle="Zones are coloured by the predicted demand gap (forecast minus effective supply). Straight lines show where moving autos are heading (simulation positions are interpolated; real road routes appear on the Repositioning page).">
        <Segmented value={horizon} onChange={setHorizon} options={[{ value: 15, label: "15 min" }, { value: 30, label: "30 min" }, { value: 60, label: "60 min" }]} />
      </PageHeader>
      <div className="grid grid-cols-1 xl:grid-cols-4 gap-4">
        <div className="xl:col-span-3 space-y-3">
          <ZoneMap geojson={zones.geojson} zoneStats={stats} vehicles={layers.vehicles ? data.vehicles : []}
            heat={layers.heat ? data.recent_requests_heat : []} routes={routes} onZoneClick={setSelected} selectedZone={selected} height={620} />
          <div className="flex flex-wrap items-center justify-between gap-3">
            <MapLegend items={[
              { color: "#ef4444", label: "shortage" }, { color: "#475569", label: "balanced" }, { color: "#10b981", label: "spare autos" },
              { color: "#f59e0b", label: "requests, last 60 min" },
              { line: true, color: "#3b82f6", label: "customer trip" }, { line: true, color: "#10b981", dash: "6 6", label: "AI repositioning" },
            ]} />
            <div className="flex gap-2">
              {Object.keys(layers).map((k) => (
                <button key={k} onClick={() => setLayers({ ...layers, [k]: !layers[k] })}
                  className={`h-7 px-2.5 rounded-lg border text-xs ${layers[k] ? "border-emerald/40 text-emerald bg-emerald/10" : "border-line text-muted"}`}>
                  <Layers size={11} className="inline mr-1" />{k}
                </button>
              ))}
            </div>
          </div>
        </div>
        <div className="space-y-4">
          <Card title={z ? z.zone_name : "Zone details"} subtitle={z ? `${z.zone_id} · next ${horizon} min` : "Click a zone on the map"} icon={MapPin}>
            {!z && <p className="text-sm text-muted">Select a zone to see its forecast, supply and gap.</p>}
            {z && (
              <div className="space-y-3 text-sm">
                <Badge tone={z.status === "shortage" ? "bad" : z.status === "surplus" ? "good" : "default"}>{z.status}</Badge>
                <div className="grid grid-cols-3 gap-2 text-center">
                  {[15, 30, 60].map((h) => (
                    <div key={h} className={`rounded-lg border px-2 py-2 ${h === horizon ? "border-emerald/40 bg-emerald/5" : "border-line"}`}>
                      <div className="text-[10px] text-muted">{h} min</div><div className="num font-semibold">{fmt(z[`pred_${h}`])}</div>
                    </div>
                  ))}
                </div>
                <dl className="space-y-1.5 text-xs">
                  {[
                    ["Idle & available autos", fmt0(z.idle_available)], ["Arriving (trips ending)", fmt(z.arriving_from_trips)],
                    ["Arriving (repositioning)", fmt(z.arriving_repositioning)], ["Idle, low battery", fmt0(z.idle_low_battery)],
                    ["Idle, shift ending / reserved", fmt0(z.idle_other)], ["On break / charging", fmt0(z.unavailable)],
                    ["Effective supply", fmt(z.effective_supply)], ["Trips per auto in window", fmt(z.trips_per_auto, 2)],
                    ["Service capacity", fmt(z.service_capacity)], ["Demand gap", `${z.demand_gap > 0 ? "+" : ""}${fmt(z.demand_gap)}`],
                    ["Spare autos (could leave)", fmt(z.surplus_autos)], ["Expected pickup time", `${fmt(z.expected_pickup_eta_min)} min`],
                    ["Requests last 15 min", fmt0(z.recent_requests_15m)],
                  ].map(([a, b]) => (<div key={a} className="flex justify-between gap-2"><dt className="text-muted">{a}</dt><dd className="num">{b}</dd></div>))}
                </dl>
                {z.forecast_p10 !== undefined && <p className="text-[11px] text-faint">Forecast range (P10-P90): {fmt(z.forecast_p10)} - {fmt(z.forecast_p90)}</p>}
              </div>
            )}
          </Card>
          <Card title="Vehicles on map" subtitle={`${data.vehicles.length} on shift`}>
            <div className="space-y-1.5">
              {Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([s, n]) => (
                <div key={s} className="flex items-center justify-between text-xs">
                  <span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: STATUS_COLORS[s] }} />{s.replace("_", " ")}</span>
                  <span className="num text-muted">{n}</span>
                </div>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
