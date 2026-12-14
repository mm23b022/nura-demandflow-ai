import { useEffect, useMemo, useState } from "react";
import { Navigation, Check, X, Route, Users, Zap, Clock, MapPin, Battery, RefreshCw, AlertTriangle } from "lucide-react";
import { api, usePoll, fmt, fmt0 } from "../lib/api";
import { Card, Loading, ErrorBox, PageHeader, Badge, Button, Table, SocBar, Note, Segmented } from "../components/ui";
import ZoneMap, { MapLegend, destinationIcon, driverIcon } from "../components/ZoneMap";

const STATUS_TONE = { pending: "warn", accepted: "good", declined: "bad", expired: "default", superseded: "default" };

export default function Repositioning() {
  const [filter, setFilter] = useState("all");
  const [sel, setSel] = useState(null);
  const [route, setRoute] = useState(null);
  const [trip, setTrip] = useState(null);
  const [msg, setMsg] = useState(null);
  const { data: zones } = usePoll("/zones");
  const { data, error, reload } = usePoll(`/recommendations?limit=150${filter === "all" ? "" : `&status=${filter}`}`, 2500, [filter]);
  const { data: drivers, reload: reloadDrivers } = usePoll("/drivers/idle", 5000);
  const { data: map } = usePoll("/map?horizon=60", 6000);

  const recs = data?.recommendations || [];
  const selected = useMemo(() => recs.find((r) => r.rec_id === sel) || null, [recs, sel]);
  useEffect(() => { if (!sel && recs.length) setSel(recs[0].rec_id); }, [recs, sel]);

  useEffect(() => {
    setRoute(null);
    if (!selected || !selected.dest_lat) return;
    api(`/route?rec_id=${selected.rec_id}`).then(setRoute).catch((e) => setRoute({ error: e.message }));
  }, [selected?.rec_id]); // eslint-disable-line

  // One real customer trip near the selected driver, drawn as a blue solid road route for comparison
  useEffect(() => {
    setTrip(null);
    if (!selected || !map) return;
    const trips = map.moving.filter((m) => m.kind === "trip");
    if (!trips.length) return;
    const d = (m) => (m.from[0] - selected.current_lat) ** 2 + (m.from[1] - selected.current_lon) ** 2;
    const t = trips.sort((a, b) => d(a) - d(b))[0];
    api(`/route?from_lat=${t.from[0]}&from_lon=${t.from[1]}&to_lat=${t.to[0]}&to_lon=${t.to[1]}`).then((r) => setTrip({ ...r, vehicle_id: t.vehicle_id })).catch(() => {});
  }, [selected?.rec_id, !!map]); // eslint-disable-line

  const decide = async (rec, decision) => {
    try {
      await api(`/recommendations/${rec.rec_id}/decision`, { method: "POST", body: { decision } });
      setMsg({ tone: "good", text: `${rec.driver_id}: recommendation ${decision}ed${decision === "accept" ? " - the auto is now repositioning" : ""}.` });
    } catch (e) { setMsg({ tone: "bad", text: e.message }); }
    reload(); reloadDrivers();
  };
  const evaluate = async (vid) => {
    try {
      const r = await api(`/recommendations/evaluate/${vid}`, { method: "POST" });
      setMsg({ tone: r.rec_id ? "good" : "default", text: r.rec_id ? `New recommendation for ${vid}: move to ${r.dest_zone_name}.` : `${vid}: ${r.reason}` });
      if (r.rec_id) { setFilter("pending"); setSel(r.rec_id); }
    } catch (e) { setMsg({ tone: "bad", text: e.message }); }
    reload(); reloadDrivers();
  };

  if (error) return <ErrorBox error={error} />;
  if (!data || !zones) return <Loading />;

  const routes = [];
  const markers = [];
  if (trip?.geometry) routes.push({ positions: trip.geometry, color: "#3b82f6", weight: 4, opacity: 0.9, label: `Customer trip in progress (${trip.vehicle_id})` });
  if (selected && route?.geometry) {
    routes.push({ positions: route.geometry, color: route.verified_road_route ? "#10b981" : "#f59e0b", dash: route.verified_road_route ? "10 8" : "2 8", weight: 5,
      label: route.verified_road_route ? "NURA DEMAND ROUTE — SUGGESTED" : "ESTIMATE - routing unavailable" });
  }
  if (selected) {
    markers.push({ position: [selected.current_lat, selected.current_lon], icon: driverIcon, label: `${selected.driver_id} (now)` });
    if (selected.dest_lat) markers.push({ position: [selected.dest_lat, selected.dest_lon], icon: destinationIcon, label: `Predicted high-demand waiting area · ${selected.dest_zone_name}`, permanent: true });
  }
  const fit = selected?.dest_lat ? [[selected.current_lat, selected.current_lon], [selected.dest_lat, selected.dest_lon]] : undefined;
  const sc = data.status_counts || {};
  const drv = drivers?.drivers || [];

  return (
    <div className="space-y-5">
      <PageHeader title="Driver Repositioning" subtitle="Optional, explained recommendations from the central optimiser. Drivers carrying passengers are never diverted. In the simulation, a driver who does not respond decides on their own after 6-9 simulated minutes (80% accept by default). Slow the simulation down (top bar) to act on pending recommendations yourself.">
        <Segmented value={filter} onChange={(v) => { setFilter(v); setSel(null); }} options={[
          { value: "pending", label: `Pending (${sc.pending || 0})` }, { value: "accepted", label: `Accepted (${sc.accepted || 0})` },
          { value: "declined", label: `Declined (${sc.declined || 0})` }, { value: "all", label: "All" }]} />
      </PageHeader>
      {msg && <div className={`rounded-xl border px-4 py-2.5 text-sm ${msg.tone === "good" ? "border-emerald/30 bg-emerald/10 text-emerald" : msg.tone === "bad" ? "border-bad/30 bg-bad/10 text-bad" : "border-line bg-white/[0.03] text-muted"}`}>{msg.text}</div>}

      <div className="grid grid-cols-1 xl:grid-cols-5 gap-4">
        <Card title="Recommendations" subtitle={`${recs.length} shown · ${data.clock.time_label}`} icon={Navigation} className="xl:col-span-2" bodyClass="px-3 pb-3">
          <div className="space-y-2 max-h-[640px] overflow-y-auto pr-1">
            {recs.length === 0 && <p className="px-2 py-6 text-sm text-muted">No {filter === "all" ? "" : filter} recommendations right now. The optimiser runs every 5 simulated minutes - press play in the top bar.</p>}
            {recs.map((r) => (
              <button key={r.rec_id} onClick={() => setSel(r.rec_id)}
                className={`w-full text-left rounded-xl border px-3.5 py-3 transition ${sel === r.rec_id ? "border-emerald/50 bg-emerald/[0.06]" : "border-line bg-white/[0.015] hover:bg-white/[0.04]"}`}>
                <div className="flex items-center justify-between gap-2">
                  <div className="text-sm font-medium">{r.driver_id} <span className="text-muted font-normal">· {r.vehicle_id}</span></div>
                  <Badge tone={STATUS_TONE[r.status]}>{r.status}</Badge>
                </div>
                <div className="mt-1 text-xs text-muted">
                  {r.action === "charge" ? <>Go to the <span className="text-warn">nearest charging hub</span></> :
                    <>{r.from_zone_name} → <span className="text-emerald">{r.dest_zone_name}</span> · {fmt(r.distance_km)} km · {fmt0(r.travel_time_min)} min</>}
                </div>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {r.action !== "charge" && <Badge tone="info">{r.action === "move_to_emerging_demand" ? "emerging demand" : "high demand"}</Badge>}
                  {r.soc_after_pct != null && <Badge>battery {fmt0(r.soc_now_pct)}% → {fmt0(r.soc_after_pct)}%</Badge>}
                  <Badge>expires {r.expires_time}</Badge>
                </div>
                {r.status === "pending" && (
                  <div className="mt-2.5 flex gap-2" onClick={(e) => e.stopPropagation()}>
                    <Button size="sm" variant="primary" icon={Check} onClick={() => decide(r, "accept")}>Accept</Button>
                    <Button size="sm" variant="danger" icon={X} onClick={() => decide(r, "decline")}>Decline</Button>
                  </div>
                )}
              </button>
            ))}
          </div>
        </Card>

        <div className="xl:col-span-3 space-y-4">
          <ZoneMap geojson={zones.geojson} zoneStats={Object.fromEntries((map?.zones || []).map((z) => [z.zone_id, z]))} showVehicles={false} showHeat={false}
            routes={routes} markers={markers} fitTo={fit} height={430} />
          <MapLegend items={[
            { line: true, color: "#3b82f6", label: "Customer pickup / drop route" },
            { line: true, color: "#10b981", dash: "8 6", label: "AI-recommended repositioning route" },
            { line: true, color: "#f59e0b", dash: "2 6", label: "Distance ESTIMATE (routing unavailable)" },
            { color: "#10b981", label: "Predicted high-demand waiting area" },
          ]} />
          {selected && (
            <Card title={selected.action === "charge" ? "Charging recommendation" : `Move to ${selected.dest_zone_name}`} icon={Route}
              subtitle={selected.action !== "charge" ? data.route_label : undefined}
              actions={selected.status === "pending" && <>
                <Button size="sm" variant="primary" icon={Check} onClick={() => decide(selected, "accept")}>Accept</Button>
                <Button size="sm" variant="danger" icon={X} onClick={() => decide(selected, "decline")}>Decline</Button></>}>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                {[
                  [MapPin, "Current zone", selected.from_zone_name], [Users, "Predicted demand", selected.predicted_demand != null ? `${fmt(selected.predicted_demand)} req / ${selected.horizon_min} min` : "—"],
                  [AlertTriangle, "Supply · shortage", selected.current_supply != null ? `${fmt(selected.current_supply)} · ${fmt(selected.expected_shortage)}` : "—"],
                  [Clock, "Expires", selected.expires_time],
                  [Route, "Distance (plan)", selected.distance_km != null ? `${fmt(selected.distance_km)} km` : "—"],
                  [Clock, "Travel time (plan)", selected.travel_time_min != null ? `${fmt0(selected.travel_time_min)} min` : "—"],
                  [Zap, "Battery used", selected.energy_kwh != null ? `${fmt(selected.energy_kwh, 2)} kWh (${fmt(selected.battery_pct_used)}%)` : "—"],
                  [Battery, "Battery after", selected.soc_after_pct != null ? `${fmt0(selected.soc_after_pct)}%` : `${fmt0(selected.soc_now_pct)}% now`],
                ].map(([Icon, a, b]) => (
                  <div key={a} className="rounded-xl border border-line bg-white/[0.015] px-3 py-2">
                    <div className="flex items-center gap-1.5 text-[11px] text-muted"><Icon size={12} />{a}</div>
                    <div className="mt-0.5 num">{b}</div>
                  </div>
                ))}
              </div>
              <p className="mt-3 text-sm leading-relaxed text-fg/90"><span className="text-muted">Why: </span>{selected.reason}</p>
              {route && !route.error && (
                <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
                  <Badge tone={route.verified_road_route ? "good" : "warn"}>{route.verified_road_route ? "Road route · OSRM / OpenStreetMap" : "ESTIMATE · not a verified road route"}</Badge>
                  <span className="text-muted num">from current position: {fmt(route.distance_km)} km · ~{fmt0(route.duration_min)} min in current traffic
                    {route.energy && ` · ${fmt(route.energy.energy_kwh, 2)} kWh · arrives with ${fmt0(route.energy.remaining_soc_pct)}%`}</span>
                </div>
              )}
              {route?.error && <p className="mt-2 text-xs text-warn">{route.error}</p>}
              <p className="mt-2 text-[11px] text-faint">Method: {selected.method}. Plan distances use the zone-to-zone road matrix ({selected.distance_source}); the route above is computed from the driver's exact position.</p>
            </Card>
          )}
        </div>
      </div>

      <Card title="Idle drivers right now" subtitle="Eligibility for repositioning (pre-trip mode). Use Evaluate to run the optimiser for one driver, as happens when a driver completes a trip (post-trip mode)."
        icon={Users} actions={<Button size="sm" icon={RefreshCw} onClick={reloadDrivers}>Refresh</Button>}>
        <Table rowKey="vehicle_id" maxHeight={360} dense rows={drv} columns={[
          { key: "driver_id", label: "Driver" }, { key: "vehicle_id", label: "Vehicle" }, { key: "zone_name", label: "Zone" },
          { key: "idle_min", label: "Idle (min)", align: "right", render: (r) => fmt0(r.idle_min) },
          { key: "soc_pct", label: "Battery", render: (r) => <SocBar value={r.soc_pct} /> },
          { key: "shift_left_min", label: "Shift left", align: "right", render: (r) => `${fmt0(r.shift_left_min)} min` },
          { key: "eligible", label: "Eligible", render: (r) => r.eligible ? <Badge tone="good">yes</Badge> : <span className="text-xs text-muted">{r.exclusion_reason}</span> },
          { key: "a", label: "", render: (r) => r.pending_rec_id ? <Badge tone="warn">pending</Badge> : <Button size="sm" onClick={() => evaluate(r.vehicle_id)}>Evaluate</Button> },
        ]} />
        <div className="mt-3"><Note>Drivers on a trip, driving to a pickup, charging or on a break are not listed - they cannot be repositioned.</Note></div>
      </Card>
    </div>
  );
}
