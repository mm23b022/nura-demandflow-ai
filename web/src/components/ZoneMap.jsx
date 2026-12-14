import { MapContainer, TileLayer, GeoJSON, CircleMarker, Polyline, Tooltip, Marker, useMap } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useEffect, useMemo } from "react";
import { STATUS_COLORS } from "../lib/api";

export const CHENNAI = [13.01, 80.205];
export const TILE = import.meta.env.VITE_TILE_URL || "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
export const ATTR = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

/** Colour scale for the demand gap: green (spare) -> grey -> red (short). */
export function gapColor(gap) {
  if (gap === null || gap === undefined) return "#334155";
  if (gap > 0.75) return gap > 3 ? "#dc2626" : gap > 1.75 ? "#ef4444" : "#f87171";
  if (gap < -1) return gap < -4 ? "#047857" : "#10b981";
  return "#475569";
}

export const destinationIcon = L.divIcon({
  className: "",
  html: `<div style="width:30px;height:30px;border-radius:50%;background:#10b981;border:3px solid #07090a;box-shadow:0 0 0 3px #10b98166;display:grid;place-items:center">
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#07090a" stroke-width="3" stroke-linecap="round"><path d="M12 22s7-7.5 7-12a7 7 0 1 0-14 0c0 4.5 7 12 7 12z"/><circle cx="12" cy="10" r="2.5"/></svg></div>`,
  iconSize: [30, 30], iconAnchor: [15, 15],
});

export const driverIcon = L.divIcon({
  className: "",
  html: `<div style="width:22px;height:22px;border-radius:7px;background:#f3f5f4;border:2px solid #07090a;display:grid;place-items:center;font:700 10px Inter;color:#07090a">EV</div>`,
  iconSize: [22, 22], iconAnchor: [11, 11],
});

function FitBounds({ bounds }) {
  const map = useMap();
  useEffect(() => { if (bounds) map.fitBounds(bounds, { padding: [40, 40] }); }, [bounds, map]);
  return null;
}

export default function ZoneMap({
  geojson, zoneStats = {}, metric = "gap", vehicles = [], heat = [], routes = [], markers = [],
  onZoneClick, selectedZone, height = 520, showVehicles = true, showHeat = true, fitTo, zoom = 11,
}) {
  const key = useMemo(() => JSON.stringify(Object.keys(zoneStats).map((k) => [k, zoneStats[k]?.demand_gap, zoneStats[k]?._v])) + selectedZone + metric, [zoneStats, selectedZone, metric]);
  const style = (f) => {
    const s = zoneStats[f.properties.zone_id] || {};
    const fill = metric === "gap" ? gapColor(s.demand_gap) : s._color || "#10b981";
    const op = metric === "gap" ? 0.38 : s._opacity ?? 0.3;
    const sel = selectedZone === f.properties.zone_id;
    return { color: sel ? "#f3f5f4" : "#0a0e0f", weight: sel ? 2.5 : 1, fillColor: fill, fillOpacity: op };
  };
  return (
    <div style={{ height }} className="rounded-2xl overflow-hidden border border-line">
      <MapContainer center={CHENNAI} zoom={zoom} style={{ height: "100%", width: "100%" }} scrollWheelZoom preferCanvas>
        <TileLayer url={TILE} attribution={ATTR} maxZoom={19} className="dark-tiles" />
        {fitTo && <FitBounds bounds={fitTo} />}
        {geojson && (
          <GeoJSON key={key} data={geojson} style={style}
            onEachFeature={(f, layer) => {
              const s = zoneStats[f.properties.zone_id] || {};
              layer.bindTooltip(`<b>${f.properties.zone_name}</b><br/>${s._label || ""}`, { sticky: true });
              if (onZoneClick) layer.on("click", () => onZoneClick(f.properties.zone_id));
            }} />
        )}
        {showHeat && heat.map((h, i) => (
          <CircleMarker key={`h${i}`} center={[h[0], h[1]]} radius={9} pathOptions={{ stroke: false, fillColor: "#f59e0b", fillOpacity: 0.12 }} />
        ))}
        {routes.map((r, i) => (
          <Polyline key={`r${i}`} positions={r.positions}
            pathOptions={{ color: r.color, weight: r.weight || 4, dashArray: r.dash, opacity: r.opacity ?? 0.95 }}>
            {r.label && <Tooltip sticky>{r.label}</Tooltip>}
          </Polyline>
        ))}
        {showVehicles && vehicles.map((v) => (
          <CircleMarker key={v.vehicle_id} center={[v.lat, v.lon]} radius={v.status === "idle" ? 4.5 : 3.5}
            pathOptions={{ color: "#07090a", weight: 1, fillColor: STATUS_COLORS[v.status] || "#94a3a0", fillOpacity: 0.95 }}>
            <Tooltip>{v.vehicle_id} · {v.status.replace("_", " ")} · {Math.round(v.soc_pct)}%</Tooltip>
          </CircleMarker>
        ))}
        {markers.map((m, i) => (
          <Marker key={`m${i}`} position={m.position} icon={m.icon}>
            {m.label && <Tooltip direction="top" offset={[0, -14]} permanent={m.permanent}>{m.label}</Tooltip>}
          </Marker>
        ))}
      </MapContainer>
    </div>
  );
}

export function MapLegend({ items }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-[11px] text-muted">
      {items.map((it) => (
        <span key={it.label} className="inline-flex items-center gap-1.5">
          {it.line ? (
            <svg width="26" height="6"><line x1="0" y1="3" x2="26" y2="3" stroke={it.color} strokeWidth="3" strokeDasharray={it.dash || "0"} /></svg>
          ) : (
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: it.color }} />
          )}
          {it.label}
        </span>
      ))}
    </div>
  );
}
