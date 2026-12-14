"""
Chennai geography used by the synthetic generator.

- 18 operational zones placed on real Chennai neighbourhood centre points.
- Zone boundaries are Voronoi cells around those points, clipped to an
  approximate Chennai service area (land side of the coastline).
- Each zone also gets its H3 cell id (Uber's hexagon grid) for joining.
- Zone-to-zone road distance and travel time come from the OSRM routing
  engine on OpenStreetMap roads when reachable. If OSRM is not reachable, a
  clearly labelled straight-line x detour-factor ESTIMATE is used instead.

The zone list, demand levels and zone types are SYNTHETIC assumptions for a
demonstration. They are not NURA's real service zones.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import h3
import numpy as np
import pandas as pd
import requests
from shapely.geometry import MultiPoint, Point, Polygon, mapping
from shapely.ops import voronoi_diagram

from src.config import OSRM_URL, OSRM_TIMEOUT_S

# zone_id, name, lat, lon, zone_type, relative demand weight, has charging hub
ZONES_RAW = [
    ("Z01", "Guindy",              13.0067, 80.2206, "transit",     1.15, True),
    ("Z02", "Velachery",           12.9791, 80.2185, "residential", 1.25, True),
    ("Z03", "T. Nagar",            13.0418, 80.2341, "commercial",  1.35, False),
    ("Z04", "Adyar",               13.0012, 80.2565, "residential", 1.05, False),
    ("Z05", "Anna Nagar",          13.0850, 80.2101, "residential", 1.15, True),
    ("Z06", "Egmore",              13.0732, 80.2609, "transit",     1.10, True),
    ("Z07", "Chennai Central",     13.0827, 80.2757, "transit",     1.20, False),
    ("Z08", "Mylapore",            13.0368, 80.2676, "residential", 0.95, False),
    ("Z09", "Tambaram",            12.9249, 80.1000, "transit",     1.00, False),
    ("Z10", "Porur",               13.0382, 80.1565, "residential", 0.85, True),
    ("Z11", "Vadapalani",          13.0500, 80.2121, "commercial",  1.00, False),
    ("Z12", "Nungambakkam",        13.0569, 80.2425, "office",      0.95, False),
    ("Z13", "Sholinganallur (OMR)",12.9010, 80.2279, "office",      1.05, False),
    ("Z14", "Perungudi",           12.9654, 80.2461, "office",      0.95, True),
    ("Z15", "Koyambedu",           13.0694, 80.1948, "transit",     1.10, False),
    ("Z16", "Chepauk-Triplicane",  13.0630, 80.2800, "event",       0.75, False),
    ("Z17", "Thiruvanmiyur",       12.9830, 80.2594, "residential", 0.80, False),
    ("Z18", "Chromepet",           12.9516, 80.1462, "residential", 0.80, False),
]

# Approximate Chennai service-area polygon (lon, lat). The east edge follows
# the coastline roughly so no zone extends into the Bay of Bengal.
SERVICE_AREA_LONLAT = [
    (80.060, 12.880), (80.060, 13.125), (80.300, 13.125), (80.296, 13.090),
    (80.288, 13.060), (80.283, 13.030), (80.276, 13.000), (80.268, 12.970),
    (80.259, 12.940), (80.252, 12.900), (80.248, 12.880),
]


@dataclass
class ChargingHub:
    hub_id: str
    zone_id: str
    lat: float
    lon: float
    n_chargers: int


def zones_dataframe() -> pd.DataFrame:
    """Return the 18 zones with Voronoi polygons, H3 ids and areas."""
    df = pd.DataFrame(ZONES_RAW, columns=[
        "zone_id", "zone_name", "lat", "lon", "zone_type", "demand_weight", "has_charging_hub"])
    area = Polygon(SERVICE_AREA_LONLAT)
    pts = MultiPoint([Point(lon, lat) for lat, lon in zip(df.lat, df.lon)])
    cells = voronoi_diagram(pts, envelope=area.buffer(0.3))
    polys = []
    for lat, lon in zip(df.lat, df.lon):
        p = Point(lon, lat)
        cell = next(c for c in cells.geoms if c.contains(p))
        polys.append(cell.intersection(area))
    df["polygon"] = polys
    df["polygon_wkt"] = [p.wkt for p in polys]
    # Area in km^2 using a local equirectangular approximation (good enough at city scale)
    km_per_deg_lat = 110.57
    km_per_deg_lon = 111.32 * math.cos(math.radians(13.0))
    df["area_km2"] = [round(p.area * km_per_deg_lat * km_per_deg_lon, 2) for p in polys]
    df["h3_res7"] = [h3.latlng_to_cell(lat, lon, 7) for lat, lon in zip(df.lat, df.lon)]
    return df


def charging_hubs(zones: pd.DataFrame, chargers_per_hub: int = 10) -> list[ChargingHub]:
    hubs = []
    for i, row in enumerate(zones[zones.has_charging_hub].itertuples(), start=1):
        # Hub placed slightly off the zone centre (a depot is rarely at the exact centre)
        hubs.append(ChargingHub(f"HUB{i:02d}", row.zone_id, row.lat + 0.004, row.lon - 0.003, chargers_per_hub))
    return hubs


def zones_geojson(zones: pd.DataFrame) -> dict:
    features = []
    for row in zones.itertuples():
        features.append({
            "type": "Feature",
            "properties": {"zone_id": row.zone_id, "zone_name": row.zone_name, "zone_type": row.zone_type,
                           "lat": row.lat, "lon": row.lon, "h3_res7": row.h3_res7, "area_km2": row.area_km2},
            "geometry": mapping(row.polygon),
        })
    return {"type": "FeatureCollection", "features": features}


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km. Works on numbers or numpy arrays."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def travel_matrix(zones: pd.DataFrame, use_osrm: bool = True) -> pd.DataFrame:
    """
    Zone-centre to zone-centre road distance (km) and free-flow duration (min).

    source = "osrm_road_network"  -> real OpenStreetMap road distance from OSRM
    source = "fallback_estimate"  -> straight-line x 1.35 detour factor at 22 km/h
                                     (an ESTIMATE, never shown as a road route)
    """
    n = len(zones)
    lats, lons = zones.lat.values, zones.lon.values
    dist = dur = None
    source = "fallback_estimate"
    if use_osrm:
        coords = ";".join(f"{lon},{lat}" for lat, lon in zip(lats, lons))
        try:
            r = requests.get(f"{OSRM_URL}/table/v1/driving/{coords}",
                             params={"annotations": "distance,duration"}, timeout=OSRM_TIMEOUT_S * 3)
            r.raise_for_status()
            js = r.json()
            if js.get("code") == "Ok":
                dist = np.array(js["distances"], dtype=float) / 1000.0
                dur = np.array(js["durations"], dtype=float) / 60.0
                source = "osrm_road_network"
        except Exception as exc:  # network blocked, timeout, server error
            print(f"[travel_matrix] OSRM not reachable ({exc}); using fallback estimate")
    if dist is None:
        straight = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])
        dist = straight * 1.35
        dur = dist / 22.0 * 60.0
    rows = []
    for i in range(n):
        for j in range(n):
            rows.append((zones.zone_id.iloc[i], zones.zone_id.iloc[j],
                         round(float(dist[i, j]), 3), round(float(dur[i, j]), 2), source))
    return pd.DataFrame(rows, columns=["from_zone_id", "to_zone_id", "road_distance_km",
                                       "freeflow_duration_min", "source"])


def random_point_in_polygon(poly: Polygon, rng: np.random.Generator, centre=None, spread_km=1.2):
    """Sample a point inside a zone, concentrated around the zone centre (people cluster near hubs)."""
    minx, miny, maxx, maxy = poly.bounds
    for _ in range(50):
        if centre is not None:
            lon = centre[1] + rng.normal(0, spread_km / 108.0)
            lat = centre[0] + rng.normal(0, spread_km / 111.0)
        else:
            lon, lat = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        if poly.contains(Point(lon, lat)):
            return lat, lon
    return (centre if centre is not None else (poly.centroid.y, poly.centroid.x))
