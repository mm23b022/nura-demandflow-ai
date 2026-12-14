"""
Component F - route recommendation (OpenStreetMap + OSRM).

get_route() asks OSRM for a road-following route. The result always says where it
came from:

  source="osrm"              -> real road geometry on OpenStreetMap roads (verified=True)
  source="fallback_estimate" -> OSRM unreachable; straight line x 1.35 detour factor.
                                verified=False, geometry is only the two end points and the
                                dashboard draws it as an ESTIMATE, never as a road route.

Results are cached in memory and in data/processed/route_cache.json.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import requests

from src.common.energy_physics import FREE_FLOW_SPEED_KMPH
from src.config import OSRM_TIMEOUT_S, OSRM_URL, PROCESSED_DIR, ROUTING_ENABLED
from src.data_generation.chennai import haversine_km

REPOSITION_LABEL = "NURA DEMAND ROUTE — SUGGESTED, NOT A CUSTOMER BOOKING."
DETOUR_FACTOR = 1.35
_CACHE: dict[str, dict] = {}
_LOCK = threading.Lock()
_CACHE_FILE = PROCESSED_DIR / "route_cache.json"


def _key(a, b):
    return f"{a[0]:.5f},{a[1]:.5f}|{b[0]:.5f},{b[1]:.5f}"


def _load_cache():
    if not _CACHE and _CACHE_FILE.exists():
        try:
            _CACHE.update(json.loads(_CACHE_FILE.read_text()))
        except Exception:
            pass


def _save_cache():
    try:
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_FILE.write_text(json.dumps(_CACHE))
    except Exception:
        pass


def fallback_route(origin, dest, congestion: float = 1.4) -> dict:
    straight = float(haversine_km(origin[0], origin[1], dest[0], dest[1]))
    km = straight * DETOUR_FACTOR
    minutes = km / (FREE_FLOW_SPEED_KMPH / congestion) * 60
    return {"source": "fallback_estimate", "verified_road_route": False,
            "geometry": [list(origin), list(dest)], "distance_km": round(km, 2),
            "duration_min": round(minutes, 1), "straight_line_km": round(straight, 2),
            "note": "Routing service unavailable: ESTIMATED distance (straight line x 1.35). "
                    "Not a verified road route."}


def get_route(origin: tuple[float, float], dest: tuple[float, float], congestion: float = 1.4,
              osrm_url: str = OSRM_URL, use_cache: bool = True, timeout: float = OSRM_TIMEOUT_S) -> dict:
    """origin/dest are (lat, lon). Returns geometry as a list of [lat, lon] points."""
    k = _key(origin, dest)
    with _LOCK:
        _load_cache()
        if use_cache and k in _CACHE:
            r = dict(_CACHE[k])
            if "freeflow_duration_min" in r:
                r["duration_min"] = round(r["freeflow_duration_min"] * congestion * 1.15 + 1.0, 1)
            r["cached"] = True
            return r
    if not ROUTING_ENABLED:
        return fallback_route(origin, dest, congestion)
    try:
        url = f"{osrm_url}/route/v1/driving/{origin[1]},{origin[0]};{dest[1]},{dest[0]}"
        resp = requests.get(url, params={"overview": "full", "geometries": "geojson", "steps": "false"},
                            timeout=timeout)
        resp.raise_for_status()
        js = resp.json()
        if js.get("code") != "Ok" or not js.get("routes"):
            raise RuntimeError(js.get("message", "no route"))
        rt = js["routes"][0]
        geom = [[round(lat, 6), round(lon, 6)] for lon, lat in rt["geometry"]["coordinates"]]
        km = rt["distance"] / 1000
        ff_min = rt["duration"] / 60
        out = {"source": "osrm", "verified_road_route": True, "geometry": geom, "distance_km": round(km, 2),
               "freeflow_duration_min": round(ff_min, 2),
               # OSRM durations assume a car in free flow; autos are slower and traffic adds delay
               "duration_min": round(ff_min * congestion * 1.15 + 1.0, 1),
               "note": "Road-following route from OSRM on OpenStreetMap data (© OpenStreetMap contributors)."}
        with _LOCK:
            _CACHE[k] = out
            _save_cache()
        return dict(out, cached=False)
    except Exception as exc:
        r = fallback_route(origin, dest, congestion)
        r["error"] = str(exc)[:200]
        return r
