"""Route generation and fallback behaviour."""
import src.routing.osrm as osrm


class _Resp:
    def __init__(self, js): self.js = js
    def raise_for_status(self): pass
    def json(self): return self.js


def test_osrm_success_parses_geometry(monkeypatch):
    js = {"code": "Ok", "routes": [{"distance": 5230.0, "duration": 600.0,
                                    "geometry": {"coordinates": [[80.22, 13.00], [80.215, 12.99], [80.218, 12.979]]}}]}
    monkeypatch.setattr(osrm.requests, "get", lambda *a, **k: _Resp(js))
    monkeypatch.setattr(osrm, "ROUTING_ENABLED", True)
    r = osrm.get_route((13.00, 80.22), (12.979, 80.218), use_cache=False)
    assert r["source"] == "osrm" and r["verified_road_route"] is True
    assert r["geometry"][0] == [13.0, 80.22]          # converted from [lon, lat] to [lat, lon]
    assert r["distance_km"] == 5.23


def test_fallback_is_labelled_estimate(monkeypatch):
    def boom(*a, **k): raise ConnectionError("network down")
    monkeypatch.setattr(osrm.requests, "get", boom)
    monkeypatch.setattr(osrm, "ROUTING_ENABLED", True)
    r = osrm.get_route((13.00, 80.22), (12.979, 80.218), use_cache=False)
    assert r["source"] == "fallback_estimate" and r["verified_road_route"] is False
    assert len(r["geometry"]) == 2 and "ESTIMATE" in r["note"].upper()
    assert r["distance_km"] > r["straight_line_km"]


def test_reposition_label():
    assert osrm.REPOSITION_LABEL == "NURA DEMAND ROUTE — SUGGESTED, NOT A CUSTOMER BOOKING."
