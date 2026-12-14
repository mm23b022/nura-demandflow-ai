"""Every API endpoint responds; recommendations can be accepted/declined; settings validate."""
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    import os
    os.environ["NURA_LIVE_AUTOSTART"] = "false"
    from server.main import app
    with TestClient(app) as c:
        c.post("/api/sim/control", json={"action": "pause"})
        yield c


GETS = ["/api/health", "/api/meta", "/api/zones", "/api/overview", "/api/map?horizon=30", "/api/map?horizon=60",
        "/api/forecast", "/api/supply-demand?horizon=60", "/api/drivers/idle", "/api/recommendations",
        "/api/vehicles", "/api/vehicles/NV001/telemetry", "/api/sim/state", "/api/models",
        "/api/models/demand/evaluation?horizon=30", "/api/models/energy/evaluation", "/api/settings",
        "/api/data/files", "/api/experiments/summary"]


@pytest.mark.parametrize("path", GETS)
def test_get_endpoints(client, path):
    r = client.get(path)
    assert r.status_code == 200, r.text[:300]


def test_bad_inputs_rejected(client):
    assert client.get("/api/map?horizon=45").status_code == 422
    assert client.post("/api/sim/control", json={"action": "fly"}).status_code == 422
    assert client.post("/api/energy/predict", json={"vehicle_id": "NV001", "distance_km": -3}).status_code == 422
    r = client.get("/api/data/download/..%2F..%2Fsrc%2Fconfig.py")
    assert r.status_code == 404 or "OptimisationConfig" not in r.text
    assert client.get("/api/data/download/not_a_file.csv").status_code == 404
    r = client.get("/..%2F..%2Fsrc%2Fconfig.py")                  # SPA route must not leak project files
    assert "OptimisationConfig" not in r.text


def test_overview_numbers_are_consistent(client):
    o = client.get("/api/overview").json()
    f = o["fleet"]
    assert f["total"] == sum(f["by_status"].values())
    assert o["data_label"].startswith("SYNTHETIC")


def test_recommendation_decision_flow(client):
    client.post("/api/sim/control", json={"action": "reset", "strategy": "C", "scenario": "weekday_normal", "seed": 1})
    pend = []
    for _ in range(12):
        client.post("/api/sim/control", json={"action": "step", "minutes": 5})
        pend = client.get("/api/recommendations?status=pending").json()["recommendations"]
        if len(pend) >= 2:
            break
    assert pend, "no pending recommendation produced"
    r = client.post(f"/api/recommendations/{pend[0]['rec_id']}/decision", json={"decision": "accept"})
    assert r.status_code == 200 and r.json()["recommendation"]["status"] == "accepted"
    assert client.post(f"/api/recommendations/{pend[0]['rec_id']}/decision", json={"decision": "decline"}).status_code == 409
    if len(pend) > 1:
        r = client.post(f"/api/recommendations/{pend[1]['rec_id']}/decision", json={"decision": "decline"})
        assert r.json()["recommendation"]["status"] == "declined"
    route = client.get(f"/api/route?rec_id={pend[0]['rec_id']}").json()
    assert route["source"] in ("osrm", "fallback_estimate") and "SUGGESTED" in route["label"]


def test_energy_endpoint(client):
    r = client.post("/api/energy/predict", json={"vehicle_id": "NV010", "distance_km": 6}).json()
    assert r["energy_kwh"] > 0 and isinstance(r["is_safe"], bool)


def test_settings_update_and_restore(client):
    old = client.get("/api/settings").json()["battery"]["min_reserve_pct"]
    r = client.put("/api/settings", json={"battery": {"min_reserve_pct": 22}})
    assert r.json()["battery"]["min_reserve_pct"] == 22
    client.put("/api/settings", json={"battery": {"min_reserve_pct": old}})


def test_lab_job(client):
    j = client.post("/api/lab/run", json={"scenario": "weekend", "fleet_size": 120, "seed": 3, "strategies": ["A"]}).json()
    for _ in range(120):
        s = client.get(f"/api/jobs/{j['job_id']}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(1)
    assert s["status"] == "done", s.get("message")
    res = client.get(f"/api/jobs/{j['job_id']}?include_result=true").json()["result"]
    assert res["fleet_size"] == 120 and res["strategies"]["A_no_repositioning"]["frames"]
