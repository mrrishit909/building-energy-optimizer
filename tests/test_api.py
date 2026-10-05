"""Integration, end-to-end and security tests against a real Postgres."""
import datetime

import pytest

from core import db, jobs, scenario

from .conftest import bearer

OP, ENG, ADMIN, OTHER = bearer("acme", "operator"), bearer("acme", "engineer"), bearer("acme", "admin"), bearer("other", "engineer")


@pytest.fixture(scope="module")
def demo(client):
    results, _ = scenario.run(client, drain=jobs.drain)
    return results


def test_seed_forecast_beats_last_week(seeded):
    m = seeded["metrics"]
    assert m["model"]["mape"] < m["baseline"]["mape"] and m["model"]["daily_peak_mape"] < m["baseline"]["daily_peak_mape"]


def test_demo_journey_end_to_end(demo):
    s = demo["stream"]["result"]
    assert s["stored"] == 8 * 7 * 1440 - 90 and s["missing"] == 90 and s["quality"]["stuck"] >= 30 and s["quality"]["out_of_range"] == 0
    f = next(x for x in demo["faults"]["items"] if x["building"] == "Harbor Tower")
    assert f["fault_type"] == "chiller_degradation" and f["evidence"]["cop_ratio_recent"] < 0.85 and float(f["estimated_cost_per_day"]) > 10
    fc = demo["fc"]
    assert fc["spike"] and fc["models_disagree"] and fc["peak_kw_physics_model"] > fc["peak_kw_learned_model"] and len(fc["load_kw"]) == 24
    p = demo["plan"]
    assert p["safety_violations"] == [] and p["expected"]["plan"]["energy_cost"] < p["expected"]["fixed_schedule"]["energy_cost"]
    assert p["expected"]["plan"]["peak_kw"] < p["expected"]["fixed_schedule"]["peak_kw"]
    assert 21.5 <= p["expected"]["occupied_zone_min_c"] and p["expected"]["occupied_zone_max_c"] <= 24.5 + 1e-6
    assert demo["unsafe"]["code"] == "outside_comfort_envelope" and demo["denied"]["status"] == 403
    r = demo["run"]["result"]
    assert r["comfort_violation_minutes"] <= 30 and r["actual"]["energy_cost"] < r["fixed_schedule"]["energy_cost"] and r["actual"]["peak_kw"] < r["fixed_schedule"]["peak_kw"]
    v = demo["sav"]
    assert v["simulator_truth"]["cost"] > 0 and v["measured"]["cost"]["savings"] > 0 and v["measured"]["cost"]["established"]
    assert len(v["measured"]["cost"]["daily_actual"]) == 7 and len(v["hourly"]["meter_kw"]) == 168
    assert demo["audit"]["chain_valid"] and {"telemetry.streamed", "control.planned", "control.rejected", "control.approved", "control.executed"} <= {e["action"] for e in demo["audit"]["events"]}


def test_actions_are_executed_once_and_dispatch_needs_approval(client, demo):
    bid = demo["b"]["items"][0]["id"]
    assert client.post("/v1/simulator:advance", headers=OP, json={"building_id": bid, "days": 1}).json()["code"] == "controls_not_approved"       # the approved pair was consumed
    assert client.post(f"/v1/control-actions/{demo['plan']['actions'][0]['id']}:approve", headers=ENG).json()["code"] == "not_approvable"


def test_telemetry_batch_is_idempotent_validated_and_tenant_scoped(client, demo):
    with db.tx() as c:
        mine = c.execute("SELECT s.id FROM sensors s JOIN equipment e ON e.id = s.equipment_id JOIN buildings b ON b.id = e.building_id JOIN tenants t ON t.id = b.tenant_id WHERE t.name LIKE 'Acme%%' AND s.metric = 'zone_temp' LIMIT 1").fetchone()["id"]
    ts = datetime.datetime(2030, 1, 1, tzinfo=datetime.UTC)
    body = {"readings": [{"sensor_id": str(mine), "ts": (ts + datetime.timedelta(minutes=i)).isoformat(), "value": v} for i, v in enumerate([22.5, 22.6, 80.0])]}
    a = client.post("/v1/telemetry:batch", headers=OP, json=body).json()
    assert a["stored"] == 3 and a["quality"] == {"ok": 2, "out_of_range": 1, "stuck": 0}
    assert client.post("/v1/telemetry:batch", headers=OP, json=body).json() == {**a, "stored": 0, "duplicates_ignored": 3}
    r = client.post("/v1/telemetry:batch", headers=OTHER, json=body)                # another tenant cannot write to this sensor
    assert r.status_code == 422 and r.json()["code"] == "unknown_sensor"
    assert client.post("/v1/telemetry:batch", headers=OP, json={"readings": []}).status_code == 422


@pytest.mark.parametrize("headers,method,path,body,expected", [
    ({}, "GET", "/v1/buildings", None, 401),
    (OP, "GET", "/v1/buildings", None, 200),
    (OP, "POST", "/v1/buildings/00000000-0000-0000-0000-000000000000/optimize", {}, 403),
    (ENG, "GET", "/v1/audit", None, 403),
    (ADMIN, "GET", "/v1/audit", None, 200),
])
def test_authorization_matrix(client, headers, method, path, body, expected):
    assert client.request(method, path, headers=headers, json=body).status_code == expected


def test_tenant_isolation(client, demo):
    bid = demo["b"]["items"][0]["id"]
    for path in (f"/v1/buildings/{bid}/state", f"/v1/buildings/{bid}/forecast", f"/v1/savings?building_id={bid}"):
        assert client.get(path, headers=OTHER).status_code == 404
    assert client.post(f"/v1/buildings/{bid}/optimize", headers=OTHER, json={}).status_code == 404
    assert client.post("/v1/simulator:stream", headers=OTHER, json={"building_id": bid}).status_code == 404
    assert len(client.get("/v1/buildings", headers=OTHER).json()["items"]) == 2 and len(client.get("/v1/buildings", headers=OP).json()["items"]) == 20
    assert all(f["building"] != "Harbor Tower" for f in client.get("/v1/faults?status=resolved", headers=OTHER).json()["items"])
