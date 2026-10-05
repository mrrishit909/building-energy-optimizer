"""Public API (modular monolith). Blueprint services map to: telemetry-service + sensor-quality (ingest), fault-detection
(be/faults.py), forecast-service (be/forecast.py), optimizer (be/mpc.py), control-gateway (approval + safety envelope),
mrv-service (be/mv.py). The buildings themselves are simulated (be/sim.py).

    uvicorn be.api:app          python -m core.jobs be.api      # the worker
"""
import datetime
import pickle
import uuid

import numpy as np
from fastapi import Depends, Header
from fastapi.encoders import jsonable_encoder
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from core import audit, db, jobs
from core.app import Ctx, Problem, create_app, run

from . import faults, forecast, mpc, mv, sim
from .seed import SENSORS, store_faults

READ = {"buildings:read", "jobs:read"}
PERMISSIONS = {"operator": READ | {"telemetry:write", "simulate"}, "engineer": READ | {"telemetry:write", "simulate", "optimize", "controls:approve"},
               "admin": READ | {"telemetry:write", "simulate", "optimize", "controls:approve", "audit:read"}}
app = create_app("building-energy-optimizer", PERMISSIONS)
auth = app.state.auth
IdemKey = Header(None, alias="Idempotency-Key")
HCOLS = {"meter_kw": "meter_kw", "oat": "oat_c", "occ": "occupancy", "cooling_kw": "cooling_kw", "chiller_kw": "chiller_kw", "heating_kw": "heating_kw", "zone_meas": "zone_c",
         "return_temp": "return_c", "mixed_temp": "mixed_c", "damper_cmd": "damper_cmd", "zone": "zone_true_c"}
_model = {}


def get_building(c, bid, lock=False):
    b = c.execute("SELECT * FROM buildings WHERE id = %s" + (" FOR UPDATE" if lock else ""), [bid]).fetchone()      # RLS: another tenant's building is a 404
    if not b:
        raise Problem(404, "building_not_found")
    b["equipment"] = {e["equipment_type"]: e["id"] for e in c.execute("SELECT id, equipment_type FROM equipment WHERE building_id = %s", [bid])}
    b["sim"] = c.execute("SELECT ts, state FROM sim_state WHERE building_id = %s", [bid]).fetchone()
    b["comfort"] = c.execute("SELECT occupied_temp_min AS lo, occupied_temp_max AS hi FROM comfort_zones WHERE building_id = %s", [bid]).fetchone()
    return b


def hourly(c, bid, hours=None):
    rows = c.execute(f"SELECT ts, {', '.join(HCOLS.values())} FROM building_hourly WHERE building_id = %s ORDER BY ts DESC {'LIMIT %s' if hours else ''}",
                     [bid, hours] if hours else [bid]).fetchall()[::-1]
    return [r["ts"] for r in rows], {k: np.array([r[col] for r in rows], float) for k, col in HCOLS.items()}


def weather(c, bid, start, hours):
    rows = c.execute("SELECT oat_c, oat_forecast_c FROM weather WHERE building_id = %s AND ts >= %s ORDER BY ts LIMIT %s", [bid, start, hours]).fetchall()
    if len(rows) < hours:
        raise Problem(409, "no_weather", "the simulated weather series does not extend that far")
    return np.array([r["oat_c"] for r in rows]), np.array([r["oat_forecast_c"] for r in rows])


def arr(p):
    return {k: np.array([v]) for k, v in p.items()}


def health_series(state, hours, per_hour):
    return np.repeat(np.clip(state["health_now"] + state["health_per_hour"] * np.arange(hours), 0.5, 1.0), per_hour)[None, :]


def ingest(c, readings):
    """telemetry-service + sensor-quality: tag each reading, then store. `readings` = [(sensor id, ts, value)].
    Sensors outside the caller's tenant are rejected. A reading already stored (same sensor and time) is ignored."""
    meta = {r["id"]: r for r in c.execute("""SELECT s.id, s.min_valid, s.max_valid FROM sensors s JOIN equipment e ON e.id = s.equipment_id JOIN buildings b ON b.id = e.building_id
                                              WHERE s.id = ANY(%s)""", [list({r[0] for r in readings})])}
    unknown = {r[0] for r in readings} - meta.keys()
    if unknown:
        raise Problem(422, "unknown_sensor", f"{len(unknown)} sensor id(s) do not belong to this tenant")
    by_sensor = {}
    for sid, ts, value in readings:
        by_sensor.setdefault(sid, []).append((ts, value))
    rows, counts = [], {"ok": 0, "out_of_range": 0, "stuck": 0}
    for sid, series in by_sensor.items():
        series.sort()
        q = faults.sensor_quality([v for _, v in series], float(meta[sid]["min_valid"]), float(meta[sid]["max_valid"]))
        for (ts, value), quality in zip(series, q):
            rows.append((sid, ts, value, quality))
            counts[quality] += 1
    c.execute("CREATE TEMP TABLE incoming (LIKE telemetry) ON COMMIT DROP")
    db.copy(c, "incoming", ["sensor_id", "ts", "value", "quality"], rows)
    stored = c.execute("INSERT INTO telemetry SELECT * FROM incoming ON CONFLICT DO NOTHING").rowcount
    c.execute("DROP TABLE incoming")
    return {"received": len(rows), "stored": stored, "duplicates_ignored": len(rows) - stored, "quality": counts}


def rollup(c, bid, start, out, tout, occ_hourly, per_hour):
    h = sim.hourly(out, per_hour)
    h["oat"], h["occ"] = tout[None, :], occ_hourly[None, :]
    n = len(occ_hourly)
    data = np.column_stack([h[k][0][:n] for k in HCOLS]).tolist()
    db.many(c, f"""INSERT INTO building_hourly (building_id, ts, {', '.join(HCOLS.values())}) VALUES (%s,%s,{','.join(['%s'] * len(HCOLS))})
                   ON CONFLICT (building_id, ts) DO NOTHING""", [(bid, start + datetime.timedelta(hours=i), *row) for i, row in enumerate(data)])


def rescan_faults(c, b):
    ts, h = hourly(c, b["id"])
    found = faults.detect(h, b["model_params"])
    store_faults(c, b["equipment"], found, ts[0], len(ts) // 24 - 4)
    return found


# ---------------------------------------------------------------- telemetry

class Reading(BaseModel):
    sensor_id: uuid.UUID
    ts: datetime.datetime
    value: float


class BatchIn(BaseModel):
    readings: list[Reading] = Field(min_length=1, max_length=50_000)


@app.post("/v1/telemetry:batch", status_code=201, tags=["telemetry"], summary="Batch sensor ingestion with quality tagging (idempotent per sensor and timestamp)")
def telemetry_batch(body: BatchIn, ctx: Ctx = Depends(auth("telemetry:write"))):
    with db.tx(ctx.tenant_id) as c:
        return jsonable_encoder(ingest(c, [(r.sensor_id, r.ts, r.value) for r in body.readings]))


class StreamIn(BaseModel):
    building_id: uuid.UUID
    days: int = Field(7, ge=1, le=7)


@app.post("/v1/simulator:stream", status_code=202, tags=["simulator"], summary="Run the simulated building forward and stream its 1-minute telemetry through ingestion (job)")
def stream(body: StreamIn, ctx: Ctx = Depends(auth("simulate")), idem: str | None = IdemKey):
    def work(c):
        get_building(c, body.building_id)
        return 202, jobs.enqueue(c, ctx, "sim.stream", {"building_id": str(body.building_id), "days": body.days})
    return run(ctx, idem, body, work)


@jobs.handler("sim.stream")
def stream_job(c, job):
    b = get_building(c, job["payload"]["building_id"], lock=True)
    days, start, st, p = job["payload"]["days"], b["sim"]["ts"], b["sim"]["state"], b["model_params"]
    hours = days * 24
    truth, _ = weather(c, b["id"], start, hours)
    occ = sim.occupancy(hours, start.weekday())
    ts_, oc, hod = sim.step_inputs(truth[None, :], occ, 0, 60)
    rng = np.random.default_rng(int(start.timestamp()) % 2**31)
    out, end = sim.run(arr(p), ts_, oc, hod, 1 / 60, {"T": np.array([st["T"]]), "soc": np.array([st["soc"]])}, faults={"health": health_series(st, hours, 60)}, rng=rng, noise=0.08)
    out["oat"] = ts_
    sensor = {r["metric"]: r["id"] for r in c.execute("SELECT s.id, s.metric FROM sensors s JOIN equipment e ON e.id = s.equipment_id WHERE e.building_id = %s", [b["id"]])}
    minutes = [start + datetime.timedelta(minutes=i) for i in range(hours * 60)]
    readings, expected = [], 0
    for metric, (_, _, _, _, key) in SENSORS.items():
        v = np.round(out[key][0] + rng.normal(0, 0.02, hours * 60), 3)
        if metric.endswith(("_kw", "_kwh")):
            v = np.maximum(v, 0)                               # a power meter does not read below zero
        keep = np.ones(len(v), bool)
        if metric == "zone_temp":
            keep[3000:3090] = False                              # a 90-minute network drop-out
        if metric == "return_air_temp":
            v[5000:5045] = v[5000]                               # a frozen sensor
        expected += len(v)
        readings += [(sensor[metric], minutes[i], float(v[i])) for i in np.flatnonzero(keep)]
    got = ingest(c, readings)
    rollup(c, b["id"], start, out, truth, occ, 60)
    end_ts = start + datetime.timedelta(hours=hours)
    c.execute("UPDATE sim_state SET ts = %s, state = %s WHERE building_id = %s",
              [end_ts, Jsonb({**st, "T": float(end["T"][0]), "soc": float(end["soc"][0]), "health_now": float(health_series(st, hours + 1, 1)[0, -1])}), b["id"]])
    found = rescan_faults(c, b)
    h = sim.hourly(out, 60)
    ctx = Ctx(job["tenant_id"], uuid.UUID(job["payload"]["actor_id"]), "worker", "system")
    audit.record(c, ctx, "telemetry.streamed", "building", b["id"], {"days": days, "readings": got["stored"], "detector": faults.VERSION})
    return {"building": b["name"], "from": start, "to": end_ts, **got, "missing": expected - got["received"], "sensors": len(sensor),
            "faults_detected": [{"type": f["type"], "cost_per_day": f["cost_per_day"]} for f in found if f["last_day"] >= len(minutes) // 1440 + 360],
            "hourly": {"ts": [start + datetime.timedelta(hours=i) for i in range(hours)], "meter_kw": np.round(h["meter_kw"][0], 1).tolist(), "zone_c": np.round(h["zone_meas"][0], 2).tolist(),
                       "oat_c": np.round(truth, 1).tolist(), "chiller_kw": np.round(h["chiller_kw"][0], 1).tolist()}}


# ---------------------------------------------------------------- building-api: reads

@app.get("/v1/buildings", tags=["buildings"], summary="Portfolio list")
def buildings(name: str | None = None, ctx: Ctx = Depends(auth("buildings:read"))):
    with db.tx(ctx.tenant_id) as c:
        rows = c.execute("""SELECT b.id, b.name, b.floor_area_sqft,
                                   (SELECT count(*) FROM faults f JOIN equipment e ON e.id = f.equipment_id WHERE e.building_id = b.id AND f.status = 'open') AS open_faults
                              FROM buildings b WHERE %s::text IS NULL OR b.name = %s ORDER BY b.name""", [name, name]).fetchall()
    return jsonable_encoder({"items": rows})


@app.get("/v1/buildings/{bid}/state", tags=["buildings"], summary="Live energy, comfort and equipment state")
def state(bid: uuid.UUID, ctx: Ctx = Depends(auth("buildings:read"))):
    with db.tx(ctx.tenant_id) as c:
        b = get_building(c, bid)
        ts, h = hourly(c, bid, 48)
        open_faults = c.execute("SELECT count(*) AS n FROM faults f JOIN equipment e ON e.id = f.equipment_id WHERE e.building_id = %s AND f.status = 'open'", [bid]).fetchone()["n"]
    lo, hi = float(b["comfort"]["lo"]), float(b["comfort"]["hi"])
    busy = h["occ"] > 0.2
    return jsonable_encoder({"building_id": bid, "name": b["name"], "as_of": ts[-1], "meter_kw": round(float(h["meter_kw"][-1]), 1), "zone_c": round(float(h["zone_meas"][-1]), 2),
                             "comfort_band_c": [lo, hi], "comfort_violation_hours_48h": int(((h["zone"] < lo - 0.3) | (h["zone"] > hi + 0.3))[busy].sum()),
                             "battery_soc_kwh": round(b["sim"]["state"]["soc"], 1), "open_faults": open_faults,
                             "last_48h": {"ts": ts, "meter_kw": np.round(h["meter_kw"], 1).tolist(), "zone_c": np.round(h["zone_meas"], 2).tolist(), "oat_c": np.round(h["oat"], 1).tolist()}})


@app.get("/v1/faults", tags=["faults"], summary="Open faults ranked by dollar impact")
def list_faults(status: str = "open", ctx: Ctx = Depends(auth("buildings:read"))):
    with db.tx(ctx.tenant_id) as c:
        rows = c.execute("""SELECT f.id, b.name AS building, e.equipment_type, e.external_id, f.fault_type, f.opened_at, f.last_seen_at, f.severity, f.estimated_cost_per_day, f.evidence,
                                   f.status, f.detector_version FROM faults f JOIN equipment e ON e.id = f.equipment_id JOIN buildings b ON b.id = e.building_id
                             WHERE f.status = %s ORDER BY f.estimated_cost_per_day DESC, f.opened_at DESC""", [status]).fetchall()
    return jsonable_encoder({"items": rows, "cost_per_day_total": round(sum(float(r["estimated_cost_per_day"]) for r in rows), 2)})


# ---------------------------------------------------------------- forecast-service

def load_model():
    if "m" not in _model:
        with db.tx() as c:
            row = c.execute("SELECT version, artifact FROM model_registry WHERE name = 'load-forecast' AND state = 'production'").fetchone()
        _model["m"] = (row["version"], pickle.loads(row["artifact"]))      # written by our own training job
    return _model["m"]


def day_ahead(c, b):
    """Hourly load forecast for the 24 hours after the simulated clock."""
    start = b["sim"]["ts"]
    ts, h = hourly(c, b["id"], 35 * 24)
    _, fc = weather(c, b["id"], start, 24)
    occ = sim.occupancy(24, start.weekday())
    n = len(ts)
    load, oat, oc = np.concatenate([h["meter_kw"], np.zeros(24)]), np.concatenate([h["oat"], fc]), np.concatenate([h["occ"], occ])
    dow0 = (start.weekday() - n // 24) % 7
    x, level = forecast.features(load, oat, oc, np.arange(n, n + 24), dow0, 0)
    version, model = load_model()
    pred = model.predict(x) * level
    daily_peaks = h["meter_kw"][-28 * 24:].reshape(-1, 24).max(axis=1)
    return start, pred, fc, occ, version, daily_peaks


@app.get("/v1/buildings/{bid}/forecast", tags=["forecast"], summary="Next-day demand and cost forecast, with a spike flag")
def get_forecast(bid: uuid.UUID, ctx: Ctx = Depends(auth("buildings:read"))):
    with db.tx(ctx.tenant_id) as c:
        b = get_building(c, bid)
        start, pred, fc, occ, version, peaks = day_ahead(c, b)
        # Cross-check: the thermal model the optimizer uses, run on the same weather forecast with today's chiller health.
        # A tree model cannot extrapolate beyond the load it has seen; the physics model can, so the spike flag uses the larger of the two.
        physics = expected_baseline(b, fc, occ)["grid"].reshape(24, 4).mean(axis=1)
        typical = float(np.percentile(peaks, 90))
        hod = np.arange(24)
        peak = float(max(pred.max(), physics.max()))
        out = {"building_id": bid, "model_version": version, "horizon_start": start, "hours": [start + datetime.timedelta(hours=i) for i in range(24)],
               "load_kw": np.round(pred, 1).tolist(), "load_kw_physics": np.round(physics, 1).tolist(), "oat_forecast_c": np.round(fc, 1).tolist(),
               "price_usd_per_kwh": sim.price(hod).tolist(), "energy_cost": round(float((np.maximum(pred, physics) * sim.price(hod)).sum()), 2),
               "peak_kw": round(peak, 1), "peak_kw_learned_model": round(float(pred.max()), 1), "peak_kw_physics_model": round(float(physics.max()), 1),
               "peak_hour": int(np.maximum(pred, physics).argmax()), "typical_daily_peak_kw": round(typical, 1), "spike": bool(peak > 1.1 * typical),
               "models_disagree": bool(abs(physics.max() - pred.max()) > 0.15 * pred.max()),
               "spike_reason": f"forecast peak is {peak / typical - 1:+.0%} against the 90th percentile of the last 28 daily peaks; forecast high {fc.max():.1f} C; chiller at {b['sim']['state']['health_now']:.0%} of rated efficiency",
               "demand_charge_if_new_peak": round(sim.DEMAND_CHARGE * peak, 2)}
        c.execute("INSERT INTO forecasts (id, building_id, forecast_type, generated_at, horizon_start, horizon_end, \"values\", metrics) VALUES (%s,%s,'load',now(),%s,%s,%s,%s)",
                  [uuid.uuid7(), bid, start, start + datetime.timedelta(hours=24), Jsonb(out["load_kw"]), Jsonb({"model_version": version, "peak_kw": out["peak_kw"]})])
    return jsonable_encoder(out)


# ---------------------------------------------------------------- optimizer + control-gateway

class OptimizeIn(BaseModel):
    comfort_min_c: float | None = None
    comfort_max_c: float | None = None


def make_plan(c, b, comfort, mtd_peak):
    st = b["sim"]["state"]
    _, fc = weather(c, b["id"], b["sim"]["ts"], 24)
    occ = sim.occupancy(24, b["sim"]["ts"].weekday())
    p = {**b["model_params"], "health": st["health_now"]}          # plan with the chiller as it is, not as it was rated
    return mpc.plan(p, {"T": st["T"], "soc": st["soc"]}, fc, occ, comfort, mtd_peak), fc, occ


def expected_baseline(b, fc, occ):
    """What the fixed schedule would cost on the same forecast, from the same model the plan uses."""
    st, p = b["sim"]["state"], b["model_params"]
    ts_, oc, hod = sim.step_inputs(fc[None, :], occ, 0, 4)
    out, _ = sim.run(arr(p), ts_, oc, hod, 0.25, {"T": np.array([st["T"]]), "soc": np.array([st["soc"]])}, faults={"health": np.full((1, 96), st["health_now"])})
    energy, peak = sim.cost(out["meter_kw"][0], hod, 0.25)
    return {"energy_cost": energy, "peak_kw": peak, "kwh": float(out["meter_kw"][0].sum() * 0.25), "zone": out["zone"][0], "grid": out["meter_kw"][0]}


@app.post("/v1/buildings/{bid}/optimize", status_code=201, tags=["optimizer"], summary="Generate a recommended control schedule for the next day (needs approval before dispatch)")
def optimize(bid: uuid.UUID, body: OptimizeIn, ctx: Ctx = Depends(auth("optimize")), idem: str | None = IdemKey):
    def work(c):
        b = get_building(c, bid, lock=True)
        zone = (float(b["comfort"]["lo"]), float(b["comfort"]["hi"]))
        comfort = (body.comfort_min_c if body.comfort_min_c is not None else zone[0], body.comfort_max_c if body.comfort_max_c is not None else zone[1])
        if comfort[0] < zone[0] or comfort[1] > zone[1] or comfort[1] - comfort[0] < 1:
            raise Problem(422, "outside_comfort_envelope", f"the occupied band for this building is {zone[0]}-{zone[1]} C; a schedule may narrow it but not widen it")
        plan, fc, occ = make_plan(c, b, comfort, 0.0)
        bad = mpc.safety(b["model_params"], plan, comfort)
        base = expected_baseline(b, fc, occ)
        start = b["sim"]["ts"]
        sched = {"start": start.isoformat(), "comfort": comfort, "setpoint": np.round(plan["setpoint"], 2).tolist(), "q_ff": np.round(plan["q"], 1).tolist(), "batt": np.round(plan["batt"], 1).tolist()}
        actions = []
        for etype, kind, value in (("chiller", "zone_setpoint_schedule", float(plan["setpoint"][plan["busy"]].min())), ("battery", "battery_dispatch_schedule", float(np.abs(plan["batt"]).max()))):
            aid = uuid.uuid7()
            c.execute("""INSERT INTO control_actions (id, building_id, equipment_id, action_type, requested_value, requested_at, safety_check, outcome, status)
                         VALUES (%s,%s,%s,%s,%s,now(),%s,%s,%s)""",
                      [aid, bid, b["equipment"][etype], kind, round(value, 2), "pass" if not bad else "fail: " + "; ".join(bad), Jsonb({"schedule": sched, "optimizer": mpc.VERSION}),
                       "pending" if not bad else "rejected"])
            actions.append({"id": aid, "equipment": etype, "action_type": kind, "requested_value": round(value, 2), "safety_check": "pass" if not bad else "fail", "status": "pending" if not bad else "rejected"})
        audit.record(c, ctx, "control.planned", "building", bid, {"optimizer": mpc.VERSION, "comfort": comfort, "safety": bad or "pass", "expected_cost": round(plan["expected"]["energy_cost"], 2)})
        q4 = lambda v: np.round(np.asarray(v, float), 2).tolist()      # noqa: E731
        return 201, {"building_id": bid, "optimizer": mpc.VERSION, "solver": plan["solver"], "day": start, "comfort_band_c": comfort, "actions": actions,
                     "safety_violations": bad, "chiller_health_used": round(b["sim"]["state"]["health_now"], 3),
                     "schedule": {"hour": q4(np.arange(96) / 4), "occupied": plan["busy"].tolist(), "price": q4(plan["price"]), "oat_forecast_c": q4(np.repeat(fc, 4)),
                                  "zone_plan_c": q4(plan["zone"]), "zone_baseline_c": q4(base["zone"]), "cooling_kw": q4(plan["q"]), "battery_kw": q4(plan["batt"]),
                                  "battery_soc_kwh": q4(plan["soc"]), "grid_plan_kw": q4(plan["grid"]), "grid_baseline_kw": q4(base["grid"])},
                     "expected": {"plan": {k: round(v, 2) for k, v in plan["expected"].items()}, "fixed_schedule": {k: round(base[k], 2) for k in ("energy_cost", "peak_kw", "kwh")},
                                  "occupied_zone_min_c": round(float(plan["zone"][plan["busy"]].min()), 2), "occupied_zone_max_c": round(float(plan["zone"][plan["busy"]].max()), 2)}}
    try:
        return run(ctx, idem, body, work)
    except Problem as e:
        if e.code == "outside_comfort_envelope":      # the refusal rolled its transaction back; the attempt is still recorded, in its own
            with db.tx(ctx.tenant_id) as c:
                audit.record(c, ctx, "control.rejected", "building", bid, {"requested_min_c": body.comfort_min_c, "requested_max_c": body.comfort_max_c, "reason": e.code})
        raise


@app.post("/v1/control-actions/{aid}:approve", tags=["control-gateway"], summary="Human approval for a control action")
def approve(aid: uuid.UUID, ctx: Ctx = Depends(auth("controls:approve")), idem: str | None = IdemKey):
    def work(c):
        a = c.execute("SELECT a.* FROM control_actions a JOIN buildings b ON b.id = a.building_id WHERE a.id = %s FOR UPDATE OF a", [aid]).fetchone()
        if not a:
            raise Problem(404, "action_not_found")
        if a["status"] != "pending" or a["safety_check"] != "pass":
            raise Problem(409, "not_approvable", f"action is '{a['status']}' with safety check '{a['safety_check']}'")
        c.execute("UPDATE control_actions SET status = 'approved', approved_by = %s, approved_at = now() WHERE id = %s", [ctx.actor_id, aid])
        audit.record(c, ctx, "control.approved", "control_action", aid, {"action_type": a["action_type"], "approved_by": ctx.actor_name})
        return 200, {"id": aid, "action_type": a["action_type"], "status": "approved", "approved_by": ctx.actor_name}
    return run(ctx, idem, {}, work)


class AdvanceIn(BaseModel):
    building_id: uuid.UUID
    days: int = Field(7, ge=1, le=7)


@app.post("/v1/simulator:advance", status_code=202, tags=["simulator"], summary="Apply the approved schedules in the simulator for the coming days (job)")
def advance(body: AdvanceIn, ctx: Ctx = Depends(auth("simulate")), idem: str | None = IdemKey):
    def work(c):
        n = c.execute("SELECT count(*) AS n FROM control_actions WHERE building_id = %s AND status = 'approved'", [body.building_id]).fetchone()["n"]
        get_building(c, body.building_id)
        if n < 2:
            raise Problem(409, "controls_not_approved", "both the set-point schedule and the battery schedule must be approved before dispatch")
        return 202, jobs.enqueue(c, ctx, "sim.advance", {"building_id": str(body.building_id), "days": body.days})
    return run(ctx, idem, body, work)


@jobs.handler("sim.advance")
def advance_job(c, job):
    """Day by day: plan at midnight from the forecast, dispatch through the safety envelope, simulate against the real weather.
    The same days are also simulated on the fixed schedule from the same starting state: the counterfactual only a simulator has."""
    b = get_building(c, job["payload"]["building_id"], lock=True)
    days, p, start = job["payload"]["days"], b["model_params"], b["sim"]["ts"]
    approved = c.execute("SELECT id, outcome FROM control_actions WHERE building_id = %s AND status = 'approved' ORDER BY requested_at", [b["id"]]).fetchall()
    comfort = tuple(approved[0]["outcome"]["schedule"]["comfort"])
    st = dict(b["sim"]["state"])
    base_state = {"T": np.array([st["T"]]), "soc": np.array([st["soc"]])}
    act_state = {k: v.copy() for k, v in base_state.items()}
    rng = np.random.default_rng(int(start.timestamp()) % 2**31)
    acts, bases, truths, peak_so_far, violations, blocked = [], [], [], 0.0, 0, 0
    for d in range(days):
        day0 = start + datetime.timedelta(days=d)
        truth, fc = weather(c, b["id"], day0, 24)
        occ = sim.occupancy(24, day0.weekday())
        health = float(np.clip(st["health_now"] + st["health_per_hour"] * 24 * d, 0.5, 1))
        plan = mpc.plan({**p, "health": health}, {"T": float(act_state["T"][0]), "soc": float(act_state["soc"][0])}, fc, occ, comfort, peak_so_far)
        ok = not mpc.safety(p, plan, comfort)
        blocked += not ok
        ts_, oc, hod = sim.step_inputs(truth[None, :], occ, 0, 60)
        fl = {"health": np.clip(health + st["health_per_hour"] * np.arange(1440) / 60, 0.5, 1)[None, :]}
        eps = rng.normal(0, 0.08, (1, 1440))
        control = {k: np.repeat(plan[k], 15)[None, :] for k in ("setpoint", "q", "batt")} if ok else None       # a schedule that fails the envelope is not dispatched
        out, act_state = _run_day(p, ts_, oc, hod, act_state, fl, eps, control)
        ref, base_state = _run_day(p, ts_, oc, hod, base_state, fl, eps, None)
        rollup(c, b["id"], day0, out, truth, occ, 60)
        busy = oc > 0.2
        violations += int(((out["zone"][0] < comfort[0] - 0.3) | (out["zone"][0] > comfort[1] + 0.3))[busy].sum())
        _, pk = sim.cost(out["meter_kw"][0], hod, 1 / 60)
        peak_so_far = max(peak_so_far, pk)
        acts.append(out)
        bases.append(ref)
        truths.append((truth, occ))
    cat = lambda runs, k: np.concatenate([r[k][0] for r in runs])      # noqa: E731
    hod_all = np.tile(np.repeat(np.arange(24), 60), days)
    meter, meter_ref = cat(acts, "meter_kw"), cat(bases, "meter_kw")
    e_act, pk_act = sim.cost(meter, hod_all, 1 / 60)
    e_ref, pk_ref = sim.cost(meter_ref, hod_all, 1 / 60)
    end = start + datetime.timedelta(days=days)
    c.execute("UPDATE sim_state SET ts = %s, state = %s WHERE building_id = %s",
              [end, Jsonb({**st, "T": float(act_state["T"][0]), "soc": float(act_state["soc"][0]), "health_now": float(np.clip(st["health_now"] + st["health_per_hour"] * 24 * days, 0.5, 1))}), b["id"]])
    c.execute("UPDATE control_actions SET status = 'executed', executed_at = now() WHERE building_id = %s AND status = 'approved'", [b["id"]])
    # measurement and verification: baseline fitted on the 8 weeks before the controls changed
    ts, h = hourly(c, b["id"], (56 + days) * 24)
    cost_h = h["meter_kw"] * sim.price(np.array([t.hour for t in ts]))
    pre, post = slice(0, 56 * 24), slice(56 * 24, None)
    report = mv.savings(mv.baseline(mv.daily(h["meter_kw"][pre], h["oat"][pre], h["occ"][pre], cost_h[pre])), mv.daily(h["meter_kw"][post], h["oat"][post], h["occ"][post], cost_h[post]))
    truth_sav = {"kwh": float((meter_ref - meter).sum() / 60), "cost": e_ref - e_act, "peak": pk_ref - pk_act, "demand_charge": sim.DEMAND_CHARGE * (pk_ref - pk_act)}
    hr = lambda v: np.round(v.reshape(-1, 60).mean(axis=1), 1).tolist()      # noqa: E731
    detail = {"mv_version": mv.VERSION, "optimizer": mpc.VERSION, "days": days, "comfort_band_c": comfort, "comfort_violation_minutes": violations, "schedules_blocked_by_safety": blocked,
              "measured": report, "simulator_truth": {k: round(v, 2) for k, v in truth_sav.items()},
              "actual": {"energy_cost": round(e_act, 2), "peak_kw": round(pk_act, 1), "kwh": round(float(meter.sum() / 60), 1)},
              "fixed_schedule": {"energy_cost": round(e_ref, 2), "peak_kw": round(pk_ref, 1), "kwh": round(float(meter_ref.sum() / 60), 1)},
              "hourly": {"ts": [start + datetime.timedelta(hours=i) for i in range(days * 24)], "meter_kw": hr(meter), "meter_fixed_kw": hr(meter_ref),
                         "zone_c": hr(cat(acts, "zone")), "zone_fixed_c": hr(cat(bases, "zone")), "soc_kwh": hr(cat(acts, "soc"))}}
    detail = jsonable_encoder(detail)
    c.execute("INSERT INTO savings_periods (id, building_id, start_at, end_at, baseline_kwh, actual_kwh, normalized_savings_kwh, detail) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
              [uuid.uuid7(), b["id"], start, end, report["kwh"]["baseline"], report["kwh"]["actual"], report["kwh"]["savings"], Jsonb(detail)])
    ctx = Ctx(job["tenant_id"], uuid.UUID(job["payload"]["actor_id"]), "worker", "system")
    audit.record(c, ctx, "control.executed", "building", b["id"], {"days": days, "optimizer": mpc.VERSION, "comfort_violation_minutes": violations, "cost_saved_truth": round(truth_sav["cost"], 2)})
    return {"building": b["name"], "from": start, "to": end, "days": days, "comfort_violation_minutes": violations, "schedules_blocked_by_safety": blocked,
            "actual": detail["actual"], "fixed_schedule": detail["fixed_schedule"]}


def _run_day(p, ts_, oc, hod, state, fl, eps, control):
    """One simulated day at 1-minute steps with a fixed solar-noise draw, so plan and counterfactual see the same weather."""
    class Fixed:
        def normal(self, *_):
            return eps
    ctl = {"sp": control["setpoint"], "q_ff": control["q"], "batt": control["batt"]} if control else None
    return sim.run(arr(p), ts_, oc, hod, 1 / 60, state, control=ctl, faults=fl, rng=Fixed(), noise=0.08)


# ---------------------------------------------------------------- mrv-service

@app.get("/v1/savings", tags=["savings"], summary="Measurement and verification report: weather-normalised baseline against actual")
def savings(building_id: uuid.UUID, ctx: Ctx = Depends(auth("buildings:read"))):
    with db.tx(ctx.tenant_id) as c:
        get_building(c, building_id)
        row = c.execute("SELECT * FROM savings_periods WHERE building_id = %s ORDER BY end_at DESC LIMIT 1", [building_id]).fetchone()
    if not row:
        raise Problem(404, "no_savings_period", "no controlled period has been measured for this building yet")
    return jsonable_encoder({"building_id": building_id, "start_at": row["start_at"], "end_at": row["end_at"], "baseline_kwh": row["baseline_kwh"], "actual_kwh": row["actual_kwh"],
                             "normalized_savings_kwh": row["normalized_savings_kwh"], **row["detail"]})
