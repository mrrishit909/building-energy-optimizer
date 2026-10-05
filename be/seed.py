"""Load the synthetic portfolio into Postgres, run fault detection over its history and train the load forecast.

    python -m be.seed [--if-empty]
"""
import datetime
import hashlib
import sys
import uuid

import numpy as np
from psycopg.types.json import Jsonb

from core import db

from . import faults, forecast, sim, world

TENANTS = {"acme": ("Acme Property Group", 20, 5), "other": ("Second Tenant Ltd", 2, 9)}
ROLES = ["operator", "engineer", "admin"]
# metric -> (equipment, unit, min valid, max valid, key in the simulator output)
SENSORS = {"zone_temp": ("ahu", "C", 5, 40, "zone_meas"), "return_air_temp": ("ahu", "C", 5, 40, "return_temp"), "mixed_air_temp": ("ahu", "C", -20, 50, "mixed_temp"),
           "outdoor_temp": ("ahu", "C", -30, 55, "oat"), "chiller_power_kw": ("chiller", "kW", 0, 5000, "chiller_kw"), "chiller_cooling_kw": ("chiller", "kW", 0, 20000, "cooling_kw"),
           "building_power_kw": ("meter", "kW", 0, 20000, "meter_kw"), "battery_soc_kwh": ("battery", "kWh", 0, 10000, "soc")}
EQUIPMENT = {"chiller": "qmax", "ahu": None, "battery": "batt_kwh", "meter": None}
COMFORT = (21.5, 24.5)


def token(tenant, role):
    """Demo credentials for local use only."""
    return f"{tenant}-{role}-demo"


def hourly_rows(bid, t_first, h, b, hours):
    ts = [t_first + datetime.timedelta(hours=int(i)) for i in hours]
    cols = ["meter_kw", "oat", "occ", "cooling_kw", "chiller_kw", "heating_kw", "zone_meas", "return_temp", "mixed_temp", "damper_cmd", "zone"]
    data = np.column_stack([h[c][b][: len(ts)] for c in cols]).tolist()
    return [(bid, t, *row) for t, row in zip(ts, data)]


def store_faults(c, equipment, found, t_first, status_cut_day):
    """Upsert detections. A fault whose last flagged day is recent stays open; older ones are history."""
    target = {"chiller_degradation": "chiller", "stuck_damper": "ahu", "simultaneous_heat_cool": "ahu", "sensor_drift": "ahu"}
    for f in found:
        c.execute("""INSERT INTO faults (id, equipment_id, fault_type, opened_at, severity, estimated_cost_per_day, evidence, status, last_seen_at, detector_version)
                     VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                     ON CONFLICT (equipment_id, fault_type, opened_at) DO UPDATE SET severity = excluded.severity, estimated_cost_per_day = excluded.estimated_cost_per_day,
                          evidence = excluded.evidence, status = excluded.status, last_seen_at = excluded.last_seen_at""",
                  [uuid.uuid7(), equipment[target[f["type"]]], f["type"], t_first + datetime.timedelta(days=f["start_day"]), f["severity"], f["cost_per_day"], Jsonb(f["evidence"]),
                   "open" if f["last_day"] >= status_cut_day else "resolved", t_first + datetime.timedelta(days=f["last_day"] + 1), faults.VERSION])


def write(c, w, key, name):
    tenant = uuid.uuid5(uuid.NAMESPACE_DNS, f"{key}.building-energy.example")
    c.execute("INSERT INTO tenants (id, name) VALUES (%s,%s)", [tenant, name])
    for role in ROLES:
        c.execute("INSERT INTO api_tokens VALUES (%s,%s,%s,%s,%s)", [hashlib.sha256(token(key, role).encode()).hexdigest(), tenant, uuid.uuid5(tenant, role), f"{role} ({name})", role])
    tariff = uuid.uuid5(tenant, "tariff")
    c.execute("INSERT INTO tariffs VALUES (%s,%s,%s,%s)", [tariff, "Synthetic Power & Light", "UTC", Jsonb({"time_of_use_usd_per_kwh": sim.TOU, "demand_charge_usd_per_kw": sim.DEMAND_CHARGE})])
    t_first = w["t0"] - datetime.timedelta(days=world.HIST_DAYS)
    ids = []
    for b in range(w["n"]):
        bid = uuid.uuid5(tenant, f"building-{b}")
        ids.append(bid)
        p = {k: float(v[b]) for k, v in w["p"].items()}
        c.execute("INSERT INTO buildings VALUES (%s,%s,%s,'UTC',%s,%s,%s)", [bid, tenant, w["names"][b], p["area"], tariff, Jsonb(p)])
        equipment = {}
        for etype, cap in EQUIPMENT.items():
            equipment[etype] = uuid.uuid5(bid, etype)
            c.execute("INSERT INTO equipment VALUES (%s,%s,%s,%s,%s,%s)", [equipment[etype], bid, etype, f"{etype.upper()}-{b:02d}", p[cap] if cap else None, Jsonb({})])
        for metric, (etype, unit, lo, hi, _) in SENSORS.items():
            c.execute("INSERT INTO sensors VALUES (%s,%s,%s,%s,60,%s,%s)", [uuid.uuid5(bid, metric), equipment[etype], metric, unit, lo, hi])
        c.execute("INSERT INTO comfort_zones VALUES (%s,%s,'Office floors',%s,%s,%s)", [uuid.uuid5(bid, "zone"), bid, *COMFORT, Jsonb({"occupied": "weekdays 07:00-19:00"})])
        db.copy(c, "building_hourly", ["building_id", "ts", "meter_kw", "oat_c", "occupancy", "cooling_kw", "chiller_kw", "heating_kw", "zone_c", "return_c", "mixed_c", "damper_cmd", "zone_true_c"],
                hourly_rows(bid, t_first, w["hist"], b, range(world.HIST_DAYS * 24)))
        db.copy(c, "weather", ["building_id", "ts", "oat_c", "oat_forecast_c"],
                [(bid, t_first + datetime.timedelta(hours=i), float(w["t_out"][b, i]), float(w["forecast"][b, i])) for i in range(w["hours"])])
        health = w["f_hour"]["health"][b, world.HIST_DAYS * 24:]
        c.execute("INSERT INTO sim_state VALUES (%s,%s,%s)", [bid, w["t0"], Jsonb({"T": float(w["state"]["T"][b]), "soc": float(w["state"]["soc"][b]), "dow0": w["dow0"],
                                                                            "health_now": float(health[0]), "health_per_hour": float(health[1] - health[0])})])
        store_faults(c, equipment, faults.detect({k: v[b] for k, v in w["hist"].items()}, p), t_first, world.HIST_DAYS - 4)
    return ids


def main(if_empty=False):
    db.migrate()
    with db.tx() as c:
        if if_empty and c.execute("SELECT 1 FROM tenants LIMIT 1").fetchone():
            return print("already seeded")
    out = {}
    for key, (name, n, seed) in TENANTS.items():
        w = world.build(seed, n)
        with db.tx() as c:
            out[key] = {"world": w, "buildings": write(c, w, key, name)}
            if key == "acme":
                model, metrics = forecast.train(w["hist"], w["dow0"])
                import pickle
                c.execute("INSERT INTO model_registry (name, version, data_snapshot, metrics, baseline, artifact) VALUES ('load-forecast',%s,%s,%s,%s,%s)",
                          [forecast.VERSION, hashlib.sha256(w["hist"]["meter_kw"].tobytes()).hexdigest()[:16], Jsonb({**metrics["model"], "n_train": metrics["n_train"], "n_test": metrics["n_test"]}),
                           Jsonb(metrics["baseline"]), pickle.dumps(model)])
                out["metrics"] = metrics
        print(f"{name}: {w['n']} buildings, {w['n'] * world.HIST_DAYS * 24:,} hourly rows, {len(w['episodes'])} seeded fault episodes")
    print("demo tokens:", ", ".join(token(t, r) for t in TENANTS for r in ROLES))
    return out


if __name__ == "__main__":
    main("--if-empty" in sys.argv)
