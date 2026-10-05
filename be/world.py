"""Deterministic synthetic portfolio: 20 buildings, a year of history with seeded equipment faults, and three weeks of
weather still to come. `build()` is pure, so the seed, the evaluation and the tests share one world.

History is simulated at 5-minute steps and stored hourly. Day 0 is midnight UTC on the day the seed runs.
"""
import datetime

import numpy as np

from . import sim

HIST_DAYS, FUTURE_DAYS, PER_HOUR = 365, 21, 12
FAULT_TYPES = ["chiller_degradation", "stuck_damper", "simultaneous_heat_cool", "sensor_drift"]
NAMES = ["Harbor Tower", "Alder Court", "Kestrel Center", "Tidewater Plaza", "Meridian Hall", "Juniper Exchange", "Quarry Lofts Office", "Lantern Building", "Foundry One",
         "Orchard Medical Pavilion", "Summit Research Park", "Cedar Point Campus", "Beacon Square", "Ironwood Annex", "Marlow House", "Pinnacle West", "Riverside Depot",
         "Halcyon Labs", "Copperline Studios", "Northgate Library"]


def fault_arrays(n, hours, episodes):
    """episodes: [(building, type, start hour, end hour, depth)] -> per-hour fault arrays for the simulator."""
    f = {"health": np.ones((n, hours)), "stuck": np.zeros((n, hours)), "leak": np.zeros((n, hours)), "drift": np.zeros((n, hours))}
    for b, kind, a, z, depth in episodes:
        z = min(z, hours)
        ramp = np.linspace(0, 1, max(1, z - a))
        if kind == "chiller_degradation":
            f["health"][b, a:z] = 1 - depth * ramp               # efficiency slides down over the episode
        elif kind == "stuck_damper":
            f["stuck"][b, a:z] = 1
        elif kind == "simultaneous_heat_cool":
            f["leak"][b, a:z] = depth
        elif kind == "sensor_drift":
            f["drift"][b, a:z] = depth * ramp                    # the sensor reads high, so the zone is over-cooled
    return f


def build(seed=5, n=20, today=None):
    rng = np.random.default_rng(seed)
    today = today or datetime.datetime.now(datetime.UTC).date()
    t0 = datetime.datetime.combine(today, datetime.time(), datetime.UTC)
    p = sim.params(rng, n)
    for k, v in {"area": 100_000.0, "C": 2000.0, "UA": 30.0, "UAv": 45.0, "people": 400.0, "plug": 150.0, "solar": 140.0, "qmax": 1100.0, "cop": 5.5, "fan": 35.0,
                 "hmax": 300.0, "batt_kwh": 500.0, "batt_kw": 125.0, "kp": sim.KP, "climate": 4.0}.items():
        p[k][0] = v                                              # building 0 is the demo building: fixed, warm climate
    hours = (HIST_DAYS + FUTURE_DAYS) * 24
    start = today - datetime.timedelta(days=HIST_DAYS)
    doy0, dow0 = start.timetuple().tm_yday, start.weekday()
    t_out = sim.weather(rng, p, hours, doy0, heat_wave_days=[HIST_DAYS + 7, HIST_DAYS + 10])
    t_out[0, HIST_DAYS * 24:] += 5                               # the demo building's coming weeks are hot enough for cooling to matter
    occ = sim.occupancy(hours, dow0)
    episodes = [(0, "chiller_degradation", (HIST_DAYS - 40) * 24, hours, 0.33)]
    for b in range(1, n):
        day = 60
        for _ in range(int(rng.integers(0, 3))):
            kind = str(rng.choice(FAULT_TYPES))
            day += int(rng.integers(10, 200))
            length = int(rng.integers(21, 50))
            if day + length > HIST_DAYS - 5:
                break
            depth = {"chiller_degradation": rng.uniform(0.18, 0.35), "stuck_damper": 1.0, "simultaneous_heat_cool": float(p["qmax"][b]) * rng.uniform(0.06, 0.12),
                     "sensor_drift": rng.uniform(1.5, 3.0)}[kind]
            episodes.append((b, kind, day * 24, (day + length) * 24, float(depth)))
            day += length
    f_hour = fault_arrays(n, hours, episodes)
    hh = HIST_DAYS * 24
    ts, oc, hod = sim.step_inputs(t_out[:, :hh], occ[:hh], 0, PER_HOUR)
    faults = {k: np.repeat(v[:, :hh], PER_HOUR, axis=1) for k, v in f_hour.items()}
    out, state = sim.run(p, ts, oc, hod, 1 / PER_HOUR, {"T": np.full(n, 23.0), "soc": p["batt_kwh"] * 0.5}, faults=faults, rng=rng, noise=0.08)
    hist = sim.hourly(out, PER_HOUR)
    hist["oat"], hist["occ"] = t_out[:, :hh], np.tile(occ[:hh], (n, 1)) + rng.normal(0, 0.02, (n, hh))
    forecast = t_out + rng.normal(0, 0.8, (n, hours))                # a day-ahead forecast: truth plus error
    return {"t0": t0, "n": n, "p": p, "names": NAMES[:n], "t_out": t_out, "forecast": forecast, "occ": occ, "hist": hist, "state": state, "episodes": episodes,
            "f_hour": f_hour, "dow0": dow0, "hours": hours}
