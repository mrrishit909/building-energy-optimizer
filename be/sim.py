"""Building simulator: one thermal zone per building (resistance-capacitance model), a chiller plant, electric heat,
an economizer damper, a battery and a utility meter, with four injectable faults. Vectorised over buildings.

This stands in for real buildings: it produces the telemetry, and it is where approved control schedules are applied.
Everything is in kW, kWh and degrees C. A step is `dt` hours.
"""
import numpy as np

OCC_SP, UNOCC_SP, HEAT_SP = 23.0, 27.0, 20.0     # default cooling set-points (occupied / setback) and heating set-point
KP = 2000.0                                       # thermostat gain, kW of cooling per degree above set-point (per 100k sqft)
TOU = [(0, 0.09), (8, 0.14), (15, 0.28), (20, 0.14), (22, 0.09)]      # $/kWh from this hour
DEMAND_CHARGE = 18.0                              # $/kW of the month's peak 15-minute demand


def price(hour):
    """$/kWh for an hour-of-day array (weekday time-of-use; weekends are off-peak)."""
    hour = np.asarray(hour)
    out = np.full(hour.shape, TOU[0][1])
    for h, p in TOU:
        out = np.where(hour >= h, p, out)
    return out


def params(rng, n):
    """Physical parameters for n buildings, scaled from floor area."""
    area = rng.choice([60, 80, 100, 120, 150, 200, 250], n) * 1000.0
    k = area / 100_000
    return {"area": area, "C": 2000 * k * rng.uniform(0.8, 1.2, n), "UA": 30 * k * rng.uniform(0.85, 1.15, n), "UAv": 45 * k,       # kWh/C, kW/C envelope, kW/C at full outside air
            "people": 400 * k, "plug": 150 * k * rng.uniform(0.8, 1.2, n), "solar": 140 * k, "qmax": 1100 * k, "cop": rng.uniform(5.0, 6.0, n),
            "fan": 35 * k, "hmax": 300 * k, "batt_kwh": 500 * k, "batt_kw": 125 * k, "kp": KP * k, "climate": rng.uniform(-4, 5, n)}


def weather(rng, p, hours, start_doy=0, heat_wave_days=()):
    """Hourly outdoor temperature (buildings, hours): season + daily cycle + slowly varying noise, per building climate."""
    n = len(p["area"])
    h = np.arange(hours)
    doy = start_doy + h / 24
    season = 17 + 10 * np.sin(2 * np.pi * (doy - 110) / 365)
    daily = 6 * np.sin(2 * np.pi * (h % 24 - 9) / 24)
    noise = np.zeros((n, hours))
    e = rng.normal(0, 0.5, (n, hours))
    for t in range(1, hours):
        noise[:, t] = 0.97 * noise[:, t - 1] + e[:, t]
    t_out = season + daily + noise + p["climate"][:, None]
    for d in heat_wave_days:
        t_out[:, d * 24:(d + 1) * 24] += 6
    return t_out


def occupancy(hours, start_dow=0):
    """Share of head-count present, hourly: weekdays ramp up from 7, lunch dip, gone by 19; weekends nearly empty."""
    h = np.arange(hours)
    hod, dow = h % 24, (start_dow + h // 24) % 7
    shape = np.interp(hod, [0, 6, 7, 9, 12, 13, 17, 19, 24], [0.02, 0.02, 0.3, 0.95, 0.8, 0.95, 0.85, 0.05, 0.02])
    return np.where(dow >= 5, 0.04, shape)


def run(p, t_out, occ, hod, dt, state, control=None, faults=None, rng=None, noise=0.0):
    """Advance all buildings over the given steps.

    t_out, occ, hod: per-step arrays (buildings, steps) / (steps,). state: {"T": zone temp, "soc": battery kWh}.
    control: {"sp": cooling set-point schedule (buildings, steps), "q_ff": planned cooling kW, "batt": battery kW, + = charge}
             or None for the fixed schedule.
    faults: {"health": chiller efficiency multiplier, "stuck": damper stuck open (0/1), "leak": reheat leak kW, "drift": zone sensor error C}.
    Returns per-step arrays and the end state.
    """
    n, steps = t_out.shape
    f = {"health": np.ones((n, steps)), "stuck": np.zeros((n, steps)), "leak": np.zeros((n, steps)), "drift": np.zeros((n, steps)), **(faults or {})}
    temp, soc = state["T"].astype(float).copy(), state["soc"].astype(float).copy()
    out = {k: np.zeros((n, steps)) for k in ("zone", "zone_meas", "return_temp", "mixed_temp", "damper_cmd", "cooling_kw", "chiller_kw", "heating_kw", "meter_kw", "soc", "batt_kw", "setpoint")}
    eps = rng.normal(0, noise, (n, steps)) if rng is not None and noise else np.zeros((n, steps))
    for t in range(steps):
        busy = occ[t] > 0.2
        measured = temp + f["drift"][:, t]
        sp = control["sp"][:, t] if control and "sp" in control else np.full(n, OCC_SP if busy else UNOCC_SP)
        ff = control["q_ff"][:, t] if control and "q_ff" in control else 0.0       # planned cooling as feed-forward; the thermostat trims the error
        cool = np.clip(ff + p["kp"] * (measured - sp), 0, p["qmax"])
        heat = np.clip(p["kp"] * (HEAT_SP - measured), 0, p["hmax"]) + f["leak"][:, t]
        free = (t_out[:, t] < temp - 2) & (t_out[:, t] > 12) & (measured > sp - 1)     # economizer: mild outside air while the zone wants cooling
        cmd = np.where(free, 0.8, 0.2 if busy else 0.05)
        damper = np.where(f["stuck"][:, t] > 0, 0.7, cmd)
        gains = p["people"] * 0.1 * occ[t] + p["plug"] * (0.25 + 0.75 * occ[t]) + p["solar"] * max(0.0, np.sin(np.pi * (hod[t] - 6) / 12)) * (0.7 + eps[:, t])
        temp = temp + dt / p["C"] * ((p["UA"] + p["UAv"] * damper) * (t_out[:, t] - temp) + gains + heat - cool)
        cop = np.clip(p["cop"] * (1 - 0.02 * (t_out[:, t] - 30)) * f["health"][:, t], 1.5, 8)
        chiller = cool / cop
        want = control["batt"][:, t] if control and "batt" in control else np.zeros(n)
        batt = np.clip(want, -np.minimum(p["batt_kw"], soc / dt), np.minimum(p["batt_kw"], (p["batt_kwh"] - soc) / (0.92 * dt)))      # cannot discharge an empty battery
        soc = soc + np.where(batt > 0, batt * 0.92, batt) * dt
        base = p["plug"] * (0.25 + 0.75 * occ[t]) + p["fan"] * (0.3 + 0.7 * occ[t])
        for key, v in (("zone", temp), ("zone_meas", temp + f["drift"][:, t]), ("return_temp", temp + 0.2), ("mixed_temp", temp + damper * (t_out[:, t] - temp)), ("damper_cmd", cmd),
                       ("cooling_kw", cool), ("chiller_kw", chiller), ("heating_kw", heat), ("meter_kw", base + chiller + heat + batt), ("soc", soc), ("batt_kw", batt), ("setpoint", sp)):
            out[key][:, t] = v
    return out, {"T": temp, "soc": soc}


def step_inputs(t_out_hourly, occ_hourly, first_hour, per_hour):
    """Repeat hourly weather / occupancy to the simulation step and give hour-of-day per step."""
    return np.repeat(t_out_hourly, per_hour, axis=1), np.repeat(occ_hourly, per_hour), np.repeat((first_hour + np.arange(len(occ_hourly))) % 24, per_hour)


def hourly(out, per_hour):
    """Down-sample step arrays to hourly means (the telemetry-service roll-up)."""
    return {k: v.reshape(v.shape[0], -1, per_hour).mean(axis=2) for k, v in out.items()}


def cost(meter_kw, hod, dt, weekend=None):
    """Energy cost and peak 15-minute demand for one building's meter series."""
    rate = price(hod) if weekend is None else np.where(weekend, TOU[0][1], price(hod))
    energy = float((np.maximum(meter_kw, -1e9) * rate).sum() * dt)
    w = max(1, round(0.25 / dt))
    peak = float(np.convolve(meter_kw, np.ones(w) / w, mode="valid").max())
    return energy, peak
