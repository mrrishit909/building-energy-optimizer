"""fault-detection: engineering rules on hourly data, each producing evidence and a cost per day.

Input is one building's hourly frame: dict of arrays (oat, zone_meas, return_temp, mixed_temp, damper_cmd, cooling_kw,
chiller_kw, heating_kw, meter_kw). Output: [{type, start_day, last_day, days, severity, cost_per_day, evidence}].
Day d covers hours [24d, 24d+24).
"""
import warnings

import numpy as np

from . import sim

VERSION = "fdd-rules-1.0.0"
BLENDED = 0.16           # $/kWh used to price wasted energy
MIN_RUN = 3              # consecutive flagged days before a fault is opened


def _days(x):
    return x[: len(x) // 24 * 24].reshape(-1, 24)


def _episodes(flag, min_run=MIN_RUN, gap=2):
    """Runs of flagged days (bridging gaps of up to `gap` days) that last at least `min_run` days."""
    out, start, last = [], None, None
    for d, on in enumerate(flag):
        if on:
            start = d if start is None else start
            last = d
        elif start is not None and d - last > gap:
            if last - start + 1 >= min_run:
                out.append((start, last))
            start = None
    if start is not None and last - start + 1 >= min_run:
        out.append((start, last))
    return out


def chiller_cop(h, nominal_cop):
    """Daily median of measured COP over the COP expected at that outdoor temperature; a sustained ratio below 0.9 is degradation."""
    load = h["cooling_kw"] > 0.15 * np.nanmax(h["cooling_kw"])
    expected = nominal_cop * (1 - 0.02 * (h["oat"] - 30))
    ratio = np.where(load, h["cooling_kw"] / np.maximum(h["chiller_kw"], 1e-6) / expected, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                               # days with no chiller run are all-NaN by design
        daily = np.nanmedian(_days(ratio), axis=1)
        enough = np.sum(~np.isnan(_days(ratio)), axis=1) >= 4
    kwh = _days(h["chiller_kw"]).sum(axis=1)
    out = []
    for a, z in _episodes((daily < 0.9) & enough):
        r = float(np.nanmedian(daily[max(a, z - 6):z + 1]))               # the most recent week: degradation keeps getting worse
        waste = float(np.nanmean(kwh[max(a, z - 6):z + 1]) * (1 - r))
        out.append({"type": "chiller_degradation", "start_day": a, "last_day": z, "severity": "high" if r < 0.8 else "medium", "cost_per_day": round(waste * BLENDED, 2),
                    "evidence": {"cop_ratio_recent": round(r, 3), "cop_ratio_at_open": round(float(daily[a]), 3), "wasted_kwh_per_day": round(waste, 1),
                                 "daily_ratio": [None if np.isnan(x) else round(float(x), 3) for x in daily[max(0, a - 30):z + 1]], "first_day_shown": max(0, a - 30)}})
    return out


def stuck_damper(h, ua_vent):
    """Outside-air fraction inferred from mixed-air temperature, compared with the commanded position."""
    spread = h["oat"] - h["return_temp"]
    oaf = np.where(np.abs(spread) > 4, (h["mixed_temp"] - h["return_temp"] + 0.2) / np.where(np.abs(spread) > 4, spread, 1), np.nan)
    excess = oaf - h["damper_cmd"]
    hours = np.nansum(_days(np.where(np.isnan(excess), 0, excess > 0.3)), axis=1)
    extra_kw = np.where((excess > 0.3) & (spread > 0), ua_vent * excess * spread, 0)          # cooling the surplus outside air
    waste = _days(np.nan_to_num(extra_kw)).sum(axis=1) / 5.0
    return [{"type": "stuck_damper", "start_day": a, "last_day": z, "severity": "medium", "cost_per_day": round(float(waste[a:z + 1].mean()) * BLENDED, 2),
             "evidence": {"hours_per_day_open_beyond_command": round(float(hours[a:z + 1].mean()), 1), "mean_excess_outside_air_fraction": round(float(np.nanmean(excess[a * 24:(z + 1) * 24])), 2)}}
            for a, z in _episodes(hours >= 6)]


def simultaneous(h, capacity):
    both = (h["heating_kw"] > 0.03 * capacity) & (h["cooling_kw"] > 0.03 * capacity)
    hours = _days(both).sum(axis=1)
    waste = _days(np.where(both, np.minimum(h["heating_kw"], h["cooling_kw"]) * (1 + 1 / 5.0), 0)).sum(axis=1)      # the heat, plus the cooling that removes it
    return [{"type": "simultaneous_heat_cool", "start_day": a, "last_day": z, "severity": "high", "cost_per_day": round(float(waste[a:z + 1].mean()) * BLENDED, 2),
             "evidence": {"hours_per_day": round(float(hours[a:z + 1].mean()), 1), "mean_overlap_kw": round(float(np.minimum(h["heating_kw"], h["cooling_kw"])[a * 24:(z + 1) * 24][both[a * 24:(z + 1) * 24]].mean()), 1)}}
            for a, z in _episodes(hours >= 6)]


def sensor_drift(h, baseline_days=45):
    """Zone sensor against the return-air sensor: a sustained shift of the daily median difference from its first weeks."""
    diff = np.median(_days(h["zone_meas"] - h["return_temp"]), axis=1)
    base = np.median(diff[:baseline_days])
    spread = max(0.05, 1.4826 * np.median(np.abs(diff[:baseline_days] - base)))
    weekly = np.array([np.median(diff[max(0, d - 6):d + 1]) for d in range(len(diff))])
    return [{"type": "sensor_drift", "start_day": a, "last_day": z, "severity": "medium", "cost_per_day": 0.0,
             "evidence": {"shift_c": round(float(weekly[z] - base), 2), "baseline_spread_c": round(float(spread), 3)}}
            for a, z in _episodes((np.abs(weekly - base) > max(0.5, 6 * spread)) & (np.arange(len(diff)) >= baseline_days), min_run=5)]


def detect(h, p):
    """All detectors for one building. p: that building's parameters (scalars)."""
    return sorted(chiller_cop(h, p["cop"]) + stuck_damper(h, p["UAv"]) + simultaneous(h, p["qmax"]) + sensor_drift(h), key=lambda f: -f["cost_per_day"])


def naive_alarms(h):
    """Baseline: the static alarm most buildings actually have. Flag a day whose energy use is 25% above the median of the same weekday so far."""
    kwh = _days(h["meter_kw"]).sum(axis=1)
    flag = np.zeros(len(kwh), bool)
    for d in range(28, len(kwh)):
        flag[d] = kwh[d] > 1.25 * np.median(kwh[d % 7:d:7][-8:])
    return _episodes(flag)


def sensor_quality(values, lo, hi, stuck_after=30):
    """sensor-quality for a raw series: 'ok', 'out_of_range' or 'stuck' (same value for `stuck_after` consecutive samples)."""
    v = np.asarray(values, float)
    q = np.where((v < lo) | (v > hi), "out_of_range", "ok").astype(object)
    run = 1
    for i in range(1, len(v)):
        run = run + 1 if v[i] == v[i - 1] else 1
        if run >= stuck_after:
            q[i - run + 1:i + 1] = np.where(q[i - run + 1:i + 1] == "ok", "stuck", q[i - run + 1:i + 1])
    return q
