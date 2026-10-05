"""optimizer: a day-ahead model-predictive plan for one building, as a linear program (HiGHS).

Decides cooling and battery power for 96 quarter-hours to minimise energy cost plus the demand charge on any new
monthly peak, subject to the building's thermal dynamics, equipment limits and hard comfort bounds while occupied.
The plan is a set-point and battery schedule; `safety()` is the envelope every schedule must pass before dispatch.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from . import sim

VERSION = "mpc-lp-1.0.0"
N, DT = 96, 0.25
SETPOINT_LIMITS = (20.0, 27.5)        # absolute envelope for any dispatched set-point, whatever the optimizer says
UNOCC_MAX = 29.0


def plan(p, t0_state, t_out, occ, comfort, mtd_peak):
    """p: one building's parameters. t_out, occ: hourly forecast for the day (24,). comfort: (min, max) while occupied.
    Returns the schedule and the model's own expectations (the simulator has the last word on results)."""
    tout, oc, hod = np.repeat(t_out, 4), np.repeat(occ, 4), np.repeat(np.arange(24), 4)
    busy = oc > 0.2
    cmd = np.where((tout < 23 - 2) & (tout > 12), 0.8, np.where(busy, 0.2, 0.05))       # the economizer rule, at a nominal zone temperature
    u = p["UA"] + p["UAv"] * cmd
    gains = p["people"] * 0.1 * oc + p["plug"] * (0.25 + 0.75 * oc) + p["solar"] * np.maximum(0, np.sin(np.pi * (hod - 6) / 12)) * 0.7
    base = p["plug"] * (0.25 + 0.75 * oc) + p["fan"] * (0.3 + 0.7 * oc)
    cop = np.clip(p["cop"] * (1 - 0.02 * (tout - 30)) * p.get("health", 1.0), 1.5, 8)
    rate = sim.price(hod)
    a = DT / p["C"]
    # variables: q[0:N] cooling, T[N:2N] zone temp at end of step, c charge, d discharge, s soc at end of step, g grid, v comfort slack, P peak
    P = 7 * N
    q, T, c, d, s, g, v = (np.arange(N) + k * N for k in range(7))
    nv = 7 * N + 1
    cost = np.zeros(nv)
    cost[g] = rate * DT
    cost[v] = 1000.0
    cost[P] = sim.DEMAND_CHARGE
    aeq, beq, r = lil_matrix((3 * N, nv)), np.zeros(3 * N), 0
    for t in range(N):
        aeq[r, T[t]], aeq[r, q[t]] = 1, a                      # zone temperature
        if t:
            aeq[r, T[t - 1]] = -(1 - a * u[t])
        beq[r] = a * (u[t] * tout[t] + gains[t]) + (0 if t else (1 - a * u[t]) * t0_state["T"])
        r += 1
        aeq[r, s[t]], aeq[r, c[t]], aeq[r, d[t]] = 1, -0.92 * DT, DT      # battery state of charge
        if t:
            aeq[r, s[t - 1]] = -1
        beq[r] = 0 if t else t0_state["soc"]
        r += 1
        aeq[r, g[t]], aeq[r, q[t]], aeq[r, c[t]], aeq[r, d[t]] = 1, -1 / cop[t], -1, 1      # meter
        beq[r] = base[t]
        r += 1
    aub, bub, r = lil_matrix((3 * N + 1, nv)), np.zeros(3 * N + 1), 0
    for t in range(N):
        aub[r, g[t]], aub[r, P] = 1, -1                        # the peak is at least every interval's demand
        r += 1
        aub[r, T[t]], aub[r, v[t]] = 1, -1                     # comfort: upper bound always, lower bound while occupied
        bub[r] = comfort[1] if busy[t] else UNOCC_MAX
        r += 1
        aub[r, T[t]], aub[r, v[t]] = -1, -1
        bub[r] = -(comfort[0] if busy[t] else 18.0)
        r += 1
    aub[r, s[N - 1]] = -1                                      # no free energy: end the day with at least the charge it started with
    bub[r] = -t0_state["soc"]
    bounds = [(0, p["qmax"])] * N + [(10, 40)] * N + [(0, p["batt_kw"])] * (2 * N) + [(0, p["batt_kwh"])] * N + [(0, None)] * (2 * N) + [(mtd_peak, None)]
    res = linprog(cost, A_ub=aub.tocsr(), b_ub=bub, A_eq=aeq.tocsr(), b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"plan infeasible: {res.message}")
    x = res.x
    return {"hod": hod, "busy": busy, "q": x[q], "zone": x[T], "batt": x[c] - x[d], "soc": x[s], "grid": x[g], "peak": float(x[P]), "price": rate,
            "setpoint": np.clip(x[T], *SETPOINT_LIMITS), "comfort_slack": float(x[v].sum()),
            "expected": {"energy_cost": float((rate * x[g] * DT).sum()), "peak_kw": float(x[P]), "kwh": float(x[g].sum() * DT)},
            "solver": {"name": "HiGHS (scipy.optimize.linprog)", "variables": nv, "constraints": 6 * N + 1, "iterations": int(res.nit)}}


def safety(p, schedule, comfort):
    """control-gateway envelope. Returns a list of violations; an empty list means the schedule may be dispatched."""
    bad = []
    sp, batt, busy = np.asarray(schedule["setpoint"]), np.asarray(schedule["batt"]), np.asarray(schedule["busy"])
    if sp.min() < SETPOINT_LIMITS[0] or sp.max() > SETPOINT_LIMITS[1]:
        bad.append(f"set-point outside the absolute envelope {SETPOINT_LIMITS}")
    if busy.any() and (sp[busy].min() < comfort[0] - 1e-6 or sp[busy].max() > comfort[1] + 1e-6):
        bad.append(f"occupied set-point outside the comfort band {comfort}")
    if np.abs(batt).max() > p["batt_kw"] + 1e-6:
        bad.append("battery power above its rating")
    soc = np.asarray(schedule["soc"])
    if soc.min() < -1e-6 or soc.max() > p["batt_kwh"] + 1e-6:
        bad.append("battery state of charge outside 0-100%")
    if np.asarray(schedule["q"]).max() > p["qmax"] + 1e-6:
        bad.append("cooling above plant capacity")
    return bad
