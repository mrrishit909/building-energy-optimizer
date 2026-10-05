"""Unit tests: simulator physics, sensor quality, fault rules, the optimizer and its safety envelope, savings maths."""
import numpy as np
import pytest

from be import faults, mpc, mv, sim

P = {"area": 100_000.0, "C": 2000.0, "UA": 30.0, "UAv": 45.0, "people": 400.0, "plug": 150.0, "solar": 140.0, "qmax": 1100.0, "cop": 5.5, "fan": 35.0, "hmax": 300.0,
     "batt_kwh": 500.0, "batt_kw": 125.0, "kp": sim.KP, "climate": 0.0}
A = {k: np.array([v]) for k, v in P.items()}


def day(t_out=32.0, control=None, faults_=None, dt=0.25):
    n = int(24 / dt)
    occ = np.repeat(sim.occupancy(24, 0), n // 24)
    hod = np.repeat(np.arange(24), n // 24)
    return sim.run(A, np.full((1, n), t_out), occ, hod, dt, {"T": np.array([24.0]), "soc": np.array([250.0])}, control=control, faults=faults_), occ, hod


def test_thermostat_holds_the_setpoint_and_a_degraded_chiller_uses_more_power():
    (out, _), occ, _ = day()
    busy = occ > 0.2
    assert abs(out["zone"][0][busy][8:].mean() - sim.OCC_SP) < 0.6
    (bad, _), _, _ = day(faults_={"health": np.full((1, 96), 0.7)})
    assert bad["cooling_kw"].sum() == pytest.approx(out["cooling_kw"].sum(), rel=0.01)          # same cooling delivered...
    assert bad["chiller_kw"].sum() == pytest.approx(out["chiller_kw"].sum() / 0.7, rel=0.02)    # ...for 1/0.7 of the electricity


def test_battery_cannot_discharge_below_empty_or_charge_above_full():
    (out, end), _, _ = day(control={"batt": np.full((1, 96), -125.0)})
    assert out["soc"].min() >= -1e-9 and end["soc"][0] == pytest.approx(0, abs=1e-6)
    (out, _), _, _ = day(control={"batt": np.full((1, 96), 125.0)})
    assert out["soc"].max() <= 500 + 1e-6


def test_time_of_use_price_and_peak():
    assert sim.price(np.array([3, 9, 16, 21, 23])).tolist() == [0.09, 0.14, 0.28, 0.14, 0.09]
    meter = np.r_[np.full(48, 100.0), np.full(4, 400.0), np.full(44, 100.0)]
    energy, peak = sim.cost(meter, np.repeat(np.arange(24), 4), 0.25)
    assert peak == 400 and energy == pytest.approx(sum(m * p * 0.25 for m, p in zip(meter, sim.price(np.repeat(np.arange(24), 4)))))


def test_sensor_quality_tags():
    v = [21.0, 21.1, 99.0] + [22.0] * 30 + [22.5]
    q = faults.sensor_quality(v, 5, 40, stuck_after=30)
    assert q[2] == "out_of_range" and list(q[3:33]) == ["stuck"] * 30 and q[0] == q[-1] == "ok"


def hourly_frame(days=120, **over):
    n = days * 24
    oat = 26 + 6 * np.sin(2 * np.pi * (np.arange(n) % 24 - 9) / 24)
    cool = np.where((np.arange(n) % 24 >= 7) & (np.arange(n) % 24 < 19), 500.0, 0.0)
    h = {"oat": oat, "cooling_kw": cool, "chiller_kw": cool / (5.5 * (1 - 0.02 * (oat - 30))), "heating_kw": np.zeros(n), "meter_kw": 100 + cool / 5,
         "zone_meas": np.full(n, 23.0), "return_temp": np.full(n, 23.2), "mixed_temp": 23.2 + 0.2 * (oat - 23.2) - 0.2, "damper_cmd": np.full(n, 0.2)}
    h.update(over)
    return h


def test_fault_rules_fire_on_their_fault_and_stay_quiet_on_a_healthy_building():
    assert faults.detect(hourly_frame(), P) == []
    h = hourly_frame()
    h["chiller_kw"][80 * 24:] /= 0.8                                           # chiller 20% less efficient from day 80
    (f,) = faults.detect(h, P)
    assert f["type"] == "chiller_degradation" and f["start_day"] == 80 and f["evidence"]["cop_ratio_recent"] == pytest.approx(0.8, abs=0.01)
    assert f["cost_per_day"] == pytest.approx(h["chiller_kw"][100 * 24:101 * 24].sum() * 0.2 * faults.BLENDED, rel=0.02)
    h = hourly_frame()
    h["mixed_temp"][60 * 24:] = (23.2 + 0.7 * (h["oat"] - 23.2) - 0.2)[60 * 24:]  # damper stuck 70% open against a 20% command
    assert [f["type"] for f in faults.detect(h, P)] == ["stuck_damper"]
    h = hourly_frame()
    h["heating_kw"][50 * 24:70 * 24] = 80.0
    assert [(f["type"], f["start_day"], f["last_day"]) for f in faults.detect(h, P)] == [("simultaneous_heat_cool", 50, 69)]
    h = hourly_frame()
    h["zone_meas"][70 * 24:] += 1.5
    (f,) = faults.detect(h, P)
    assert f["type"] == "sensor_drift" and f["evidence"]["shift_c"] == pytest.approx(1.5, abs=0.1)


def test_plan_precools_shifts_load_and_respects_every_limit():
    t_out = 30 + 7 * np.sin(2 * np.pi * (np.arange(24) - 9) / 24)
    occ = sim.occupancy(24, 0)
    plan = mpc.plan(P, {"T": 25.0, "soc": 250.0}, t_out, occ, (21.5, 24.5), 0.0)
    busy = plan["busy"]
    assert plan["comfort_slack"] < 1e-6 and plan["zone"][busy].max() <= 24.5 + 1e-6 and plan["zone"][busy].min() >= 21.5 - 1e-6
    assert mpc.safety(P, plan, (21.5, 24.5)) == []
    on_peak = (plan["hod"] >= 15) & (plan["hod"] < 20)
    assert plan["batt"][on_peak].sum() < 0 and plan["batt"].max() > 0                           # discharges into the expensive hours, recharges elsewhere
    assert plan["zone"][busy][:8].mean() < plan["zone"][busy][-8:].mean()                       # cool early, drift late
    assert plan["soc"][-1] >= 250 - 1e-6 and plan["grid"].max() <= plan["peak"] + 1e-6
    # run both through the simulator on the same day: the plan must be cheaper and flatter than the fixed schedule
    control = {"sp": np.repeat(plan["setpoint"], 1)[None, :], "q_ff": plan["q"][None, :], "batt": plan["batt"][None, :]}
    n = 96
    (act, _), _, hod = (sim.run(A, np.repeat(t_out, 4)[None, :], np.repeat(occ, 4), np.repeat(np.arange(24), 4), 0.25, {"T": np.array([25.0]), "soc": np.array([250.0])}, control=control), None, np.repeat(np.arange(24), 4))
    ref, _ = sim.run(A, np.repeat(t_out, 4)[None, :], np.repeat(occ, 4), hod, 0.25, {"T": np.array([25.0]), "soc": np.array([250.0])})
    e1, p1 = sim.cost(act["meter_kw"][0], hod, 0.25)
    e0, p0 = sim.cost(ref["meter_kw"][0], hod, 0.25)
    assert e1 < e0 and p1 < p0 and n == len(hod)


def test_safety_envelope_rejects_unsafe_schedules():
    ok = {"setpoint": np.full(96, 23.0), "batt": np.zeros(96), "busy": np.ones(96, bool), "soc": np.full(96, 250.0), "q": np.zeros(96)}
    assert mpc.safety(P, ok, (21.5, 24.5)) == []
    assert "comfort band" in mpc.safety(P, {**ok, "setpoint": np.full(96, 26.0)}, (21.5, 24.5))[0]
    assert "absolute envelope" in mpc.safety(P, {**ok, "setpoint": np.full(96, 30.0), "busy": np.zeros(96, bool)}, (21.5, 24.5))[0]
    assert mpc.safety(P, {**ok, "batt": np.full(96, 200.0)}, (21.5, 24.5)) == ["battery power above its rating"]
    assert mpc.safety(P, {**ok, "soc": np.full(96, 600.0)}, (21.5, 24.5)) == ["battery state of charge outside 0-100%"]
    assert mpc.safety(P, {**ok, "q": np.full(96, 5000.0)}, (21.5, 24.5)) == ["cooling above plant capacity"]


def test_savings_recover_a_known_reduction_and_flag_one_inside_the_noise():
    rng = np.random.default_rng(0)
    oat = np.repeat(rng.uniform(18, 34, 63), 24)
    occ = np.tile(sim.occupancy(24, 0), 63)
    meter = 100 + 12 * np.maximum(oat - 18, 0) + 150 * occ + rng.normal(0, 5, len(oat))
    pre = mv.daily(meter[:56 * 24], oat[:56 * 24], occ[:56 * 24])
    post_true = meter[56 * 24:] * 0.85                                          # a real 15% cut
    out = mv.savings(mv.baseline(pre), mv.daily(post_true, oat[56 * 24:], occ[56 * 24:]))
    assert out["kwh"]["savings"] == pytest.approx(0.15 * meter[56 * 24:].sum(), rel=0.08) and out["kwh"]["established"]
    same = mv.savings(mv.baseline(pre), mv.daily(meter[56 * 24:], oat[56 * 24:], occ[56 * 24:]))
    assert not same["kwh"]["established"]                                       # no change: any "saving" is inside the error band
