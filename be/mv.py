"""mrv-service: measurement and verification of savings in the IPMVP whole-building style.

A baseline model of daily use is fitted on the weeks before the controls changed (cooling degree-days, occupancy,
weekday), then asked what those same days would have used under the new period's weather. Savings = prediction - actual.
"""
import numpy as np

VERSION = "mv-ols-1.0.0"
BALANCE_C = 18.0


def daily(meter, oat, occ, cost=None):
    d = lambda x: x[: len(x) // 24 * 24].reshape(-1, 24)      # noqa: E731
    out = {"kwh": d(meter).sum(axis=1), "peak": d(meter).max(axis=1), "cdd": np.maximum(d(oat) - BALANCE_C, 0).mean(axis=1), "occ": d(occ).mean(axis=1), "tmax": d(oat).max(axis=1)}
    if cost is not None:
        out["cost"] = d(cost).sum(axis=1)
    return out


def _x(d):
    return np.column_stack([np.ones(len(d["kwh"])), d["cdd"], d["cdd"] ** 2, d["occ"], d["occ"] * d["cdd"]])      # cooling is convex in temperature: plant efficiency falls as it gets hotter


def _fit(x, y):
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    rmse = float(np.sqrt(np.sum((y - x @ beta) ** 2) / max(1, len(y) - x.shape[1])))
    return beta, rmse / float(np.mean(y)), rmse       # coefficients, CV(RMSE) (the IPMVP fit statistic), daily RMSE


def baseline(pre):
    models = {k: _fit(_x(pre), pre[k]) for k in ("kwh", "cost") if k in pre}
    models["peak"] = _fit(np.column_stack([np.ones(len(pre["peak"])), pre["tmax"], pre["occ"]]), pre["peak"])
    return models


def savings(models, post):
    """Savings with a 95% band from the baseline's own day-to-day error. A saving smaller than its band is not established."""
    out = {}
    for k in ("kwh", "cost"):
        if k in models:
            pred = _x(post) @ models[k][0]
            band = 1.96 * models[k][2] * np.sqrt(len(pred))
            s = float(pred.sum() - post[k].sum())
            out[k] = {"baseline": float(pred.sum()), "actual": float(post[k].sum()), "savings": s, "uncertainty_95": float(band), "established": bool(abs(s) > band),
                      "cv_rmse": round(models[k][1], 4), "daily_baseline": [round(float(v), 1) for v in pred], "daily_actual": [round(float(v), 1) for v in post[k]]}
    pk = np.column_stack([np.ones(len(post["peak"])), post["tmax"], post["occ"]]) @ models["peak"][0]
    out["peak"] = {"baseline": float(pk.max()), "actual": float(post["peak"].max()), "savings": float(pk.max() - post["peak"].max()), "uncertainty_95": float(1.96 * models["peak"][2]),
                   "established": bool(abs(pk.max() - post["peak"].max()) > 1.96 * models["peak"][2]), "cv_rmse": round(models["peak"][1], 4)}
    return out
