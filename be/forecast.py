"""forecast-service: next-day hourly load from calendar, weather forecast, occupancy schedule and lagged load."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

VERSION = "load-gb-1.0.0"
TEST_DAYS = 60


def features(load, oat, occ, hours, dow0, b):
    """Rows for the given hour indices of one building. Load is expressed relative to the building's own recent level, so one
    model serves buildings of any size. Lags are a day and a week back: a day-ahead forecast never sees its own day."""
    hours = np.asarray(hours)
    d0 = hours - hours % 24                                           # first hour of each row's day
    level = np.array([load[max(0, a - 28 * 24):a].mean() for a in d0])
    return np.column_stack([hours % 24, (dow0 + hours // 24) % 7, oat[hours], occ[hours], load[hours - 24] / level, load[hours - 168] / level,
                            np.array([oat[a:a + 24].max() for a in d0]), np.array([oat[max(0, a - 24):a].mean() for a in d0]),
                            np.array([oat[max(0, h - 6):h + 1].mean() for h in hours])]), level


def dataset(hist, dow0, hours):
    x, y, lv = [], [], []
    for b in range(hist["meter_kw"].shape[0]):
        f, level = features(hist["meter_kw"][b], hist["oat"][b], hist["occ"][b], hours, dow0, b)
        x.append(f)
        lv.append(level)
        y.append(hist["meter_kw"][b][hours])
    return np.vstack(x), np.concatenate(y), np.concatenate(lv)


def train(hist, dow0):
    """-> (model, metrics). Held out: the last TEST_DAYS days of every building. Baseline: the same hour one week earlier."""
    n_h = hist["meter_kw"].shape[1]
    cut = n_h - TEST_DAYS * 24
    xtr, ytr, ltr = dataset(hist, dow0, np.arange(28 * 24, cut))
    xte, yte, lte = dataset(hist, dow0, np.arange(cut, n_h))
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, categorical_features=[0, 1], random_state=0).fit(xtr, ytr / ltr)
    pred = model.predict(xte) * lte
    mape = lambda a, f: float(np.mean(np.abs(a - f) / np.maximum(a, 1)))      # noqa: E731
    day_peak = lambda v: v.reshape(hist["meter_kw"].shape[0], TEST_DAYS, 24).max(axis=2)      # noqa: E731
    metrics = {"n_train": int(len(ytr)), "n_test": int(len(yte)),
               "model": {"mape": round(mape(yte, pred), 4), "daily_peak_mape": round(mape(day_peak(yte), day_peak(pred)), 4)},
               "baseline": {"name": "same hour last week", "mape": round(mape(yte, xte[:, 5] * lte), 4), "daily_peak_mape": round(mape(day_peak(yte), day_peak(xte[:, 5] * lte)), 4),
                            "same_hour_yesterday_mape": round(mape(yte, xte[:, 4] * lte), 4)}}
    return model, metrics
