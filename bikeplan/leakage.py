"""Mechanical leakage tests.

Idea: if a forecast for day D truly uses only information from before D 00:00, then
DESTROYING everything observed from D 00:00 onward (rentals AND observed weather) must not
change the forecast, nor the explanation text, by even one bit. We train a fresh model
from the corrupted data, forecast the day, explain it, and compare with the clean run.

A POSITIVE CONTROL proves the test can detect leaks: a model that is fed the observed
weather of the forecast day ('oracle' mode) does change when that weather is corrupted."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from .explain import Explainer
from .features import build_feature_table
from .models import build_model
from .reliability import ReliabilityAssessor


def _fit_predict(key, cfg, F, day):
    origin = pd.Timestamp(day).normalize()
    tr = F[F.index < origin]
    w = {"lgbm": cfg["lgb"]["window_days"]}.get(key)
    if w:
        tr = tr[tr.index >= origin - pd.Timedelta(days=w)]
    m = build_model(key, cfg).fit(tr)
    X = F.loc[origin: origin + pd.Timedelta(hours=23)]
    return m, m.predict(X)


def _texts(explainer, assessor, model, day):
    o = explainer.explain(model, day, assess=lambda d, f, u, c: assessor.assess(d, f, u, c))
    parts = [o["day"]["headline"]] + [r["text"] for r in o["day"]["reasons"]]
    for p in o["peaks"]:
        parts += [p["summary"], p["rhythm_text"]] + [r["text"] for r in p["reasons"]]
    parts.append(o["reliability"]["text"])
    return "\n".join(parts)


def corrupt_from(grid: pd.DataFrame, origin, seed=7) -> pd.DataFrame:
    g = grid.copy()
    rng = np.random.default_rng(seed)
    m = g.index >= origin
    n = int(m.sum())
    g.loc[m, "cnt"] = rng.integers(0, 1200, n).astype(float)
    g.loc[m, "temp"] = rng.uniform(0, 1, n)
    g.loc[m, "atemp"] = rng.uniform(0, 1, n)
    g.loc[m, "hum"] = rng.uniform(0, 1, n)
    g.loc[m, "windspeed"] = rng.uniform(0, 1, n)
    g.loc[m, "weathersit"] = rng.integers(1, 5, n)
    return g


def run_leakage_checks(grid, feed, cfg, days, keys=("baseline", "lgbm", "prophet")) -> dict:
    mode = cfg["lgb"]["weather_mode"]
    F = build_feature_table(grid, feed, mode)
    results, ok_all = [], True
    for day in days:
        day = pd.Timestamp(day).normalize()
        g2 = corrupt_from(grid, day)
        F2 = build_feature_table(g2, feed, mode)          # feed = forecast archive, an allowed external input
        for key in keys:
            m1, p1 = _fit_predict(key, cfg, F, day)
            m2, p2 = _fit_predict(key, cfg, F2, day)
            same_fc = bool(np.allclose(p1, p2, rtol=0, atol=1e-9))
            t1 = _texts(Explainer(F), ReliabilityAssessor(F), m1, day)
            t2 = _texts(Explainer(F2), ReliabilityAssessor(F2), m2, day)
            same_tx = t1 == t2
            ok_all &= same_fc and same_tx
            results.append(dict(day=str(day.date()), model=key, forecast_identical=same_fc,
                                max_abs_forecast_diff=float(np.max(np.abs(p1 - p2))), explanation_identical=same_tx))
    # positive control: with ORACLE weather the corrupted run must differ (proves the test can see leaks)
    day = pd.Timestamp(days[0]).normalize()
    Fo, Fo2 = build_feature_table(grid, feed, "oracle"), build_feature_table(corrupt_from(grid, day), feed, "oracle")
    _, a = _fit_predict("lgbm", cfg, Fo, day)
    _, b = _fit_predict("lgbm", cfg, Fo2, day)
    control = float(np.max(np.abs(a - b)))
    return dict(passed=bool(ok_all), positive_control_detects_leak=bool(control > 1.0),
                positive_control_max_diff=control, n_checks=len(results), details=results)
