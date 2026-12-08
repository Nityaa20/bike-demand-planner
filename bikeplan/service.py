"""Glue used by the pipeline, the tests and the Streamlit app: loads data + saved models and
produces a complete operator-facing explanation for (model, day)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from .explain import Explainer, hour_label
from .features import build_feature_table
from .models import BaselineWeekly, LGBModel, ProphetModel
from .reliability import ReliabilityAssessor, band

MODEL_INFO = {
    "lgbm": dict(label="Gradient boosting model", cls=LGBModel, ext="txt"),
    "prophet": dict(label="Prophet — classical time-series model", cls=ProphetModel, ext="json"),
    "baseline": dict(label="Same hour last week", cls=BaselineWeekly, ext=None),
}


class PlannerService:
    def __init__(self, art=C.ART, grid=None, feed=None):
        self.art = Path(art)
        self.grid = D.load_grid() if grid is None else grid
        self.feed = D.simulate_forecast_feed(self.grid) if feed is None else feed
        self.cfg = C.load_best()
        self.F = build_feature_table(self.grid, self.feed, self.cfg["lgb"]["weather_mode"])
        self.test_start, self.last_day = D.split_dates(self.grid)
        self.days = pd.date_range(self.test_start, self.last_day)
        self.E = Explainer(self.F)
        self.R = ReliabilityAssessor(self.F)
        meta_p = self.art / "meta.json"
        self.meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        cal_p = self.art / "calibration.json"
        self.calib = json.loads(cal_p.read_text()) if cal_p.exists() else {}
        self._models = {}

    # ---------------------------------------------------------------- models
    def retrain_every(self, key):
        return {"lgbm": self.cfg["lgb"]["retrain_every"], "prophet": self.cfg["prophet"]["retrain_every"]}.get(key, 1)

    def origin_for(self, key, day):
        k = (pd.Timestamp(day).normalize() - self.test_start).days // self.retrain_every(key)
        return self.test_start + pd.Timedelta(days=k * self.retrain_every(key))

    def model_for(self, key, day):
        if key == "baseline":
            return BaselineWeekly()
        origin = self.origin_for(key, day)
        ck = (key, origin)
        if ck not in self._models:
            info = MODEL_INFO[key]
            self._models[ck] = info["cls"].load(self.art / "models" / f"{key}_{origin:%Y-%m-%d}.{info['ext']}")
        return self._models[ck]

    # ---------------------------------------------------------- explanation
    def _interval_factory(self, key):
        cal = self.calib.get(key)
        if not cal:
            return None
        return lambda level: (lambda yhat: band(yhat, cal[level]))

    def explain(self, key, day, model=None, X_day=None, F_override=None):
        day = pd.Timestamp(day).normalize()
        model = model or self.model_for(key, day)
        out = self.E.explain(
            model, day, X_day=X_day,
            assess=lambda d, feats, used, ctx: self.R.assess(d, feats, used, ctx, model_is_pattern_copy=(key == "baseline")),
            interval_factory=self._interval_factory(key), model_name=MODEL_INFO[key]["label"])
        out["recommendation"] = recommend(out)
        out["weather_summary"] = self.weather_summary(day if X_day is None else None, X_day)
        return out

    def weather_summary(self, day, X_day=None):
        X = self.E.day_rows(day) if X_day is None else X_day
        t = X["temp"].mean() * C.TEMP_MAX_C
        sky = {1: "mostly clear", 2: "misty or cloudy", 3: "rain or snow", 4: "heavy rain or snow"}
        s = int(X["weathersit"].mode().iloc[0])
        return (f"Forecast for the day (as known at midnight): about {t:.0f}°C, {sky[s]}, "
                f"wind about {X['windspeed'].mean() * C.WIND_MAX:.0f} km/h, humidity about {X['hum'].mean() * 100:.0f}%.")

    def actuals(self, day):
        day = pd.Timestamp(day).normalize()
        return self.F.loc[day: day + pd.Timedelta(hours=23), "y"].to_numpy()

    def observed_weather_review(self, day):
        """AFTER-THE-FACT only (never used by forecasts or explanations)."""
        day = pd.Timestamp(day).normalize()
        g = self.grid.loc[day: day + pd.Timedelta(hours=23)]
        f = self.F.loc[day: day + pd.Timedelta(hours=23)]
        return dict(actual_temp=float(g["temp"].mean() * C.TEMP_MAX_C), forecast_temp=float(f["temp"].mean() * C.TEMP_MAX_C),
                    actual_wet_share=float((g["weathersit"] >= 3).mean()), forecast_wet_share=float((f["weathersit"] >= 3).mean()),
                    actual_wind=float(g["windspeed"].mean() * C.WIND_MAX), forecast_wind=float(f["windspeed"].mean() * C.WIND_MAX))


def _runs(mask):
    runs, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            runs.append((start, i - 1))
            start = None
    return runs


def recommend(out: dict) -> dict:
    """Operator advice built from this forecast's numbers and its reliability level."""
    y = np.array(out["forecast_hourly"])
    mx = float(y.max())
    lines = []
    if mx < 60:
        lines.append("Demand stays very low all day. No special rebalancing is needed; keep a normal overnight check.")
    else:
        hot = [r for r in _runs(y >= 0.6 * mx)]
        hot = sorted(hot, key=lambda r: -y[r[0]:r[1] + 1].max())[:2]
        for a, b in sorted(hot):
            pk = y[a:b + 1].max()
            ready = max(a - 2, 0)
            win = f"the {hour_label(a)}–{hour_label(b + 1 if b < 23 else 0)} window" if a != b else f"the hour around {hour_label(a)}"
            lines.append(f"Rebalance by {hour_label(ready)}: demand is expected to build to about {int(round(pk, -1)):,} rentals/hour "
                         f"in {win}.")
        if len(hot) == 2:
            (a1, b1), (a2, b2) = sorted(hot)
            if a2 - b1 >= 4:
                lines.append(f"The quieter spell between {hour_label(b1 + 1)} and {hour_label(a2)} is the best time to move bikes by truck.")
        elif len(hot) == 1:
            lines.append("Move bikes overnight or in the early hours, before the busy window, when the roads and docks are quiet.")
    level = out.get("reliability", {}).get("level", "High")
    if level == "Low":
        lines.append("Confidence is LOW today: treat the numbers as a rough guide, keep extra bikes and empty docks flexible, and "
                     "compare actual rentals with this forecast in the first hours so you can adjust.")
    elif level == "Medium":
        lines.append("Confidence is medium: follow the plan, but keep a small reserve and glance at actual rentals in the morning.")
    if "ignored_text" in out["day"] and out["day"]["ignored_text"]:
        lines.append("Note: " + out["day"]["ignored_text"])
    return dict(lines=lines, text=" ".join(lines))
