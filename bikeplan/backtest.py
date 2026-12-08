"""Rolling day-ahead forecasting (walk-forward). No future data can reach a forecast:
the model for day D is trained only on rows strictly before the most recent retrain
origin (<= D 00:00), and the features of day D only use data before D 00:00."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd


def rolling_forecast(F: pd.DataFrame, days, make_model, retrain_every: int = 7, window_days: int | None = None,
                     keep_models: bool = False):
    """Return (DataFrame[ts, y, yhat], runtime_seconds, {retrain_origin: model})."""
    t0 = time.time()
    rows, models, model, last_origin = [], {}, None, None
    for i, day in enumerate(days):
        origin = pd.Timestamp(day).normalize()
        if model is None or i % retrain_every == 0:
            tr = F[F.index < origin]                       # strictly before the origin
            if window_days:
                tr = tr[tr.index >= origin - pd.Timedelta(days=window_days)]
            model = make_model().fit(tr)
            last_origin = origin
            if keep_models:
                models[origin] = model
        day_rows = F[(F.index >= origin) & (F.index < origin + pd.Timedelta(days=1))]
        yhat = model.predict(day_rows)
        rows.append(pd.DataFrame({"y": day_rows["y"].to_numpy(), "yhat": yhat,
                                  "retrain_origin": last_origin}, index=day_rows.index))
    out = pd.concat(rows)
    out.index.name = "ts"
    return out, time.time() - t0, models


def mae(y, yhat): return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))
def rmse(y, yhat): return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))
