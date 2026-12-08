"""Forecasting models. All share one interface:

    fit(F, y)            F = feature rows strictly before the forecast origin
    predict(F) -> array  F = feature rows of the day to forecast (any columns it needs)

Because every model is a plain function of the feature table, the explanation
engine can probe ANY of them the same way (what happens if an input changes?)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .features import FEATURE_SETS, WEATHER_FEATS

import warnings

warnings.filterwarnings("ignore", message=".*Yearly seasonality.*")


def _quiet_prophet():
    for name in ("cmdstanpy", "prophet", "prophet.plot"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.ERROR)
        lg.handlers = [h for h in lg.handlers if not isinstance(h, logging.StreamHandler)] or lg.handlers
        lg.propagate = False


class BaselineWeekly:
    """Same hour, same weekday, last week."""
    key = "baseline"
    name = "Same hour last week (baseline)"
    short = "Baseline"

    def fit(self, F, y=None):
        return self

    def predict(self, F):
        return F["lag_168"].fillna(F["same_hr_mean4"]).to_numpy(float)

    def save(self, path): Path(path).write_text(json.dumps({"type": "baseline"}))

    @classmethod
    def load(cls, path): return cls()


class Baseline4Week:
    """Average of the same hour on the same weekday over the last 4 weeks (a stronger baseline)."""
    key = "baseline4"
    name = "Average of same hour, last 4 weeks"
    short = "4-week average"

    def fit(self, F, y=None):
        return self

    def predict(self, F):
        return F["same_hr_mean4"].to_numpy(float)

    def save(self, path): Path(path).write_text(json.dumps({"type": "baseline4"}))

    @classmethod
    def load(cls, path): return cls()


class LGBModel:
    """Gradient boosting on calendar + lag + weather-forecast features."""
    key = "lgbm"
    name = "Gradient boosting model"
    short = "Gradient boosting"

    def __init__(self, cfg: dict | None = None, weather_available: bool = True):
        import lightgbm as lgb  # noqa: F401
        self.cfg = {**C.DEFAULT_LGB, **(cfg or {})}
        self.features: list[str] | None = None
        self.booster = None
        self.weather_available = weather_available

    def _columns(self, F):
        cols = list(FEATURE_SETS[self.cfg["feature_set"]])
        cols += [w for w in WEATHER_FEATS if w in F.columns]
        return cols

    def fit(self, F, y=None):
        import lightgbm as lgb
        cfg = self.cfg
        self.features = self._columns(F)
        X = F[self.features]
        t = F["y"] if y is None else y
        ok = X.notna().all(axis=1)
        X, t = X[ok], t[ok]
        t = np.log1p(t) if cfg["transform"] == "log1p" else t
        m = lgb.LGBMRegressor(
            n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"],
            num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"],
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=C.SEED, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)
        m.fit(X, t)
        self.booster = m.booster_
        return self

    def predict(self, F):
        p = self.booster.predict(F[self.features])
        p = np.expm1(p) if self.cfg["transform"] == "log1p" else p
        return np.clip(p, 0, None)

    def save(self, path):
        path = Path(path)
        self.booster.save_model(str(path))
        path.with_suffix(".json").write_text(json.dumps({"cfg": self.cfg, "features": self.features}))

    @classmethod
    def load(cls, path):
        import lightgbm as lgb
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        m = cls(meta["cfg"])
        m.features = meta["features"]
        m.booster = lgb.Booster(model_file=str(path))
        return m


class ProphetModel:
    """Classical decomposable time-series model (trend + yearly + weekly + daily
    seasonality, with separate daily shapes for working days and days off) plus
    weather-forecast and holiday regressors. No recent-demand (lag) inputs."""
    key = "prophet"
    name = "Prophet (classical time series)"
    short = "Prophet"
    REGS = ["temp", "hum", "windspeed", "weathersit", "holiday"]

    def __init__(self, cfg: dict | None = None):
        self.cfg = {**C.DEFAULT_PROPHET, **(cfg or {})}
        self.m = None

    def _frame(self, F):
        df = pd.DataFrame({"ds": F.index})
        for c in self.REGS:
            df[c] = F[c].to_numpy(float)
        wk = ((F["workingday"].to_numpy() == 1))
        df["is_work"] = wk
        df["is_off"] = ~wk
        return df

    def fit(self, F, y=None):
        from prophet import Prophet
        _quiet_prophet()
        cfg = self.cfg
        if cfg.get("window_days"):
            F = F[F.index >= F.index.max() - pd.Timedelta(days=cfg["window_days"])]
        df = self._frame(F)
        df["y"] = F["y"].to_numpy(float)
        m = Prophet(growth="linear", yearly_seasonality=6, weekly_seasonality=3, daily_seasonality=False,
                    seasonality_mode=cfg["seasonality_mode"],
                    changepoint_prior_scale=cfg["changepoint_prior_scale"], uncertainty_samples=0)
        m.add_seasonality("daily_work", period=1, fourier_order=cfg["fourier_work"], condition_name="is_work")
        m.add_seasonality("daily_off", period=1, fourier_order=cfg["fourier_off"], condition_name="is_off")
        for r in self.REGS:
            m.add_regressor(r, mode="additive" if r != "holiday" else cfg["seasonality_mode"])
        m.fit(df)
        self.m = m
        return self

    def predict(self, F):
        # Prophet sorts rows by timestamp internally. Our explanation engine stacks many copies of
        # the same day, so make timestamps unique (+i microseconds), sort ourselves, and undo the order.
        df = self._frame(F)
        df["ds"] = df["ds"] + pd.to_timedelta(np.arange(len(df)), unit="us")
        order = np.argsort(df["ds"].to_numpy(), kind="stable")
        pred = self.m.predict(df.iloc[order].reset_index(drop=True))["yhat"].to_numpy(float)
        out = np.empty(len(df))
        out[order] = pred
        return np.clip(out, 0, None)

    def save(self, path):
        from prophet.serialize import model_to_json
        Path(path).write_text(model_to_json(self.m))

    @classmethod
    def load(cls, path):
        from prophet.serialize import model_from_json
        m = cls()
        m.m = model_from_json(Path(path).read_text())
        return m


MODEL_CLASSES = {c.key: c for c in (BaselineWeekly, Baseline4Week, LGBModel, ProphetModel)}


def build_model(key: str, cfg: dict):
    """Fresh, unfitted model of the given kind with the tuned configuration."""
    if key == "baseline":
        return BaselineWeekly()
    if key == "baseline4":
        return Baseline4Week()
    if key == "lgbm":
        return LGBModel(cfg["lgb"])
    if key == "prophet":
        return ProphetModel(cfg["prophet"])
    raise KeyError(key)
