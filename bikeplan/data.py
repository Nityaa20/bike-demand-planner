"""Data loading, the full hourly grid, and the simulated day-ahead weather feed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

WEATHER_COLS = ["temp", "atemp", "hum", "windspeed", "weathersit"]


def load_grid(path=C.DATA_PATH) -> pd.DataFrame:
    """Hourly grid with no gaps. Hours absent from the CSV (165 of them, mostly
    overnight or during Hurricane Sandy) had no recorded rentals, so cnt = 0."""
    df = pd.read_csv(path, parse_dates=["dteday"])
    df["ts"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    df = df.set_index("ts").sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name="ts")
    g = df.reindex(full)
    g["was_missing"] = g["cnt"].isna()
    g["cnt"] = g["cnt"].fillna(0.0)
    date = g.index.normalize()
    for c in ["holiday", "workingday"]:          # day-level calendar facts
        per_day = df.groupby(df.index.normalize())[c].max()
        g[c] = per_day.reindex(date).values
    g["holiday"] = g["holiday"].fillna(0).astype(int)
    g["workingday"] = g["workingday"].fillna(0).astype(int)
    for c in ["temp", "atemp", "hum", "windspeed"]:
        g[c] = g[c].interpolate(limit=12, limit_direction="both").ffill().bfill()
    g["weathersit"] = g["weathersit"].ffill().bfill().round().astype(int)
    return g[["cnt", "holiday", "workingday", "was_missing"] + WEATHER_COLS]


def split_dates(grid: pd.DataFrame):
    last_day = grid.index.max().normalize()
    test_start = last_day - pd.Timedelta(days=C.TEST_DAYS - 1)
    return test_start, last_day


def simulate_forecast_feed(grid: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Turn OBSERVED weather into a plausible DAY-AHEAD FORECAST of that weather.

    Real operators receive a forecast, not the weather that happens. The dataset has
    no archived forecasts, so we add realistic errors: a per-day bias (forecasts are
    wrong in a persistent way for a whole day) plus hourly noise, and occasional
    one-step mistakes in the sky category. Noise for a given date depends only on
    (seed, date), so it is identical no matter where the data is cut. The same feed
    is used for training, so the model learns how much to trust weather forecasts."""
    n = C.FEED_NOISE
    out = grid[WEATHER_COLS].copy().astype(float)
    dates = grid.index.normalize()
    for d in dates.unique():
        rng = np.random.default_rng([seed, d.toordinal()])
        pos = np.where(dates == d)[0]
        k = len(pos)
        dt = rng.normal(0, n["temp_day_sd_c"]) + rng.normal(0, n["temp_hr_sd_c"], k)
        out.iloc[pos, out.columns.get_loc("temp")] += dt / C.TEMP_MAX_C
        out.iloc[pos, out.columns.get_loc("atemp")] += dt / C.ATEMP_MAX_C
        out.iloc[pos, out.columns.get_loc("hum")] += rng.normal(0, n["hum_day_sd"]) + rng.normal(0, n["hum_hr_sd"], k)
        out.iloc[pos, out.columns.get_loc("windspeed")] += rng.normal(0, n["wind_day_sd"]) + rng.normal(0, n["wind_hr_sd"], k)
        day_shift = rng.choice([-1, 1]) if rng.random() < n["sky_day_flip_p"] else 0
        hr_shift = np.where(rng.random(k) < n["sky_hr_flip_p"], rng.choice([-1, 1], k), 0)
        out.iloc[pos, out.columns.get_loc("weathersit")] += day_shift + hr_shift
    out["temp"] = out["temp"].clip(0.0, 1.0)
    out["atemp"] = out["atemp"].clip(0.0, 1.0)
    out["hum"] = out["hum"].clip(0.05, 1.0)
    out["windspeed"] = out["windspeed"].clip(0.0, 1.0)
    out["weathersit"] = out["weathersit"].round().clip(1, 4).astype(int)
    return out


def weather_block(grid: pd.DataFrame, feed: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Weather columns the model is allowed to see for each target hour.

    forecast    : simulated day-ahead forecast (the legitimate choice)
    persistence : weather observed at 23:00 the day before, held for the whole day
    none        : no weather at all
    oracle      : the weather that actually happened (NOT available in reality;
                  used only as a clearly-labelled upper-bound reference)"""
    idx = grid.index
    if mode == "forecast":
        return feed[WEATHER_COLS].copy()
    if mode == "oracle":
        return grid[WEATHER_COLS].copy()
    if mode == "persistence":
        last_obs_time = idx.normalize() - pd.Timedelta(hours=1)
        vals = grid[WEATHER_COLS].reindex(last_obs_time)
        vals.index = idx
        return vals.bfill()
    if mode == "none":
        return pd.DataFrame(index=idx)
    raise ValueError(mode)
