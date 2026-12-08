"""Leak-safe feature table.

Every row is a target hour (day D, hour h). The forecast is issued at 00:00 on D, so
a feature may only use (a) observations strictly before 00:00 on D, (b) the public
holiday calendar, (c) the weather FORECAST for D. All lags are >= 24 hours, which is
exactly the set of lags available for all 24 hours of the day at 00:00."""
from __future__ import annotations

import pandas as pd

from .data import weather_block

# Operator-meaningful factor groups. These are what explanations talk about.
GROUPS = {
    "daytype": ["workingday", "holiday", "near_holiday"],
    "temp": ["temp", "atemp"],
    "sky": ["weathersit"],
    "air": ["hum", "windspeed"],
    "level": ["lag_24", "lag_48", "prev_day_total", "prev_7d_mean", "prev_day_rel"],
    "pattern": ["lag_168", "lag_336", "same_hr_mean4"],
}
FIXED = ["hr", "weekday", "month"]
WEATHER_FEATS = GROUPS["temp"] + GROUPS["sky"] + GROUPS["air"]

FEATURE_SETS = {
    "calendar_only": FIXED + GROUPS["daytype"],
    "lag168": FIXED + GROUPS["daytype"] + ["lag_168"],
    "lags_24_168": FIXED + GROUPS["daytype"] + ["lag_24", "lag_168"],
    "lags_multi": FIXED + GROUPS["daytype"] + ["lag_24", "lag_48", "lag_168", "lag_336", "same_hr_mean4"],
    "lags_level": FIXED + GROUPS["daytype"] + GROUPS["level"] + GROUPS["pattern"],
}


def build_feature_table(grid: pd.DataFrame, feed: pd.DataFrame, weather_mode: str = "forecast") -> pd.DataFrame:
    y = grid["cnt"]
    idx = grid.index
    date = idx.normalize()
    F = pd.DataFrame(index=idx)
    F["hr"] = idx.hour
    F["weekday"] = idx.dayofweek          # Monday = 0
    F["month"] = idx.month
    F["workingday"] = grid["workingday"].astype(int)
    F["holiday"] = grid["holiday"].astype(int)
    hol_day = grid["holiday"].groupby(date).max()
    near = ((hol_day.shift(1) == 1) | (hol_day.shift(-1) == 1)).astype(int)   # calendar is public in advance
    F["near_holiday"] = near.reindex(date).values

    for k in (24, 48, 168, 336):
        F[f"lag_{k}"] = y.shift(k)
    F["same_hr_mean4"] = sum(y.shift(168 * j) for j in range(1, 5)) / 4.0

    daily = y.groupby(date).sum()                     # complete days only (data starts 00:00, ends 23:00)
    prev = daily.shift(1)                             # yesterday's total, known at 00:00 today
    prev7 = prev.rolling(7).mean()                    # mean daily total over D-7..D-1
    same_wd = sum(daily.shift(7 * j) for j in range(1, 5)) / 4.0   # D-7..D-28 (same weekday)
    prev_same_wd = same_wd.shift(1)                   # same-weekday mean as seen for yesterday... (D-8..D-29)
    F["prev_day_total"] = prev.reindex(date).values
    F["prev_7d_mean"] = prev7.reindex(date).values
    F["prev_day_rel"] = (prev / prev_same_wd.replace(0, float("nan"))).reindex(date).values

    W = weather_block(grid, feed, weather_mode)
    for c in W.columns:
        F[c] = W[c].values
    F["y"] = y.values
    return F


def usable_columns(F: pd.DataFrame, feature_set: str) -> list[str]:
    return [c for c in FEATURE_SETS[feature_set] + [w for w in WEATHER_FEATS if w in F.columns]]
