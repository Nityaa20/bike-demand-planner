"""Hyper-parameter / design tuning. Uses ONLY data before the test period:
the validation window is the VAL_DAYS days immediately before it (walk-forward, same
rolling procedure as the final forecasts). The test period is never touched here.

Run one sweep:   python -m bikeplan.tuning --sweep features
Run all sweeps:  python -m bikeplan.tuning --sweep all"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import config as C
from . import data as D
from .backtest import mae, rmse, rolling_forecast
from .features import build_feature_table
from .models import LGBModel, ProphetModel

SWEEPS = {
    "features": ("feature_set", ["calendar_only", "lag168", "lags_24_168", "lags_multi", "lags_level"]),
    "weather": ("weather_mode", ["none", "persistence", "forecast", "oracle"]),
    "window": ("window_days", [60, 120, 240, 365, None]),
    "leaves": ("num_leaves", [7, 15, 31, 63]),
    "trees": ("n_estimators", [200, 400, 800]),
    "transform": ("transform", ["raw", "log1p"]),
    "retrain": ("retrain_every", [1, 7, 28]),
    "prophet": ("prophet", [dict(changepoint_prior_scale=0.01), dict(changepoint_prior_scale=0.05),
                            dict(changepoint_prior_scale=0.3), dict(fourier_work=4, fourier_off=4),
                            dict(seasonality_mode="additive")]),
}
ORDER = ["features", "weather", "window", "leaves", "trees", "transform", "retrain", "prophet"]


def _setup():
    grid = D.load_grid()
    feed = D.simulate_forecast_feed(grid)
    test_start, _ = D.split_dates(grid)
    val_days = pd.date_range(test_start - pd.Timedelta(days=C.VAL_DAYS), test_start - pd.Timedelta(days=1))
    return grid, feed, test_start, val_days


def evaluate_lgb(cfg: dict, grid, feed, val_days, test_start) -> dict:
    F = build_feature_table(grid, feed, cfg["weather_mode"])
    F = F[F.index < test_start]                       # tuning never even loads test rows
    assert F.index.max() < test_start
    out, secs, _ = rolling_forecast(F, val_days, lambda: LGBModel(cfg), cfg["retrain_every"], cfg["window_days"])
    return dict(MAE=mae(out.y, out.yhat), RMSE=rmse(out.y, out.yhat), seconds=secs)


def evaluate_prophet(cfg, grid, feed, val_days, test_start) -> dict:
    F = build_feature_table(grid, feed, "forecast")
    F = F[F.index < test_start]
    full = {**C.DEFAULT_PROPHET, **cfg}
    out, secs, _ = rolling_forecast(F, val_days, lambda: ProphetModel(full), full["retrain_every"], None)
    return dict(MAE=mae(out.y, out.yhat), RMSE=rmse(out.y, out.yhat), seconds=secs)


def run_sweep(name: str):
    grid, feed, test_start, val_days = _setup()
    best = _load_best_so_far()
    param, values = SWEEPS[name]
    rows = []
    for v in values:
        t0 = time.time()
        if name == "prophet":
            cfg = {**C.DEFAULT_PROPHET, **v}
            res = evaluate_prophet(cfg, grid, feed, val_days, test_start)
            label = ", ".join(f"{k}={x}" for k, x in v.items())
        else:
            cfg = {**best["lgb"], param: v}
            res = evaluate_lgb(cfg, grid, feed, val_days, test_start)
            label = str(v)
        res.update(sweep=name, setting=param, value=label, legit=(v != "oracle"))
        rows.append(res)
        print(f"{name:10s} {param:14s} {label:34s} MAE={res['MAE']:.2f} RMSE={res['RMSE']:.2f} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    # choose among legit values: anything within 1.5% of the best validation MAE counts as a tie,
    # and ties go to the cheapest (fastest) option -> prefer simpler / faster when accuracy is equal.
    ok = df[df["legit"]].reset_index(drop=True)
    near = ok[ok["MAE"] <= ok["MAE"].min() * 1.015]
    win = near.loc[near["seconds"].idxmin()]
    idx = list(df["value"]).index(win["value"])
    chosen = values[idx]
    df["chosen"] = df["value"] == win["value"]
    C.ART.mkdir(exist_ok=True)
    df.to_csv(C.ART / f"tuning_{name}.csv", index=False)
    if name == "prophet":
        best["prophet"] = {**best["prophet"], **chosen}
    else:
        best["lgb"][param] = chosen
    (C.ART / "best_config.json").write_text(json.dumps(best, indent=2, default=str))
    print(f"-> chosen {param} = {chosen}\n")


def _load_best_so_far():
    p = C.ART / "best_config.json"
    base = {"lgb": dict(C.DEFAULT_LGB), "prophet": dict(C.DEFAULT_PROPHET)}
    if p.exists():
        s = json.loads(p.read_text())
        for k in base:
            base[k].update(s.get(k, {}))
    return base


def all_tuning_table() -> pd.DataFrame:
    parts = [pd.read_csv(C.ART / f"tuning_{n}.csv") for n in ORDER if (C.ART / f"tuning_{n}.csv").exists()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="all", choices=["all"] + ORDER)
    ap.add_argument("--reset", action="store_true", help="forget previous choices and start from defaults")
    a = ap.parse_args()
    if a.reset and (C.ART / "best_config.json").exists():
        (C.ART / "best_config.json").unlink()
    for n in (ORDER if a.sweep == "all" else [a.sweep]):
        run_sweep(n)
