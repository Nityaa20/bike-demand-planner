"""One command to rebuild every artifact the app shows.

    python run_all.py                 # forecasts, calibration, validation, leakage checks (uses tuned config)
    python run_all.py --with-tuning   # also re-run all tuning sweeps first (~5 minutes)
    python run_all.py --skip-checks   # skip the slower explanation/leakage validation

Nothing in the test period (last 28 days) is used for training, tuning or calibration."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from bikeplan import config as C
from bikeplan import data as D
from bikeplan import tuning
from bikeplan.backtest import mae, rmse, rolling_forecast
from bikeplan.features import build_feature_table
from bikeplan.leakage import run_leakage_checks
from bikeplan.models import build_model
from bikeplan.reliability import ReliabilityAssessor, calibrate_bands
from bikeplan.service import MODEL_INFO, PlannerService
from bikeplan.validation import validate_explanations

SPECS = [  # key, display name, weather mode, role, legitimate?
    ("baseline", "Same hour last week", "forecast", "Baseline", True),
    ("baseline4", "Average of same hour, last 4 weeks", "forecast", "Stronger baseline", True),
    ("prophet", "Prophet + weather forecast + holidays", "forecast", "Classical time-series model", True),
    ("lgbm", "Gradient boosting model (calendar + lags + weather forecast)", "forecast", "SELECTED", True),
    ("lgbm_none", "Gradient boosting model without any weather", "none", "Ablation", True),
    ("lgbm_persist", "Gradient boosting model, weather = last observed hour", "persistence", "Ablation", True),
    ("lgbm_oracle", "Gradient boosting model with PERFECT weather (not possible in practice)", "oracle", "Upper bound only — leaks", False),
]


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-tuning", action="store_true")
    ap.add_argument("--skip-checks", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    C.ART.mkdir(exist_ok=True)
    C.MODELS_DIR.mkdir(exist_ok=True)

    if args.with_tuning:
        (C.ART / "best_config.json").unlink(missing_ok=True)
        for n in tuning.ORDER:
            tuning.run_sweep(n)

    cfg = C.load_best()
    grid = D.load_grid()
    feed = D.simulate_forecast_feed(grid)
    test_start, last_day = D.split_dates(grid)
    test_days = pd.date_range(test_start, last_day)
    val_days = pd.date_range(test_start - pd.Timedelta(days=C.VAL_DAYS), test_start - pd.Timedelta(days=1))
    cal_days = pd.date_range(test_start - pd.Timedelta(days=C.CAL_DAYS), test_start - pd.Timedelta(days=1))
    log(f"Test period {test_days[0].date()} .. {test_days[-1].date()} ({len(test_days)} days). Config: {cfg['lgb']}")

    tables = {m: build_feature_table(grid, feed, m) for m in ("forecast", "none", "persistence", "oracle")}

    def run(key, F, days, keep=False):
        base_key = "lgbm" if key.startswith("lgbm") else key
        retrain = {"lgbm": cfg["lgb"]["retrain_every"], "prophet": cfg["prophet"]["retrain_every"]}.get(base_key, 1)
        window = cfg["lgb"]["window_days"] if base_key == "lgbm" else None
        fcfg = cfg
        if key == "lgbm_none":
            fcfg = {**cfg, "lgb": {**cfg["lgb"], "weather_mode": "none"}}
        return rolling_forecast(F, days, lambda: build_model(base_key, fcfg), retrain, window, keep_models=keep)

    # ---------------------------------------------------------------- test + validation forecasts
    fc, rows, kept = {}, [], {}
    for key, name, mode, role, legit in SPECS:
        F = tables[mode]
        val_out, _, _ = run(key, F[F.index < test_start], val_days)
        out, secs, models = run(key, F, test_days, keep=key in MODEL_INFO)
        fc[key] = out
        kept[key] = models
        rows.append(dict(key=key, name=name, role=role, legitimate=legit, val_MAE=mae(val_out.y, val_out.yhat),
                         val_RMSE=rmse(val_out.y, val_out.yhat), test_MAE=mae(out.y, out.yhat),
                         test_RMSE=rmse(out.y, out.yhat), runtime_s=secs))
        log(f"{key:13s} val MAE {rows[-1]['val_MAE']:.1f} | TEST MAE {rows[-1]['test_MAE']:.1f} RMSE {rows[-1]['test_RMSE']:.1f} | {secs:.1f}s")

    # ---------------------------------------------------------------- persist models used by the app
    for key in MODEL_INFO:
        for origin, m in kept[key].items():
            ext = MODEL_INFO[key]["ext"]
            if ext:
                m.save(C.MODELS_DIR / f"{key}_{origin:%Y-%m-%d}.{ext}")
    meta = dict(test_start=str(test_start.date()), last_day=str(last_day.date()), selected="lgbm", baseline="baseline",
                retrain_every={"lgbm": cfg["lgb"]["retrain_every"], "prophet": cfg["prophet"]["retrain_every"]},
                config=cfg, forecast_issue_time="00:00 on the forecast day")
    (C.ART / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    # ---------------------------------------------------------------- uncertainty calibration (pre-test only)
    S = PlannerService()           # loads saved models; no calibration yet
    calib, test_levels = {}, {}
    for key in MODEL_INFO:
        cal_out, _, _ = run(key, tables["forecast"][tables["forecast"].index < test_start], cal_days)
        first = test_days[0]
        model0 = S.model_for(key, first)
        used = S.E.used_groups(model0, S.E.day_rows(first).drop(columns="y"))

        def level_of(day, used=used, key=key):
            X = S.E.day_rows(day).drop(columns="y")
            ctx = S.E._context(day, X, X)
            return S.R.assess(day, X, used, ctx, model_is_pattern_copy=(key == "baseline"))["level"]

        lv_cal = {d: level_of(d) for d in cal_days}
        calib[key] = calibrate_bands(cal_out, lv_cal)
        test_levels[key] = {d: level_of(d) for d in test_days}
        log(f"calibrated bands [{key}]: " + ", ".join(f"{L}: n={v['n']}{'*' if v['widened'] else ''}" for L, v in calib[key].items()))
    (C.ART / "calibration.json").write_text(json.dumps(calib, indent=2))
    S.calib = calib

    # ---------------------------------------------------------------- forecast table for the app
    from bikeplan.reliability import band
    out = pd.DataFrame({"y": fc["baseline"]["y"]})
    for key, o in fc.items():
        out[f"yhat_{key}"] = o["yhat"]
    for key in MODEL_INFO:
        lv = pd.Series([test_levels[key][d] for d in out.index.normalize()], index=out.index)
        out[f"level_{key}"] = lv
        lo, hi = np.zeros(len(out)), np.zeros(len(out))
        for L in ("High", "Medium", "Low"):
            mk = (lv == L).to_numpy()
            if mk.any():
                lo[mk], hi[mk] = band(out.loc[mk, f"yhat_{key}"], calib[key][L])
        out[f"lo_{key}"], out[f"hi_{key}"] = lo, hi
    out.to_csv(C.ART / "forecasts_test.csv")

    # ---------------------------------------------------------------- comparison metrics
    base_mae = [r for r in rows if r["key"] == "baseline"][0]["test_MAE"]
    base_rmse = [r for r in rows if r["key"] == "baseline"][0]["test_RMSE"]
    low_days = {k: {d for d, L in test_levels[k].items() if L == "Low"} for k in MODEL_INFO}
    for r in rows:
        r["MAE_vs_baseline_pct"] = 100 * (r["test_MAE"] / base_mae - 1)
        r["RMSE_vs_baseline_pct"] = 100 * (r["test_RMSE"] / base_rmse - 1)
        k = r["key"]
        if k in MODEL_INFO:
            mk = out.index.normalize().isin(list(low_days[k]))
            r["MAE_confident_days"] = mae(out.y[~mk], out[f"yhat_{k}"][~mk])
            r["MAE_low_confidence_days"] = mae(out.y[mk], out[f"yhat_{k}"][mk]) if mk.any() else None
            r["n_low_confidence_days"] = int(len(low_days[k]))
            inside = ((out.y >= out[f"lo_{k}"]) & (out.y <= out[f"hi_{k}"]))
            r["band_coverage_80pct_target"] = float(inside.mean())
    pd.DataFrame(rows).to_csv(C.ART / "model_comparison.csv", index=False)
    log(f"forecasting+calibration done in {time.time() - t_start:.0f}s")

    # ---------------------------------------------------------------- explanation validation + leakage
    if not args.skip_checks:
        t0 = time.time()
        val, claims = validate_explanations(S)
        claims.to_csv(C.ART / "explanation_claims.csv", index=False)
        sample = [test_days[3], test_days[14], test_days[21]]            # normal, normal, holiday week
        leak = run_leakage_checks(grid, feed, cfg, sample)
        val["leakage"] = {k: v for k, v in leak.items() if k != "details"}
        (C.ART / "leakage_details.json").write_text(json.dumps(leak["details"], indent=2))
        (C.ART / "explanation_validation.json").write_text(json.dumps(val, indent=2))
        log(f"validation done in {time.time() - t0:.0f}s; leakage test passed={leak['passed']} "
            f"(positive control detects leaks: {leak['positive_control_detects_leak']})")

    forecast_secs = sum(r["runtime_s"] for r in rows)
    log(f"Total forecast time for all {len(rows)} approaches over 28 days: {forecast_secs:.0f}s (limit 600s). "
        f"Selected model alone: {[r for r in rows if r['key']=='lgbm'][0]['runtime_s']:.1f}s. Full pipeline: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
