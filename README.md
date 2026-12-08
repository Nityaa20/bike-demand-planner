# 🚲 Bike-Share Demand Planner with Explainable Forecasts

Rolling 24-hour-ahead hourly rental forecasts for the last 28 days of the UCI Bike Sharing dataset,
a Streamlit planning tool, and a plain-language explanation layer that is computed from the selected model.

**Demo video:** _paste your Loom / YouTube (unlisted) link here_

## Run it (3 commands)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

All results are pre-computed in `artifacts/`, so the app starts immediately. To rebuild everything from scratch:

```bash
python run_all.py                  # forecasts, calibration, explanation validation, leakage tests (~3 min)
python run_all.py --with-tuning    # also re-run every tuning sweep first (~+5 min)
pytest -q tests                    # automated checks
```

Python 3.10+ . CPU only. Open-source libraries only (pandas, LightGBM, Prophet, Streamlit, Plotly).
Prophet needs `pip install prophet` to work; if it is missing the app still runs with the other two models.

## Results (last 28 days, 2012-12-04 → 2012-12-31, 672 hourly forecasts)

| Approach | MAE | RMSE | Run time (28 days) | Note |
|---|---|---|---|---|
| Same hour last week | 62.7 | 110.0 | <0.1 s | baseline (selectable) |
| Average of same hour, last 4 weeks | 67.6 | 117.5 | <0.1 s | stronger baseline, comparison only |
| Prophet + weather forecast + holidays | 61.0 | 90.1 | 13 s | classical model (selectable) |
| **LightGBM (selected)** | **38.1** | **60.7** | **1.3 s** | **−39% MAE, −45% RMSE vs baseline** |
| LightGBM, no weather | 46.3 | 77.6 | 1 s | ablation |
| LightGBM, weather = last observed hour | 48.4 | 77.1 | 1 s | ablation |
| LightGBM with *perfect* weather | 35.1 | 56.5 | 1 s | ❌ leaks; upper bound only |

Total forecasting time for all approaches is ~16 s (limit: 10 minutes).

## What the app shows (`app.py`)

* **Top control bar:** date picker (28 test days), model selector (Gradient boosting / same hour last week), quick examples (normal day, holiday, caution day, surprise day).
* **Tab 1 Forecast dashboard:** reliability banner; predicted/actual daily totals; MAE & RMSE (day and 28-day test period, with the baseline for comparison);
  24-hour predicted-vs-actual chart with an 80% band; top-3 peak-hour table; operator recommendation; day-level explanation; explanation for each of the 3 peak hours;
  reliability details; an "after the fact" box (clearly separated, never used by forecasts).
* **Tab 2 Model comparison & tuning:** every approach with validation/test error, run time and legitimacy; selection justification; all 8 tuning sweeps.
* **Tab 3 Explanation validation:** live what-if (change temperature / sky / holiday, the selected model is re-run), claimed-vs-measured table, 28-day validation summary, leakage test result.
* **Tab 4 How it works:** inputs available at forecast time, weather handling, explanation method, limitations.

## Leakage: what counts as "known at forecast time"

The forecast for day *D* is issued at **00:00 on D**. Allowed: rentals before that moment (lags ≥ 24 h, 4-week same-hour average, yesterday's total, 7-day mean),
the public-holiday calendar, and a **weather forecast** for *D*. Not allowed: anything observed on or after 00:00 of *D*, including the real weather of *D*.

* The dataset has only *observed* weather, so a **day-ahead forecast is simulated** (`bikeplan/data.py`): observed weather + per-day bias + hourly noise
  (≈1.8 °C temperature error, humidity/wind noise, 15%/day chance the sky category is one step off). The same noisy feed is used for training, so the model learns how far to trust it.
  With a real archive of past forecasts you would swap the feed; nothing else changes.
* Walk-forward: each retraining uses rows strictly before its origin (weekly retraining; 4 models in the test period).
* **Mechanical test** (`bikeplan/leakage.py`, `tests/`): all rentals and observed weather from 00:00 of the forecast day onwards are overwritten with random numbers; a fresh model is trained and the
  day is forecast and explained again. Forecasts and explanation text are bit-identical. A positive control (a model fed real weather) changes, so the test can detect leaks.
* Tuning and uncertainty calibration use only data before the test period (56-day validation window, 112-day calibration window).

## How explanations are made (faithful to the model)

1. Reference = a *typical comparable day*: median inputs of the previous four same weekdays.
2. Inputs are grouped into six operator-level factors (holiday/day type, temperature, rain-or-cloud, humidity & wind, recent days' demand, same weekday in recent weeks).
3. For every combination of factors, the **selected model is re-run** with those factors at today's values and the rest at typical values → exact Shapley values per factor
   (64 runs per hour). Effects sum exactly to *forecast − typical-day forecast*; day totals are the sum of the 24 hourly effects.
4. Factors the model does not respond to (found by really changing them) are reported as ignored, so the baseline ("repeats last week; blind to weather and holidays") and
   LightGBM get different explanations. Text contains no feature names (tested).
5. **Reliability**: holiday, next-to-holiday, Christmas–New Year, very wet / windy / extreme-temperature forecast, abnormal yesterday, abnormal same-day-last-week — all from forecast-time information
   and training-period counts. Bands are calibrated from pre-test errors per level. Honest result: 78% of test hours fall inside the nominal-80% LightGBM band.

Validation (`artifacts/explanation_validation.json`): for LightGBM, 281 cited effects ≥20 rentals were re-tested by switching the factor back to typical and by adding it alone to a typical day —
99.3% agree in sign, 100% lie between the two experiments; correlation between explained and actual deviation from a typical day is 0.90 (Prophet 0.66, baseline 0.35).

## Known limitations

* City-wide totals only — the app says *when* bikes are needed, not *which station*.
* Weather forecasts are simulated (see above). Late December appears once in history; 22 Dec (demand collapsed with no warning sign) is a failure the app marks "High confidence".
* LightGBM's early untuned configuration happened to score 31 MAE on the test period when first run as a smoke test; the final configuration was chosen strictly on validation (46.4 val MAE) and we did not switch to the better-looking test score.
* Explanations describe what the *model* does, which is not necessarily the real-world cause.

## Project layout

```
app.py                  Streamlit app
run_all.py              rebuilds artifacts (forecasts, calibration, validation, leakage test)
bikeplan/               data.py features.py models.py backtest.py tuning.py explain.py reliability.py service.py validation.py leakage.py
artifacts/              pre-computed results + trained models (models/)
tests/test_project.py   pytest checks
data/hour.csv           UCI Bike Sharing (hourly); DATASET_README.txt
WRITEUP.md              one-page method/limitations/validation write-up
DEMO_SCRIPT.md          shot list for the 3–5 minute video
```
