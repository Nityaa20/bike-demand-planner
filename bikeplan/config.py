"""Central configuration. Everything that defines the experiment lives here."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "hour.csv"
ART = ROOT / "artifacts"
MODELS_DIR = ART / "models"

SEED = 42
TEST_DAYS = 28          # last 28 days of the dataset are the held-out test period
VAL_DAYS = 56           # tuning/validation window: the 56 days *before* the test period
CAL_DAYS = 112          # window used to calibrate uncertainty bands (also before the test period)

# Forecast issue time: the forecast for day D is produced at 00:00 on D.
# Allowed inputs: everything observed strictly before 00:00 on D, the public-holiday
# calendar, and a WEATHER FORECAST for day D (never the weather that actually happened).

# Noise used to turn observed weather into a realistic "day-ahead weather forecast".
# (The dataset has no archived forecasts, so we simulate them. See README.)
FEED_NOISE = dict(
    temp_day_sd_c=1.5, temp_hr_sd_c=1.0,      # degrees C
    hum_day_sd=0.07, hum_hr_sd=0.03,          # normalised humidity
    wind_day_sd=0.04, wind_hr_sd=0.03,        # normalised wind speed
    sky_day_flip_p=0.15, sky_hr_flip_p=0.05,  # chance the sky category is forecast one step off
)

# Unit conversions (dataset stores normalised values)
TEMP_MAX_C = 41.0
ATEMP_MAX_C = 50.0
HUM_MAX = 100.0
WIND_MAX = 67.0

DEFAULT_LGB = dict(
    feature_set="lags_level",
    weather_mode="forecast",
    window_days=None,            # None = use all history before the forecast origin
    num_leaves=31,
    n_estimators=400,
    learning_rate=0.05,
    min_child_samples=20,
    transform="log1p",
    retrain_every=7,
)

DEFAULT_PROPHET = dict(
    changepoint_prior_scale=0.05,
    seasonality_mode="multiplicative",
    fourier_work=8,
    fourier_off=8,
    window_days=365,
    retrain_every=7,
)


def load_best() -> dict:
    """Configuration chosen by tuning (falls back to defaults if tuning has not run)."""
    p = ART / "best_config.json"
    out = {"lgb": dict(DEFAULT_LGB), "prophet": dict(DEFAULT_PROPHET)}
    if p.exists():
        saved = json.loads(p.read_text())
        for k in out:
            out[k].update(saved.get(k, {}))
    return out
