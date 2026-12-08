# Explanation method, limitations and validation (one page)

**Goal.** Tell a non-technical operator *why* the selected model forecasts what it does, in numbers they can act on, and when not to trust it.

**Method.** For a forecast day, we build a *typical comparable day*: for each hour, the median input values of the previous four same weekdays (all before the forecast time).
Model inputs are grouped into six operator-level factors: holiday/day type, temperature, rain-or-cloud, humidity & wind, how busy the last days were, and the same weekday in earlier weeks.
For each hour we re-run the selected model for all 64 combinations in which each factor takes either today's value or the typical value, and compute exact Shapley values per factor.
The result splits (forecast − typical-day forecast) into one number per factor with no remainder; day-level effects are the sums over 24 hours, and each top-3 peak hour uses its own hourly effects
plus the typical weekday rhythm (e.g. "evening commute, ~350 above an average hour"). Because the model itself is called, switching model changes the explanation: LightGBM uses all six factors;
the baseline uses only last week and says it cannot see holidays, weather or recent days; Prophet uses weather and holidays but not recent demand. Sentences are templated from these numbers and
from forecast-time facts only (forecast weather, past rentals), with no internal feature names.

**Honest uncertainty.** A day is flagged when its forecast-time inputs are rare in history: holiday (20 weekdays in history), next to a holiday, Christmas–New Year, mostly-wet / heavy-rain / very windy /
extreme-temperature forecast, an abnormal previous day, or an abnormal same-day-last-week. Flags that hit a factor the model ignores escalate (the baseline on Christmas Day). Levels High/Medium/Low drive a banner,
a plain-language reason, a wider calibrated 80% band (from errors in the 112 days before the test period) and a cautious recommendation. On test days LightGBM MAE is 34 on confident days vs 46 on low-confidence days.

**Validation.** (1) Additivity: error 0. (2) Interventions: for 281 LightGBM claims ≥20 rentals, re-running the model with the factor switched back to typical, or added alone to a typical day, agrees in sign 99.3%
and brackets the claimed size 100%. (3) Ignored factors: randomising them changes the baseline/Prophet forecast by exactly 0. (4) Language check: zero internal terms. (5) Reality: explained deviation correlates
0.90 with actual deviation from the typical day (LightGBM). (6) Leakage: destroying all rentals and observed weather from 00:00 of the forecast day leaves forecasts and explanation text identical; a positive control proves the test detects leaks.
The app repeats (2) live on the selected day and offers a what-if on temperature, sky and holiday.

**Limitations.** Explanations describe model behaviour, not real-world causation. Shapley effects of correlated inputs (temperature vs season, wind vs humidity) are shared by construction. The reference day is defined by four weeks of
history, so unusual recent weeks shift "typical". Weather forecasts are simulated from observed weather. Late December is seen once in training; 22 Dec shows a failure with no warning sign. Data are city-wide, so no station-level advice.
