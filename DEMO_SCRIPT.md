# Demo video shot list (3–5 min). Record the running app, browser zoom ~110%.

| Time | Do | Say |
|---|---|---|
| 0:00 | Open app, LightGBM, Wed 12 Dec (normal) | "Forecasts bikes rented each hour of tomorrow, explains why, warns when unreliable." |
| 0:20 | Point at metrics + chart | Predicted vs actual, blue band = likely range; test MAE 38 vs baseline 63. |
| 0:50 | Top-3 table, then the three peak explanations | Read one reason aloud: "colder than usual removes ~X rentals; yesterday busier adds ~Y". |
| 1:30 | Recommendation box | "Rebalance by 6 AM for the 8 AM rush; truck window is the midday lull." |
| 1:50 | Switch to **Baseline** | Forecast, error and explanation change: "just repeats last week, blind to weather/holidays". |
| 2:20 | Quick example: **Public holiday (25 Dec)**, LightGBM then baseline | Red banner, reasons; baseline says it doesn't know holidays. Also mention Sat 22 Dec = confident-but-wrong failure. |
| 3:00 | Tab 2 Comparison | Table, tuning expanders; "LightGBM: best MAE/RMSE, 1.3 s, simple, explainable". |
| 3:35 | Tab 3 Validation | Move temperature slider / sky; forecast moves as text claims; baseline doesn't move. Show 28-day table + leakage result. |
| 4:20 | Tab 4 (30 s leakage statement) | "Known at 00:00: past rentals, holiday calendar, weather *forecast* (simulated from observed weather + realistic error). Never the day's real rentals or weather. Destroying future data changes nothing." |
