# 🚲 Bike-Share Demand Planner with Explainable Forecasts

A machine learning-powered bike-share demand forecasting and planning application that predicts hourly bike rentals for the next 24 hours, explains why demand is expected to change, and helps operators make informed decisions about bike availability.

The project uses rolling 24-hour-ahead forecasts on the final 28 days of the UCI Bike Sharing dataset. It combines model comparison, feature-based forecasting, explainability, uncertainty assessment, and an interactive Streamlit dashboard.

## 🔗 Project Links

- **Live Application:** https://bike-demand-planner.streamlit.app/
- **GitHub Repository:** https://github.com/Nityaa20/bike-demand-planner
- **Demo Video (3–5 minutes):** https://drive.google.com/file/d/1NOLE05SLdpT0X_X8UR0Ffz8cX9_GF4Aw/view?usp=sharing

## ✨ Key Features

### 1. Today's Briefing
- Select a date from the 28-day test period.
- Switch between the selected LightGBM model and the same-hour-last-week baseline.
- View predicted and actual daily rental totals.
- View MAE and RMSE for the selected model over the complete test period.
- Visualize predicted versus actual hourly rentals across 24 hours.
- View the calibrated 80% prediction range.
- Identify the top three peak-demand hours.
- Get shift-wise demand summaries for Night, Morning, Midday, and Evening.
- Receive operator recommendations for demand management.
- Use the capacity check to identify hours when expected demand may exceed available bikes.

### 2. Why This Forecast
- Understand why the forecast is higher or lower than a typical comparable day.
- Explore quantified contributions from calendar, weather, and historical-demand factors.
- View a waterfall chart of the factors contributing to the forecast.
- Compare the selected day with the previous four comparable weekdays.
- Read separate explanations for the top three peak-demand hours.
- Explanations are generated from the selected model's behaviour rather than generic fixed rules.

### 3. Compare Models
Three comparison sections are provided:

- **Model validation:** Compare validation and test performance, runtime, and the reasoning behind the selected model.
- **Showdown:** Select a test date and compare the hourly predictions of LightGBM, Prophet, and the baseline.
- **Tuning:** Explore eight experiment categories covering feature selection, weather inputs, training history, model complexity, number of trees, target transformation, retraining frequency, and Prophet settings.

### 4. Compare Days
- Select two different dates for comparison.
- Compare their hourly demand patterns and actual rentals.
- Review predicted totals, peak hours, and reliability.
- Understand how demand changes between normal and unusual days.

### 5. Test the Model
- Perform interactive what-if experiments by changing temperature, sky conditions, humidity, wind, holiday status, day type, and recent-demand inputs.
- Re-run the selected model with modified inputs.
- Compare the original and modified forecasts.
- Check whether the explanation's claimed contribution agrees with the measured change.
- Review offline explanation-validation and leakage-test results.

## 📊 Model Comparison Results

The final 28 days of the dataset (4 December 2012 – 31 December 2012) were held out for testing, giving 672 hourly forecasts.

| Approach | Test MAE | Test RMSE | Runtime |
|---|---:|---:|---:|
| Same hour last week (Baseline) | 62.70 | 110.02 | 0.05 s |
| Average of same hour, last 4 weeks | 67.62 | 117.46 | 0.04 s |
| Prophet with weather forecast and holidays | 61.03 | 90.11 | 10.81 s |
| **LightGBM (Selected)** | **38.05** | **60.73** | **1.31 s** |

LightGBM was selected because it achieved the lowest test MAE and RMSE among the legitimate approaches while remaining computationally efficient.

Compared with the same-hour-last-week baseline:
- MAE improved by approximately **39.3%**.
- RMSE improved by approximately **44.8%**.
- All 28 days were forecast in approximately **1.31 seconds**.

The application’s main model selector provides LightGBM and the same-hour-last-week baseline. Prophet and the other approaches are included in the model-comparison view.

### Additional Experiments

The project also evaluates:
- LightGBM without weather inputs.
- LightGBM using the last observed weather instead of simulated forecast weather.
- LightGBM with perfect observed weather as an upper-bound experiment only. This version uses information unavailable at forecast time and is therefore excluded from legitimate model selection.

## 🔍 Explainability Method

The application uses a model-based explanation method built around a typical comparable day.

1. A typical reference day is constructed using median input values from the previous four same weekdays.
2. Model inputs are grouped into six operator-level factors:
   - Holiday and day type
   - Temperature
   - Rain or cloud conditions
   - Humidity and wind
   - Recent rental demand
   - Same-weekday demand in previous weeks
3. The selected model is re-run for all 64 combinations of these six factors, using either the selected day's values or the typical reference values.
4. Exact Shapley values are calculated for each factor.
5. The contributions explain the difference between the forecast and the typical comparable-day forecast.

The explanation updates when the selected model changes. Factors that a model does not use are identified rather than being presented as reasons for its prediction.

## ✅ Explanation Validation

The explanation method was tested using model interventions and consistency checks.

For the selected LightGBM model:
- 281 explanation claims with effects of at least 20 rentals were tested.
- **99.3% directional agreement** was observed when factors were changed back to typical values and when they were added individually to a typical day.
- **100%** of the tested claims fell between the two intervention measurements.
- Correlation between explained deviation and actual deviation from a typical day was **0.90**.
- Maximum numerical additivity error was approximately **1.14 × 10⁻¹³ rentals**.
- No internal feature names were found in the operator-facing explanation text.

These figures measure explanation consistency, not forecasting accuracy.

## ⚠️ Reliability and Uncertainty

The application identifies unusual forecast-time conditions such as:
- Public holidays and days near holidays.
- Christmas–New Year periods.
- Heavy rain, mostly wet conditions, or strong winds.
- Extreme temperatures.
- Unusual rental demand on the previous day or the same weekday last week.

The application assigns High, Medium, or Low reliability and provides reasons for the assessment. It also uses calibrated prediction ranges based on historical forecast errors before the test period.

The nominal 80% LightGBM prediction band contained approximately **77.8% of actual test hours**.

## 🛡️ Leakage Prevention

The forecast is assumed to be issued at **00:00 on the forecast day**.

The model uses information that would be available at that time:
- Historical rental counts before the forecast day.
- Calendar and public-holiday information.
- A simulated day-ahead weather forecast.

The UCI dataset contains observed weather rather than archived day-ahead forecasts. Therefore, the project simulates forecast weather using observed weather with per-day bias and hourly noise. The model is trained using the same simulated weather feed.

The project avoids using:
- Actual rental counts from the forecast day onwards.
- Actual observed weather from the forecast day onwards.

Walk-forward retraining uses only rows strictly before each forecast origin. Tuning and uncertainty calibration are also performed using data before the final test period.

### Leakage Tests

A mechanical leakage test replaces future rental counts and observed weather with random values, then regenerates forecasts and explanations.

Across nine checks covering three dates and three models:
- Forecasts remained identical.
- Explanation text remained identical.
- A positive control changed, demonstrating that the test could detect leakage.

## ⚠️ Known Limitations

- The dataset provides city-wide rental totals, not station-level demand. The application therefore predicts when demand is expected, not which individual station needs bikes.
- Weather forecasts are simulated because historical archived weather forecasts are unavailable in the dataset.
- Explanations describe the model's behaviour and should not be interpreted as proof of real-world causation.
- Contributions from correlated factors, such as temperature and season, may be shared between those factors.
- The reference day depends on the previous four same weekdays, so unusual recent weeks can affect what is considered typical.
- Late December appears only once in the historical data. On 22 December 2012, demand collapsed unexpectedly without a warning signal, and the application marked the day as high confidence.

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** LightGBM, Scikit-learn
- **Time-Series Comparison:** Prophet
- **Web Application:** Streamlit
- **Visualizations:** Plotly
- **Testing:** Pytest

## 📁 Project Structure

```text
bike_demand_planner/
│
├── app.py
├── run_all.py
├── requirements.txt
├── README.md
├── WRITEUP.md
├── DEMO_SCRIPT.md
│
├── bikeplan/
│   ├── data.py
│   ├── features.py
│   ├── models.py
│   ├── backtest.py
│   ├── tuning.py
│   ├── explain.py
│   ├── reliability.py
│   ├── service.py
│   ├── validation.py
│   └── leakage.py
│
├── artifacts/
│   ├── model_comparison.csv
│   ├── meta.json
│   ├── models/
│   └── other generated results
│
├── data/
│   └── hour.csv
│
└── tests/
    └── test_project.py
```

## 🚀 Run Locally

### Prerequisites
- Python 3.10 or later
- pip
- CPU (GPU is not required)

### 1. Clone the repository

```bash
git clone https://github.com/Nityaa20/bike-demand-planner.git
cd bike-demand-planner
```

### 2. Create and activate a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

### Rebuild Results and Run Tests

The pre-computed results in `artifacts/` allow the application to start without rebuilding the forecasts.

To regenerate forecasts, calibration, explanation validation, and leakage-test results:

```bash
python run_all.py
```

To additionally run all tuning sweeps:

```bash
python run_all.py --with-tuning
```

To run automated tests:

```bash
pytest -q tests  (or)  python -m pytest -q tests
```

The complete forecasting pipeline runs on CPU and takes approximately a few minutes to rebuild, depending on the environment and whether tuning is included.

## 📚 Dataset

**UCI Bike Sharing Dataset**

The project uses the hourly bike-sharing dataset containing rental counts and associated calendar and weather information for 2011–2012.

Dataset source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

---

**Additional project document:** `WRITEUP.md` contains the one-page explanation-method, limitations, and validation write-up.

**Demo recording:** See the video link at the top of this README.
