
# Write-up: Explainable Forecasts for the Bike-Share Demand Planner

## 1. Project Overview

The Bike-Share Demand Planner is an explainable hourly demand forecasting and decision-support application designed to help bike-share operators anticipate rental demand and plan bike availability for the following day.

The application goes beyond predicting the expected number of rentals. It also explains why demand is expected to increase or decrease, identifies the three busiest hours, compares different forecasting models, and provides reliability indicators to communicate prediction uncertainty.

The main objective is to make machine learning forecasts understandable and useful for operational decisions, even for users without a technical background. By combining demand prediction, model-based explanations, and planning recommendations, the application helps operators make more informed decisions about bike availability and demand peaks.

## 2. Explanation Method

The forecast is issued at **00:00 on the forecast day**. The explanation answers one question for the operator: *Why is this day expected to have higher or lower demand than a typical comparable day?*

### 2.1 Reference (Typical) Day

For the selected weekday, I build a typical day using the median input values of the previous four occurrences of the same weekday. For example, when forecasting a Wednesday, the reference is constructed using the previous four Wednesdays.

This provides a baseline for comparing the selected day's conditions with typical conditions and understanding the factors contributing to the predicted demand difference.

### 2.2 Six Operator-Level Factors

The model inputs are grouped into six factors that a non-technical operator can understand:

- **Holiday / type of day:** Working days, weekends, and public holidays.
- **Temperature:** Temperature conditions compared with the typical day.
- **Rain, snow, or cloud:** Weather conditions that may influence rental activity.
- **Humidity and wind:** Atmospheric conditions.
- **Recent demand:** How busy the previous few days were.
- **Same weekday in recent weeks:** Historical rental patterns for the corresponding weekday.

Grouping related model inputs makes the explanations easier to understand without exposing technical feature names.

### 2.3 Exact Shapley Values

The explanation system uses **exact Shapley values** to calculate the contribution of each factor to the difference between the selected-day forecast and the typical-day forecast.

There are six factors, and each factor can take either its selected-day value or its typical-day value. This produces:

\[
2^6 = 64
\]

possible combinations.

The application re-runs the **selected forecasting model itself** on all 64 combinations. It then calculates how much each factor contributes by examining the change in prediction when that factor is introduced across all possible combinations of the other factors.

In simple terms, this answers:

*When this factor changes from its typical value to its selected-day value, how much does it contribute to the predicted demand difference, considering the other factors as well?*

The Shapley contributions add up to the difference between the selected-day forecast and the typical-day forecast. The measured numerical additivity error is approximately \(1 \times 10^{-13}\) rentals, which is negligible floating-point error.

### 2.4 Plain-Language Explanations

Each calculated contribution is converted into a sentence describing the factor, its difference from typical conditions, and its estimated impact on rental demand.

For example:

> Forecast temperature is 11°C, which is 3°C colder than recent Wednesdays. This contributes to a reduction of approximately 400 rentals.

The same method is used to explain each of the **top three predicted peak hours**, using the corresponding hourly forecast. This helps operators understand not only when demand is expected to peak, but also which factors contribute to the predicted demand.

### 2.5 Explanations That Follow Model Selection

The explanation is generated using the model currently selected in the application. Therefore, changing the model also changes the explanation.

For example, on 12 December, the Gradient Boosting explanation identifies temperature and recent demand as contributing factors, while the same-hour-last-week baseline identifies only the previous same-weekday demand pattern.

Factors that a model does not use are reported as ignored rather than being presented as reasons for its prediction. This ensures that the explanations remain consistent with the selected model.

### 2.6 Reliability and Prediction Uncertainty

The application provides a reliability indicator with three levels: **High, Medium, and Low**.

The reliability level considers conditions such as:

- Public holidays and the Christmas–New Year period.
- Extreme or heavy weather.
- Unusual rental demand on the previous day.
- Unusual demand on the same weekday in the previous week.

The reasons for the reliability level are displayed in plain language. Prediction ranges are also calibrated separately for each reliability level using errors from before the test period.

This helps operators understand the uncertainty associated with a prediction instead of treating every forecast as equally dependable.

### 2.7 Data Leakage Prevention

The forecast is generated at 00:00 using only information intended to be available at that time:

- Historical rental counts.
- Calendar and public-holiday information.
- Day-ahead weather forecast inputs.

The dataset contains observed weather rather than archived day-ahead weather forecasts. Therefore, the project uses a simulated day-ahead weather feed created by adding per-day bias and hourly noise to observed weather. The model is trained using the same simulated feed.

Future rental counts and observed weather from the forecast day are not intended to be used as prediction inputs. The leakage test replaces these future values with random values and checks whether the forecasts and explanations remain unchanged.

Internal feature names such as `lag_168` are also excluded from operator-facing explanations and are automatically checked.

## 3. Validation

The forecasting system was evaluated on the final 28 days of the UCI Bike Sharing Dataset, covering 672 hourly forecasts.

### 3.1 Forecasting Model Comparison

Three forecasting approaches were compared: Gradient Boosting, Prophet, and the same-hour-last-week baseline.

| Model | Validation MAE | Test MAE | Test RMSE | MAE Change vs Baseline | RMSE Change vs Baseline | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting (Selected)** | 46.4 | **38.1** | **60.7** | **-39%** | **-45%** | **1.3 s** |
| Prophet | 58.7 | 61.0 | 90.1 | -3% | -18% | 10.8 s |
| Same-hour-last-week (Baseline) | 83.1 | 62.7 | 110.0 | Reference | Reference | <0.1 s |

The Gradient Boosting model was selected because it achieved the lowest validation and test errors among the compared models while maintaining a short runtime.

Compared with the same-hour-last-week baseline, it achieved:

- **39% lower MAE.**
- **45% lower RMSE.**

Prophet also improved upon the baseline, but its prediction errors and runtime were higher than those of the selected Gradient Boosting model.

### 3.2 Explanation Validation

The explanation system was tested by changing the factors mentioned in the explanations and comparing their claimed contributions with the changes measured by re-running the model.

Two intervention experiments were performed:

1. **Switch back to typical:** The selected-day value of a factor is changed back to its typical-day value while the other factors remain unchanged.
2. **Add alone:** A factor is changed from its typical value to its selected-day value while the other factors remain at their typical values.

The results are:

| Validation Check | Gradient Boosting | Same-hour-last-week |
|---|---:|---:|
| Claims tested (effect ≥ 20 rentals) | 281 | 86 |
| Claimed sign matches measured sign (switch back to typical) | 99% | 100% |
| Claimed sign matches measured sign (add alone) | 99% | 100% |
| Claimed contribution lies between the two experiments | 100% | 100% |
| Median gap to switch-back measurement | 18% | 0% |
| Largest additivity error (rentals) | 1.1 × 10⁻¹³ | 1.7 × 10⁻¹³ |
| Internal feature names in explanations | 0 | 0 |
| Correlation: explained gap vs actual gap | 0.90 | 0.35 |

The results indicate that the explanations closely represent the behaviour of the selected model. For Gradient Boosting, 99% of the tested claims matched the measured direction in both intervention experiments, and all tested claimed contributions fell between the two intervention measurements.

The baseline also achieved 100% directional agreement. However, it uses a more limited set of information and does not use weather or holiday factors.

### 3.3 Verifying Ignored Factors

The application also checks whether factors reported as ignored genuinely have no influence on a model's predictions.

This is tested by randomising the corresponding inputs and measuring the maximum change in the forecast.

- **Gradient Boosting:** No factors are ignored.
- **Same-hour-last-week baseline:** Holiday / type of day, temperature, rain/snow/cloud, humidity/wind, and recent-demand inputs produce a forecast change of 0.0 when randomised.

This check helps ensure that the explanation does not attribute a prediction to information that the selected model does not use.

### 3.4 Data Leakage Testing

To check whether future information affects the forecasting pipeline, future rental counts and observed weather are replaced with random values.

The results were:

- All **9 out of 9 checks** produced identical forecasts and explanations.
- The positive control changed as expected, with a maximum difference of approximately 110 rentals.

The positive control demonstrates that the test can detect a change when a deliberately leakage-sensitive condition is introduced.

### 3.5 Prediction Interval Coverage

The nominal 80% prediction interval covered **77.8% of actual hourly observations** during the test period.

This is slightly below the intended coverage, indicating that the prediction ranges provide useful uncertainty information but are not perfectly calibrated.

### 3.6 Explanation Agreement with Actual Demand

It is important to distinguish between explaining the model's prediction and correctly predicting actual demand.

For Gradient Boosting, the explained gaps matched the direction of the actual demand gaps on **82% of test days**.

The correlation between explained and actual demand deviations was **0.90** for Gradient Boosting and **0.35** for the same-hour-last-week baseline.

These results measure different aspects of the system. The intervention experiments evaluate how faithfully explanations represent model behaviour, while the 82% result measures directional agreement with actual demand.

The application's **Test the Model** tab makes this validation interactive. Operators can change a cited factor using a slider and compare the explanation's claimed impact with the impact measured by re-running the model.

## 4. Limitations

- **Explains the model, not the world.** Shapley values describe how the model uses its inputs; they do not prove cause and effect. Correlated factors, such as temperature and season, may share explanatory credit.
- **Typical-day dependency.** The typical-day reference depends on the previous four occurrences of the same weekday. A few unusual weeks may therefore influence what is considered normal.
- **Simulated weather forecast.** Archived day-ahead weather forecasts were not available in the dataset. The simulated weather feed may differ from real operational weather forecasts, so live forecasting accuracy may be lower.
- **City-wide predictions only.** The dataset contains city-wide rental counts rather than station-level counts. The application can identify when demand peaks, but not which individual stations need additional bikes.
- **Rare and unexpected demand patterns.** Late December appears only once in the available training history. On 25 December, the model predicted 2,424 rentals against 1,013 actual rentals and assigned Low reliability. On **22 December**, actual demand was 1,749 against 2,881 predicted rentals, but the application still assigned High reliability. This shows that reliability indicators cannot identify every unexpected demand change.
- **Limited evaluation period.** Only one 28-day winter period was evaluated. Performance across other seasons and cities remains unverified.
- **Explanation agreement with reality.** Although explanations closely represent the model's behaviour, explained gaps matched the direction of actual demand gaps on 82% of test days for Gradient Boosting.

## 5. Conclusion

The Bike-Share Demand Planner combines hourly demand forecasting, explainable machine learning, and operational planning support in a single application.

The selected Gradient Boosting model achieved a test MAE of 38.1 and RMSE of 60.7, reducing errors by 39% and 45%, respectively, compared with the same-hour-last-week baseline. Exact Shapley values provide measurable explanations of how different factors contribute to predicted demand, while intervention experiments help verify that these explanations reflect the selected model's behaviour.

The application also includes model comparison, reliability indicators, prediction ranges, and data leakage checks to support more informed operational decisions.

Although limitations remain, particularly with simulated weather forecasts, rare demand events, and the absence of station-level predictions, the project demonstrates how machine learning forecasts can be made more transparent, understandable, and useful for real-world bike-share demand planning.
