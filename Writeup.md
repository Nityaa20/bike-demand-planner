
# Technical Write-up: Explainable Forecasts for the Bike-Share Demand Planner

## 1. Project Overview

The Bike-Share Demand Planner is an hourly demand forecasting and decision-support application designed to help bike-share operators plan bike availability in advance.

The objective is not only to predict how many rentals will occur during each hour of the following day, but also to explain why the predicted demand is higher or lower than usual. This is important because operational staff need understandable reasons before making decisions such as reallocating bikes or preparing for peak-demand periods.

The application combines three main components:

1. **Demand forecasting:** Predicts hourly rental demand for the selected day.
2. **Explainability:** Identifies the factors contributing to the predicted demand and explains their estimated impact in plain language.
3. **Operational planning:** Highlights the three busiest hours, provides demand summaries, and suggests actions based on the forecast.

## 2. Forecasting and Explanation Methodology

### 2.1 Forecasting at a Realistic Prediction Time

The system assumes that the forecast is generated at **00:00 on the day being predicted**. This establishes a clear boundary between information available when making the forecast and information that becomes available later.

The forecasting process uses:

- Historical rental counts available before the forecast day.
- Calendar information, including weekdays, weekends, and public holidays.
- Day-ahead weather forecast inputs.

Rental counts and observed weather from the forecast day are not used as prediction inputs.

The dataset provides observed weather rather than archived weather forecasts. To represent the information that would be available operationally, the project creates a simulated day-ahead weather feed by adding per-day bias and hourly noise to observed weather. The forecasting model is trained using this same simulated feed.

### 2.2 Establishing a Typical-Day Reference

A prediction becomes more understandable when it is compared with a meaningful reference.

For each selected date, the application constructs a typical-day reference using the previous four occurrences of the same weekday. The median input values of these four days are used to represent typical conditions.

For example, when forecasting a Wednesday, the application uses the previous four Wednesdays to establish the reference.

The selected model is evaluated twice conceptually:

- **Actual forecast scenario:** Uses the selected day's available input values.
- **Typical-day scenario:** Uses the reference inputs representing a normal day of that weekday.

The difference between these two predictions represents the demand variation that the explanation layer needs to describe.

This comparison helps answer:

*What makes the selected day different from a typical day, and how does each difference contribute to the predicted demand?*

### 2.3 Grouping Model Inputs into Understandable Factors

The model uses several input features, but displaying every technical feature separately would make the explanation difficult for an operator to understand.

Therefore, the inputs are organised into six operator-level factors:

| Factor | What it represents |
|---|---|
| Holiday / type of day | Working day, weekend, or public holiday conditions |
| Temperature | Temperature conditions compared with the typical day |
| Rain, snow, or cloud | Weather conditions that may influence rental activity |
| Humidity and wind | Atmospheric conditions |
| Recent demand | Rental activity over the previous few days |
| Same weekday in recent weeks | Historical demand patterns for the corresponding weekday |

This grouping connects the model's inputs to concepts that operators can understand. It also allows related input features to be explained together rather than exposing internal feature names.

### 2.4 Calculating Factor Contributions Using Exact Shapley Values

The central part of the explanation system is the use of **exact Shapley values**.

Simply displaying feature importance would not answer the question of how much each factor contributed to the forecast for a particular day. Instead, the system calculates the contribution of each factor to the difference between the selected-day forecast and the typical-day forecast.

There are six grouped factors. Each factor can take one of two states:

- Its value for the selected forecast day.
- Its value for the typical reference day.

This produces:

\[
2^6 = 64
\]

possible combinations.

The application evaluates the selected forecasting model on all 64 combinations. This allows it to examine each factor individually and in combination with the other factors.

The Shapley calculation considers the change in prediction when a factor is introduced across all possible combinations of the remaining factors. It averages these marginal changes to calculate that factor's contribution.

In simple terms, it answers:

*When this factor changes from its typical value to its selected-day value, how much does it contribute to the predicted demand difference, considering the other factors as well?*

The final contributions satisfy the additivity property:

\[
\sum_{i=1}^{6}\phi_i =
f(\text{selected day})-f(\text{typical day})
\]

Here, \(\phi_i\) represents the Shapley contribution of a factor, and \(f\) represents the selected forecasting model.

The measured numerical additivity error is approximately \(1 \times 10^{-13}\) rentals. This confirms that the calculated contributions add up to the forecast difference, subject to negligible floating-point precision error.

### 2.5 Converting Contributions into Plain-Language Explanations

The calculated numerical contributions are converted into sentences that describe:

- Which factor is different from typical conditions.
- How the selected day's value compares with the reference.
- Whether the factor increases or decreases predicted demand.
- The approximate number of rentals associated with that contribution.

For example:

> The forecast temperature is 11°C, which is 3°C colder than recent Wednesdays. This contributes to a reduction of approximately 400 rentals compared with the typical-day forecast.

The explanation is generated from the calculated contribution rather than from a manually written rule.

The same approach is used for the **top three predicted peak hours**. Each peak-hour explanation is calculated using the selected model's forecast for that hour, allowing operators to understand the factors associated with the expected peak.

### 2.6 Keeping Explanations Consistent with Model Selection

The application supports comparing different forecasting approaches, including the same-hour-last-week baseline, Prophet, and the selected LightGBM model.

An important design requirement is that the explanation must correspond to the model currently selected by the operator.

Therefore, the explanation process re-runs the selected model for the required input combinations instead of using a fixed explanation generated by another model.

For example, on 12 December:

- The LightGBM explanation identifies temperature and recent demand as contributing factors.
- The baseline explanation identifies the recent same-weekday demand pattern.
- Weather and holiday factors are reported as ignored by the baseline because those inputs are not used by it.

This prevents the application from presenting a factor as a reason when the selected model does not actually use that information.

### 2.7 Reliability Indicators and Prediction Ranges

A forecast can be inaccurate even when the model performs well on average. Therefore, the application includes a reliability indicator to communicate potentially unusual conditions.

The system assigns a High, Medium, or Low reliability level based on conditions such as:

- Public holidays and the Christmas–New Year period.
- Extreme or heavy weather.
- Unusual rental demand on the previous day.
- Unusual demand on the same weekday in the previous week.

The application also displays prediction ranges calibrated using errors from before the test period, with calibration performed according to reliability level.

The purpose is to communicate uncertainty alongside the predicted rental count, rather than presenting every prediction as equally dependable.

## 3. Validation and Evaluation

The forecasting system was evaluated on the final 28 days of the UCI Bike Sharing Dataset, covering 672 hourly predictions.

### 3.1 Forecast Accuracy Comparison

The selected LightGBM model was evaluated against the same-hour-last-week baseline.

| Model | MAE | RMSE |
|---|---:|---:|
| Same-hour-last-week baseline | 62.70 | 110.02 |
| Prophet | 61.03 | 90.11 |
| Selected LightGBM | **38.05** | **60.73** |

The selected model achieved:

- **39.3% improvement in MAE** compared with the baseline.
- **44.8% improvement in RMSE** compared with the baseline.

MAE measures the average absolute difference between predicted and actual rental counts. RMSE gives greater weight to larger prediction errors.

These results show that the selected model performed better than the baseline and Prophet during the evaluated period.

### 3.2 Testing Whether Explanations Match Model Behaviour

A numerical explanation is useful only if it accurately represents how the model responds to changes in its inputs.

To test this, the application performs controlled intervention experiments.

For each significant explanation claim with an estimated effect of at least 20 rentals, the cited factor is changed and the model is run again.

Two measurements are considered:

1. **Factor removed:** The selected-day value of the factor is changed back to its typical-day value while the other factors remain at their selected-day values.
2. **Factor added alone:** The factor is changed from its typical value to its selected-day value while the other factors remain at their typical reference values.

The measured changes are compared with the Shapley contribution claimed by the explanation.

The results are:

| Explanation Validation Check | Result |
|---|---:|
| Significant claims tested | 281 |
| Directional agreement across the intervention measurements | 99.3% |
| Claimed contribution falling between the two intervention measurements | 100% |
| Median gap between claimed and measured size when removing a factor | Approximately 18% |
| Correlation between explained and actual demand deviations | 0.90 |

These checks evaluate whether the explanation represents the selected model's behaviour. The 99.3% result refers to directional agreement in the intervention checks, not prediction accuracy.

The 100% result means that every tested claimed contribution fell between the two corresponding intervention measurements.

The correlation of 0.90 measures the relationship between explained forecast deviations and actual demand deviations. It does not mean that the explanations predict actual demand with 90% accuracy.

### 3.3 Verifying Factors Ignored by a Model

The explanation system also checks whether factors reported as ignored really have no effect on a model's predictions.

Inputs associated with factors not used by the model are randomised, and the predictions are compared before and after the changes.

For the tested ignored factors, the measured prediction change was 0.0 for the baseline and Prophet models.

This helps prevent misleading explanations in which the application attributes a prediction to information that the selected model does not use.

### 3.4 Data Leakage Testing

The forecasting system must not use future information that would be unavailable when the prediction is generated.

To test this, future rental counts and observed weather are replaced with random values, and the forecasting and explanation pipeline is evaluated again.

Results:

- All **9 out of 9 leakage checks** produced identical forecasts and explanations.
- The positive control changed as expected, with a maximum difference of approximately 110 rentals.

The positive control is important because it demonstrates that the test can detect a change when a deliberately leakage-sensitive condition is introduced.

These checks provide evidence that the tested pipeline is not using the replaced future values.

### 3.5 Prediction Interval Evaluation

The system's nominal 80% prediction interval covered **77.8% of actual hourly observations** during the test period.

This is slightly below the intended coverage. It indicates that the prediction intervals provide useful uncertainty information, but their calibration is not perfect.

### 3.6 Comparing Explanations with Actual Demand

It is important to distinguish two different questions:

1. Does the explanation accurately describe why the model produced its prediction?
2. Does the model's prediction accurately reflect what actually happened?

The intervention tests primarily address the first question.

For the second question, the explained gaps matched the direction of the actual demand gap on **82% of test days** for LightGBM.

This difference exists because a model can consistently explain its own prediction while still making an inaccurate forecast. Shapley values explain model behaviour; they do not guarantee that the model has captured every real-world factor affecting demand.

The application makes this validation accessible through its **Test the Model** tab, where an operator can change a cited factor using a slider and compare the explanation's claimed contribution with the measured change obtained by re-running the model.

## 4. Limitations and Assumptions

### 4.1 Explanations Do Not Establish Causality

Shapley values explain the relationship between model inputs and model predictions. They do not prove that changing a particular real-world condition will cause the same change in actual rental demand.

Correlated variables, such as temperature and season, may also share explanatory credit.

### 4.2 Typical-Day Reference Can Be Influenced by Recent Weeks

The typical-day reference is calculated from the previous four occurrences of the same weekday. If those weeks contain unusual demand patterns, the reference may not represent a stable normal day.

### 4.3 Simulated Weather Forecasts

The dataset does not provide archived day-ahead weather forecasts. The project uses simulated weather inputs generated from observed weather with added bias and hourly noise.

Actual operational performance may differ when real weather forecasts are used.

### 4.4 No Station-Level Forecasting

The dataset contains city-wide rental totals rather than individual station-level demand. Therefore, the application can identify expected demand peaks but cannot determine which stations need additional bikes.

### 4.5 Unusual Events and Demand Changes

Rare events are difficult to learn from limited historical observations, particularly during the Christmas–New Year period.

For example:

- On **25 December**, the model predicted 2,424 rentals while actual demand was 1,013. The application assigned Low reliability.
- On **22 December**, the model predicted 2,881 rentals while actual demand was 1,749. However, the application assigned High reliability.

The 22 December result demonstrates that the reliability system cannot identify every unexpected demand change. Its indicators are based on available historical and contextual information, so unusual events may still produce overconfident predictions.

### 4.6 Limited Evaluation Coverage

The evaluation covers one 28-day winter period from a single city dataset. The results do not establish that the model will perform equally well across different seasons, cities, or operating conditions.

## 5. Conclusion

The Bike-Share Demand Planner demonstrates an approach to combining hourly demand forecasting with explanations that are understandable to operational users.

The selected LightGBM model achieved lower MAE and RMSE than the same-hour-last-week baseline and Prophet during the 28-day evaluation period. The explanation layer uses exact Shapley values to quantify how six understandable groups of factors contribute to the difference between a selected day and its typical-day reference.

The explanations are dynamically generated from the selected model, tested through controlled input interventions, and presented alongside reliability indicators and prediction ranges. Additional checks examine ignored factors and potential data leakage.

The project also identifies important limitations, including simulated weather forecasts, city-wide rather than station-level predictions, unusual demand events, and the difference between explaining model behaviour and explaining real-world demand.

Overall, the project focuses not only on producing demand forecasts, but also on making those forecasts understandable, testable, and useful for operational planning.
