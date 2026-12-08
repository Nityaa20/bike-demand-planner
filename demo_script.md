
# Bike-Share Demand Planner — Demo

**Video duration:** 4 minutes 14 seconds

## 1. Project introduction and forecast overview (0:00–0:30)

**Show:** Main dashboard with the selected date and forecasting model.

**Script:**

"Hello. This is my Bike-Share Demand Planner, an application designed to forecast hourly bike rental demand and help operators plan bike redistribution.

The application provides a 24-hour demand forecast, compares predicted and actual rentals, and includes explanations and reliability information so that operators can understand the forecast before making decisions.

Here, I have selected Wednesday, 12 December 2012, as an example of a normal weekday. The application indicates that the day has high reliability because its conditions are familiar to the model."

## 2. Hourly forecast and operational planning (0:30–1:00)

**Show:** Hourly chart, top three peak hours, shift-wise outlook and operator action plan.

**Script:**

"This chart shows the predicted demand for each hour, along with the actual demand and the typical Wednesday pattern.

The application identifies the top three peak hours as 8 AM, 5 PM and 6 PM. It also divides the day into four shifts: night, morning, midday and evening.

This helps the operator understand how demand is distributed throughout the day.

Based on these forecasts, the application generates an operator action plan. For example, it recommends preparing bikes before the morning and evening demand peaks and using quieter periods to redistribute bikes."

## 3. Capacity check (1:00–1:25)

**Show:** Capacity check section.

**Script:**

"This section helps the operator check whether the available bike capacity is sufficient to meet the predicted demand.

The operator can enter an assumed hourly capacity. The application then identifies the hours when demand may exceed that capacity and estimates the possible unmet demand.

This makes the forecast more practical because it connects demand prediction with an operational decision."

## 4. Day-level and peak-hour explanations (1:25–2:00)

**Show:** Why this forecast section, waterfall chart, reasons in plain words and peak-hour explanation cards.

**Script:**

"Next, this section explains why the model predicts this demand.

The day-level explanation compares the forecast with a typical comparable Wednesday and shows the contribution of different factors.

For example, the forecast temperature is lower than on recent Wednesdays, reducing the predicted demand by approximately 396 rentals. Recent demand contributes approximately 131 additional rentals.

The application also explains each of the three peak hours separately. It gives the expected rentals for that hour and the main reasons behind the prediction.

These explanations are presented in simple language rather than internal model feature names."

## 5. Model comparison and selection (2:00–2:35)

**Show:** Compare models page, validation metrics and model-selection reasoning.

**Script:**

"This page compares the forecasting approaches evaluated in the project.

I compared the same-hour-last-week baseline, Prophet and the Gradient Boosting model.

On the final 28-day test period, the baseline achieved an MAE of 62.7 and an RMSE of 110.0. Prophet achieved an MAE of 61.0 and an RMSE of 90.1. The selected Gradient Boosting model achieved an MAE of 38.1 and an RMSE of 60.7.

I selected Gradient Boosting because it provided better prediction performance while also being fast enough for practical retraining.

The application also displays the validation results and the reasons behind the final model selection."

## 6. Tuning and comparison of different days (2:35–3:15)

**Show:** Tuning section and Compare Days page.

**Script:**

"I also evaluated different model settings using the validation period, including feature and lag configurations and model complexity. The tuning results help explain why the final configuration was selected.

Here, I compare a normal Wednesday with an unusual public holiday.

The normal day has high reliability, while the holiday has low reliability because demand patterns are significantly different.

The comparison shows how the predicted demand, actual demand and explanations change between these two days. This also demonstrates why the application communicates uncertainty instead of treating every forecast as equally reliable."

## 7. Live explanation validation (3:15–4:05)

**Show:** Test the model page, live what-if controls, claimed-versus-measured table and offline validation results.

**Script:**

"Finally, I tested whether the explanations actually match the model's behaviour.

In this live what-if section, I can change forecast inputs such as temperature, weather conditions, holiday status and recent demand. The selected model is rerun, and the application displays how the forecast changes.

It also regenerates the explanation based on the modified inputs.

The next section compares the effect claimed by the explanation with the effect measured by rerunning the model.

For example, the temperature explanation claims an effect of minus 396 rentals. The measured results are minus 396 and minus 391 rentals, which are very close.

Across all 28 test days, I evaluated 281 significant explanation claims for the Gradient Boosting model. The validation table shows 100 percent directional agreement in both checks and that all claims fall between the two experiment measurements.

I also checked the baseline. Factors that the baseline ignores do not change its forecast, which confirms that the explanations reflect the selected model's behaviour."

## 8. Conclusion (4:05–4:14)

**Script:**

"Overall, this project combines demand forecasting, model comparison, explainable predictions, uncertainty assessment and practical operational recommendations in one application. Thank you."

---


- [x] Video duration within the required 3–5 minutes
