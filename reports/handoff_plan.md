# Spotter AI: DS to MLE Handoff Plan

A standard ML handoff plan is too generic for the complexities of the Spotter AI dataset. Based on the 4 layers of deep EDA we conducted (Basic, Expert, Boss-Level, FDDS), we have highly specific, non-linear freight dynamics. 

To ensure the Machine Learning Engineer (MLE) builds a robust production pipeline that generates the perfect `december_chart.png`, this handoff plan is tailored explicitly to our dataset's constraints.

## 1. The December "Cold Start" Imputation Directive
**The Problem:** The MLE must generate predictions for `december-chart-inputs.csv`. However, that file is entirely missing `market_index`, `quote_signal`, `pickup_lat/lon`, and `delivery_lat/lon`. If the pipeline breaks on `NaN` values, the assessment fails.
**The Handoff Strategy:**
*   **Geospatial Lookup:** The MLE must implement a static lookup dictionary mapping `Lexington` and `Fort Wayne` to their historical latitude/longitude centroids derived from the training set. This handles the missing coordinates instantly.
*   **Time-Series Market Imputation:** Our EDA (Module 11) proved `market_index` has high auto-correlation (0.69 at Lag-1). The MLE cannot use a naive global median. They must implement a forward-fill or an autoregressive moving average based on late-November market index levels to impute the December values for the Lexington to Fort Wayne lane.

## 2. Feature Latency Tiering for Spotter Lens
We engineered highly advanced features. The MLE must know which features to compute in real-time (API request) versus which to fetch from a cached Feature Store (database).
*   **Tier 1 (Instant / Cheap):** `distance`, `weight`, `day_of_week` (Friday Trap), `month`. These can be computed instantly from the API payload.
*   **Tier 2 (Medium / Math):** `haversine_distance`, `circuity_factor`, `compass_bearing` (Directionality). These require fast trigonometric numpy operations on the backend.
*   **Tier 3 (Heavy / Cached):** `deadhead_risk` (Inbound/Outbound ratio) and `market_volatility` (daily derivative). The MLE must pre-compute these on a cron job and store them in a fast NoSQL cache. They should not be calculated on the fly during an API inference request.

## 3. The Target Lane Validation Benchmark
**The Problem:** Global validation metrics (like a generic $0.20 MAE) are misleading because our ultimate assessment goal is predicting just *one* specific lane in December.
**The Handoff Strategy:** 
The MLE must evaluate the baseline model on two separate cohorts:
1.  **Global Out-of-Time MAE:** Validate on the final 15% of the data chronologically.
2.  **Lexington-Fort Wayne MAE:** Isolate the 32 historical loads on our target lane (found in Module 9). The MLE must achieve an MAE tighter than ~$0.10/mile on this specific slice, as it directly impacts the final output chart for the assessment.

## 4. Pipeline Architecture Mandate
Our EDA proved a target skewness of 1.90 and an exponential distance-rate decay. The MLE is mathematically mandated to use the following architecture:
*   **Model:** `XGBRegressor` (Handles distance decay and multi-variate equipment/market interactions).
*   **Target Wrapper:** `sklearn.compose.TransformedTargetRegressor` using `np.log1p` and `np.expm1` to handle the immense right-skew of the pricing data without manual pre/post-processing errors.

> [!IMPORTANT]
> User Action Required: This refined handoff plan is now intimately tied to the exact quirks, missing data, and business goals of the Spotter AI dataset. Please review this updated protocol. If you approve, click "Proceed" and I will execute the final Baseline Profiler to lock in the numbers for the MLE!
