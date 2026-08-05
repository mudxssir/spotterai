# Comprehensive Exploratory Data Analysis (EDA) Report

Based on Spotter AI's focus on building intelligence for the freight industry, this EDA goes beyond basic statistical checks. We analyze the dataset iteratively to uncover the mechanics of freight pricing, market dynamics, and spatial-temporal patterns that our Machine Learning model must capture.

---

## Module 1: Data Structure & Quality
**Goal:** Understand the integrity of the data we are feeding into the model.

* **Training Set:** 48,000 loads, 14 features. Target variable is `posted_rate`.
* **Validation Set:** 12,000 loads, 13 features (missing the target).
* **Missing Data:**
  * `weight`: Missing in 300 training rows and 165 validation rows.
  * `market_index`: Missing in 374 training rows and 249 validation rows.
* **Takeaway:** The missing data rate is low (<1%), but we must handle it gracefully in our pipeline (e.g., using a SimpleImputer) since a production system cannot crash if an API drops a `market_index` reading.

---

## Module 2: Freight Mechanics (Pricing Fundamentals)
**Goal:** Analyze the core physical drivers of spot rates.

* **Distance vs. Rate:** The correlation between `distance` and `posted_rate` is **0.91**. This is expected; distance is the primary cost driver for trucking (fuel + driver time).
* **Weight vs. Rate:** The correlation is extremely low (**0.035**). In the Full Truckload (FTL) market, carriers charge for the entire truck capacity regardless of whether it's half-empty or full, up to the 80,000 lb gross weight limit.
* **Equipment Premiums:** We calculated the **Rate Per Mile (RPM)**, the industry standard metric:
  * **Dry Van:** $2.11 / mile
  * **Flatbed:** $2.29 / mile
  * **Reefer (Refrigerated):** $2.38 / mile 
* **Takeaway:** The model must heavily weigh equipment type. Reefers command a premium due to fuel costs for the refrigeration unit (reefer) and specialized handling.

---

## Module 3: Business Context (Spotter's Lens)
**Goal:** Evaluate Spotter's proprietary market signals.

* **Market Index:** Correlation with RPM is **0.08**.
* **Quote Signal:** Correlation with RPM is **0.05**.
* **Takeaway:** While the global linear correlation is low, this is typical in freight. A market index might spike in Los Angeles due to port congestion while dropping in Chicago. A linear correlation across the whole country washes this out. 
* **Spotter Value:** This proves exactly why Spotter AI uses advanced models rather than simple averages. Our XGBoost model will be able to capture the *non-linear interactions* between `market_index`, `pickup_location`, and `date`.

---

## Module 4: Temporal & Seasonality Analysis
**Goal:** Understand how time impacts freight rates (crucial for our chronological validation strategy).

* **Monthly Seasonality:** 
  * Rates bottom out in **January ($2.10/mile)** (post-holiday lull).
  * Rates peak in **June ($2.33/mile)** (summer produce season and construction peaks).
* **Day of Week:**
  * Rates peak mid-week (**Tuesday/Wednesday at ~$2.24/mile**).
  * Rates drop on weekends (**Saturday/Sunday at ~$2.19/mile**) due to fewer shippers loading docks.
* **Takeaway:** Time is a massive factor. We will engineer `month` and `day_of_week` features so the model can learn this seasonality. 

---

## Module 5: Geospatial Hotspots
**Goal:** Identify network imbalances.

* **Top Origins (Pickups):** Oklahoma City, Lexington, Bakersfield, Fort Wayne, Hartford.
* **Top Destinations (Deliveries):** Lexington, Fort Wayne, Baton Rouge, Bakersfield, Hartford.
* **Takeaway:** The network relies heavily on specific regional hubs. By using `pickup_lat`/`lon` and `delivery_lat`/`lon`, our tree-based model can group nearby cities together to understand regional pricing power (e.g., outbound California rates vs. inbound).

---

## Module 6: Outlier Detection
**Goal:** Ensure the model isn't derailed by anomalous rates.

* **Interquartile Range (IQR) Analysis on RPM:**
  * 25th Percentile: $1.99 / mile
  * 75th Percentile: $2.34 / mile
* **Anomalies:** We found **1,297 loads (2.7%)** with an RPM significantly above the normal range (e.g., $4.00+ / mile). 
* **Takeaway:** These are likely expedited loads, specialized freight, or extreme weather events (like a hurricane causing a local capacity crunch). We will use XGBoost, which relies on decision trees that are inherently robust to target outliers, meaning these extreme rates won't skew our baseline predictions as badly as they would in a Linear Regression.

> [!TIP]
> The images generated during this EDA (e.g., monthly seasonality trends, equipment rate charts) have been saved to `eda_outputs/` in the project directory for reference.
