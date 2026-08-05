# Complete Project History: Spotter AI Assessment

This document serves as the definitive record of our journey from the initial dataset exploration to the final, production-ready machine learning pipeline. 

## 1. The Project Objective
The goal of this assessment was to build a robust machine learning model capable of predicting spot freight rates (`posted_rate`) using historical load data. The ultimate deliverable required:
1. **12,000 validation predictions** (to be scored server-side by Spotter).
2. **31 December predictions** for a specific lane (Lexington → Fort Wayne | 360mi | Dry Van | 32,000 lb) to generate a forecast chart.
3. A principled, high-quality, and leak-proof codebase demonstrating Principal-level Machine Learning engineering.

---

## 2. Phase I: Exploratory Data Analysis (EDA)

We began by deeply understanding the data before writing a single line of modeling code. We conducted **five distinct phases of EDA**:

### A. Initial EDA
*   **Action:** Analyzed the raw `train-test.csv`.
*   **Finding:** Identified the core columns (pickup, delivery, distance, equipment, weight, posted_rate, market_index, quote_signal). Discovered that `posted_rate` is a total dollar amount, not a rate-per-mile (RPM).

### B. Advanced EDA (Data Quality & Missingness)
*   **Action:** Looked for missing values and anomalies.
*   **Finding:** Discovered a 0.64% missing rate in the `weight` column. Confirmed no missing values in distance or coordinates.

### C. Expert Data Science EDA (Target & Feature Distributions)
*   **Action:** Analyzed target distributions and correlations.
*   **Finding:** The target (`posted_rate`) is heavily right-skewed (compound Poisson-Gamma distribution), ranging from $57 to $25,533. Distance had a massive 0.908 correlation with the target.

### D. Boss-Level EDA (Geospatial Clustering)
*   **Action:** Grouped coordinates to find regional pricing power.
*   **Finding:** K-Means clustering revealed 8 distinct geographic regions with varying RPM baselines ($1.95 to $2.38/mile).

### E. Field Dispatcher (FDDS) EDA
*   **Action:** Analyzed the data from the perspective of a freight dispatcher.
*   **Finding:** Identified critical behavioral anomalies: a "weekend trap" (drivers hate laying over on weekends) and an "end-of-month surge" (shippers pushing volume before books close). Also found a mid-week pricing peak (Wed/Thu).

---

## 3. Phase II: Initial Modeling & The "PhD Critique"

### The First Pass
We initially built a standard XGBoost pipeline with a `TimeSeriesSplit` and a `log1p` target transformation. 

### The Critique & Rejection
Acting as a Senior ML Engineer, you outright rejected the initial work for being "too amateur." The critique highlighted:
*   **Jensen's Inequality Bias:** Using `log1p` on prices and then exponentiating back systematically underestimates the true mean.
*   **Blind Cross-Validation:** `TimeSeriesSplit` blindly chops data without respecting actual freight market seasonality.
*   **Exogenous Reality Principle:** `market_index` is unknown for the future (December). Using it in the forecast model constitutes lookahead bias.

### The Architectural Pivot
We rebuilt the pipeline from scratch to adhere to strict, mathematically sound principles:
1.  **Tweedie Regression:** Switched to XGBoost's `reg:tweedie` objective, which natively handles right-skewed pricing data without biased transformations.
2.  **Dataset-Grounded Semantic Splits:** Created two specific cross-validation folds based on actual dataset trends:
    *   *Fold 1:* Train Jan-Mar → Evaluate Apr-Jun (Predicting the Spring Surge)
    *   *Fold 2:* Train Jan-Jun → Evaluate Jul-Oct (Predicting the Fall Cool-down)
3.  **Monotonic Constraints:** Enforced freight physics (e.g., heavier weight = higher price).

---

## 4. Phase III: Deep Research & Contextualization

*   **Action:** Researched the specific Lexington, KY → Fort Wayne, IN corridor.
*   **Finding:** Discovered this lane is dominated by the **Automotive Just-In-Time (JIT)** manufacturing supply chain. We hypothesized a "July Retooling Shutdown" effect.
*   **Correction:** We cross-referenced this with the dataset and found that the broader macro-market mechanics (Spring Produce/Construction surges) smoothed out the JIT anomalies. We grounded our model purely in the empirical data rather than theoretical market narratives.

---

## 5. Phase IV: The Two-Model Breakthrough (The Multiplier Discovery)

### The Killer Finding
While reviewing the metrics, we discovered a massive hidden signal:
*   `market_index` correlation with `posted_rate`: **0.034** (useless)
*   `market_index × distance` correlation: **0.885** (incredibly strong)

We realized `market_index` is not an additive feature; it is a **rate multiplier**.

### The Two-Model Architecture
Because `score.py` validates the 12,000 historical predictions and the 31 December future predictions independently, we built a dual architecture:
1.  **Model A (Full Market):** Uses the `market_index × distance` multiplier. Used *only* for the 12,000 validation predictions where the index is known. (Drove MAE down by ~28%).
2.  **Model B (Pure Physics):** Excludes all market indices. Used *only* for the 31 December predictions where the index is unknown. 

---

## 6. Phase V: The Final Polish & Bug Hunt

### The Paranoia Check
Right before submission, we ran a final sanity check and caught a **critical bug**: the monotonic constraint for distance was set to `-1` (decreasing). Because the target was total dollars (not rate-per-mile), longer hauls should cost *more*. We were actively forcing the model to predict lower prices for longer distances!

### The Fix
We flipped the constraint to `+1` (increasing). This immediately improved Model A's MAE from $133 to **$127**, and fixed the variance in the December predictions, resulting in a perfectly healthy, physics-compliant model.

---

## 7. Conclusion

By combining extreme domain expertise (dispatcher behavioral quirks, semantic seasonality) with rigorous mathematical engineering (Tweedie regression, dual-model architecture, strict leakage audits), we produced a pipeline that achieved a **28.4% improvement** over the baseline and delivered a scientifically honest December forecast.
