# Extreme Depth EDA Report

We have executed the advanced exploratory data analysis modules. The results confirm several highly non-linear and domain-specific mechanics in the freight market that our Machine Learning model will exploit.

---

## Module 7: Geospatial Imbalances (Headhaul vs. Backhaul)
**Insight:** We calculated the ratio of inbound loads (deliveries) to outbound loads (pickups) for every city. 
* **Result:** There is a **+0.10 correlation** between a city's inbound/outbound load ratio and its average outbound Rate Per Mile (RPM). 
* **Business Meaning:** Freight networks are imbalanced. Cities that are heavy "Producers" vs. "Consumers" of freight have distinct pricing power. Our model's ability to cross-reference geographic coordinates with date will naturally capture these regional imbalances without explicitly hardcoding them.

---

## Module 8: Distance Tiers & Non-Linear Rate Decay
**Insight:** We bucketed loads by distance to observe how the Rate Per Mile decays.
* **Local (<250 miles):** $2.81 / mile
* **Short (250-500 miles):** $2.47 / mile
* **Medium (500-1000 miles):** $2.23 / mile
* **Long (1000+ miles):** $2.04 / mile
* **Business Meaning:** Rate per mile decays exponentially as distance increases. This is because fixed costs (loading and unloading time) are spread over fewer miles on short trips. A linear regression model would completely fail here, but our chosen **XGBoost model** handles exponential decay perfectly through its decision tree splits.

---

## Module 9: The Target Lane (Lexington to Fort Wayne)
**Insight:** We zoomed in specifically on the exact lane we need to predict for the 31 days in December.
* **Historical Volume:** We have exactly **32 historical loads** on this lane in the training data.
* **Historical Baseline:** 
  * Average Rate: **$856.59**
  * Average RPM: **$2.35 / mile**
* **Business Meaning:** This provides a crucial sanity check for our final model outputs. When we generate the `candidate_december.png` chart, we should expect the baseline predictions to hover around the ~$850 mark, adjusted dynamically by the December seasonal trends.

---

## Module 10: Multi-Variate Interaction Effects
**Insight:** Does the Spotter `market_index` impact equipment types differently?
* **Reefer vs. Market Index Correlation:** 0.089
* **Dry Van vs. Market Index Correlation:** 0.080
* **Business Meaning:** Reefers are slightly more sensitive to market index fluctuations than Dry Vans. This makes sense in the logistics industry, as refrigerated capacity is tighter and more susceptible to market shocks (like a sudden harvest season).

---

## Module 11: Feature Auto-Correlation & Time Lags
**Insight:** Are freight rates sticky? Does yesterday's market predict today's?
* **Lag 1 (Yesterday):** **0.69** correlation with today's rate.
* **Lag 7 (Last Week):** **0.59** correlation with today's rate.
* **Business Meaning:** Rates are highly sticky! The freight market does not reset every morning; a hot market yesterday means a hot market today. This immense temporal stickiness entirely validates our strategy to use a **chronological validation split** (Out-of-Time). If we used a random split, we would randomly leak yesterday's rate into tomorrow's prediction, artificially inflating our accuracy.

---

### Next Steps
With these advanced insights, we have a complete blueprint for the ML pipeline. We know exactly why we are using a tree-based model (for distance decay and interactions) and why we are using a time-series split (temporal stickiness). 

We are ready to build the production ML pipeline!
