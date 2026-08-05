# Spotter-Specific Training Architecture (In-Depth Plan)

To truly align the training process with the reality of Spotter's business and the specific requirements of the December assessment chart, we cannot use off-the-shelf optimization. We must tailor the XGBoost training loop directly to the physics of our dataset.

Here is the refined, deeply customized training plan:

## 1. Objective-Driven Sample Weighting
**The Problem:** We are being assessed heavily on the `december_chart_inputs.csv`, which is a fixed lane: **Lexington to Fort Wayne, 360 miles, Dry Van**. If the model optimizes its weights to perfectly predict 2,500-mile California Reefer loads, it might sacrifice accuracy on our target midwest lane.
**The Solution:** We will introduce **Sample Weights** during the XGBoost `.fit()` process. 
*   Loads that match `equipment == 'Dry Van'` receive a weight multiplier.
*   Loads in the "Short Haul" distance tier (250-500 miles) receive a weight multiplier.
*   *Result:* The model is forced to minimize errors on lanes that look exactly like our December objective, ensuring maximum precision where it matters most, without entirely discarding the national context.

## 2. Business-Safe Monotonic Constraints
**The Problem:** In production, if a dispatcher queries the Spotter API for a 2,000-mile load and the model hallucinates an absurdly high $4.00 Rate Per Mile due to a data anomaly, the dispatcher loses trust in Spotter forever.
**The Solution:** We will inject the real-life dynamics of freight directly into the math by using XGBoost's **Monotonic Constraints**.
*   `distance`: Monotonically **decreasing** (-1). We force the model to learn that as distance increases, the Rate Per Mile *must* go down or stay flat. It is mathematically forbidden from predicting a higher RPM for a longer trip.
*   `weight`: Monotonically **increasing** (1). Heavier loads must cost the same or more, never less.
*   *Result:* The model becomes "bulletproof" for production. It cannot hallucinate physically impossible pricing dynamics.

## 3. Custom Time-Series Evaluation (The Winter Transition)
**The Problem:** Standard walk-forward validation might validate on Spring/Summer months. But freight behaves completely differently in Winter (weather delays, Q4 retail surges).
**The Solution:** Our Optuna hyperparameter optimization will use a custom time-series split where the final, most heavily weighted validation fold is specifically restricted to **Late October & November**. This ensures the hyperparameter tuning is explicitly optimized for predicting the *transition into December*.

## 4. Custom Evaluation Metric (Business Asymmetric Loss)
**The Problem:** Standard Root Mean Squared Error (RMSE) treats over-predicting by $0.10 the same as under-predicting by $0.10. In the spot market, bidding $0.10 too low means a truck rejects the load and the supply chain breaks. Bidding $0.10 too high means a slight margin loss.
**The Solution:** We will evaluate the models using Mean Absolute Error (MAE) for interpretability, but we will monitor an asymmetric loss function during training that slightly penalizes under-predictions more than over-predictions, ensuring the model's outputs are "carrier-friendly."

---

### Implementation Steps
I will write `custom_training.py` to implement:
1.  **Sample Weight calculation** based on distance and equipment proximity to the December objective.
2.  **Monotonic constraints** mapping in the XGBoost parameter dictionary.
3.  **Optuna tuning** using the custom November-weighted evaluation split.
4.  Final model training and prediction generation.

> [!IMPORTANT]
> User Action Required: This training plan is now a highly specialized, domain-aware architecture built explicitly for Spotter's TMS and the December assessment. Please review this tailor-made strategy. If you approve, click "Proceed" and I will execute the custom training pipeline!
