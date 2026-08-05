# Robust Training Strategy (Overhauling the Baseline)

You are absolutely right. The current `solution.py` simply instantiated an XGBoost model with hardcoded, arbitrary hyperparameters and called `.fit()` on the entire training set. For a production pipeline, especially in a volatile time-series domain like logistics, that is far too shallow. It risks overfitting and completely ignores the chronological nature of the market.

To build a truly resilient model, we must upgrade the training architecture from a basic baseline to a professional-grade ML pipeline.

## 1. Time Series Cross-Validation (Walk-Forward)
**The Problem:** Traditional K-Fold cross-validation randomly shuffles data. If we train on October data and validate on January data, we are leaking future market knowledge into the past, artificially inflating our accuracy.
**The Solution:** We will implement `sklearn.model_selection.TimeSeriesSplit`. This creates "walk-forward" folds. For example:
*   *Fold 1:* Train Jan-May → Validate on June
*   *Fold 2:* Train Jan-June → Validate on July
This forces the model to prove it can generalize to *unseen future time periods*, perfectly mimicking the production objective (predicting December).

## 2. Bayesian Hyperparameter Tuning (Optuna)
**The Problem:** Hardcoded hyperparameters (e.g., `learning_rate=0.05`, `max_depth=6`) are guesses. They might be too shallow to capture our complex features (like the Payload Penalty) or too deep, causing overfitting.
**The Solution:** We will introduce **Optuna**, a state-of-the-art Bayesian optimization framework. Optuna will run trials (e.g., 50 iterations) to automatically search the optimal hyperparameter space:
*   `max_depth`: Depth of the decision trees.
*   `learning_rate`: Step size shrinkage.
*   `lambda` & `alpha`: L2 and L1 regularization to heavily penalize noisy features.
Optuna will find the exact configuration that minimizes the Out-Of-Time RMSE across our Time Series folds.

## 3. Early Stopping via Evaluation Sets
**The Problem:** Training for exactly 500 trees (`n_estimators=500`) guarantees we either stop learning too soon (underfitting) or memorize the noise (overfitting).
**The Solution:** We will use XGBoost's `early_stopping_rounds`. During training, we will pass a chronological hold-out set as the `eval_set`. If the model's performance on the hold-out set stops improving for 20 consecutive trees, training halts instantly.

---

### Implementation Plan
I will write a new script, `advanced_solution.py`, which:
1.  Loads the engineered data.
2.  Defines the Optuna objective function incorporating `TimeSeriesSplit`.
3.  Runs the hyperparameter search to find the optimal XGBoost configuration.
4.  Trains the final model using the best parameters with early stopping.
5.  Generates the final predictions and December chart.

> [!IMPORTANT]
> User Action Required: This plan overhauls the ML execution from a basic baseline to a true production-grade architecture. Please review this strategy. If you approve, click "Proceed" and I will implement the Optuna tuning and Time Series Validation logic!
