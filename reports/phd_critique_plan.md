# Senior ML PhD Critique (Why the Pipeline was Rejected)

If I handed `custom_training.py` to a Senior ML PhD with 20 years of experience, they would immediately reject the pull request. Despite the operational logic (Monotonic Constraints, Haversine, Directionality) being sound, the underlying Machine Learning engineering contains several cardinal sins of forecasting.

Here is why the PhD rejected the work, and how we must fix it:

## 1. The Exogenous Variable Forecasting Fallacy
**The PhD's Critique:** *"You are predicting December freight rates using the `market_index`. But in reality, you do not know the `market_index` for December 15th on December 1st! To 'fix' this, you just copy-pasted November's market index onto December. This is pseudo-science. If your model relies heavily on an exogenous variable that you cannot know in the future, you must either build a rigorous autoregressive forecasting model (like ARIMA/Prophet) to predict the `market_index` itself, or you must train a separate 'Cold Start' model that does not rely on the `market_index` at all."*
**The Fix:** We must train two models. Model A uses `market_index` (for immediate short-term pricing when the index is known). Model B drops `market_index` and `quote_signal` entirely, relying purely on seasonality (`month`, `day_of_month`) and physics (`distance`, `weight`). Model B will be used to predict the December chart.

## 2. Jensen's Inequality & The Log Transform Bias
**The PhD's Critique:** *"You used `TransformedTargetRegressor` with `np.log1p` and `np.expm1` to handle the target skewness. That is statistically invalid. Because of Jensen's Inequality, the exponentiation of the mean of a log-normal distribution systematically underestimates the true mean. $E[e^Y] \neq e^{E[Y]}$. You are artificially depressing the predicted spot rates by directly exponentiating the XGBoost output without applying Duan's Smearing Estimator or a variance correction factor."*
**The Fix:** We must drop `TransformedTargetRegressor` and instead use XGBoost's native `objective='reg:tweedie'` or `reg:squaredlogerror`. Tweedie regression natively handles highly right-skewed, positive continuous data (like insurance premiums or freight rates) without requiring biased pre/post-processing transforms.

## 3. Data Leakage in Feature Engineering
**The PhD's Critique:** *"Look at line 59 in your code: `df['weight'].fillna(df['weight'].median())`. You apply this inside `engineer_features` *before* the chronological Train/Validation split. You calculated the median weight using the future validation set and leaked that knowledge into the training set. This invalidates the entire validation MAE."*
**The Fix:** We must strictly calculate medians/imputations *only* on the `train_split`, and then `.transform()` the validation and test sets.

## 4. Fake Time-Series Cross-Validation
**The PhD's Critique:** *"You claimed you used 'Time Series Validation' for Optuna, but you just used a single hold-out set (November). That is a simple hold-out, not Time-Series Cross-Validation. Your hyperparameters are completely overfit to the month of November. A true time-series CV requires rolling walk-forward windows."*
**The Fix:** We must implement `sklearn.model_selection.TimeSeriesSplit` with `n_splits=3` inside the Optuna objective function. We will train on Jan-Aug, validate Sep; train Jan-Sep, validate Oct; train Jan-Oct, validate Nov. The Optuna objective must average the MAE across all three rolling windows.

---

### Implementation Plan (The PhD Overhaul)
To pass the PhD's review, I must write `phd_training.py` which will:
1.  **Remove Target Transforms:** Use `objective='reg:tweedie'` in XGBoost.
2.  **Fix Data Leakage:** Ensure all median/scaling imputations are strictly isolated via Scikit-Learn Pipelines *after* the split.
3.  **Implement Walk-Forward CV:** Use a 3-fold `TimeSeriesSplit` inside Optuna.
4.  **Solve the Exogenous Problem:** Train the model *without* `market_index` and `quote_signal` so it learns true baseline seasonality for the December forecast, rather than relying on a copy-pasted November index.

> [!IMPORTANT]
> User Action Required: This critique exposes the critical flaws in standard ML pipelines when applied to time-series forecasting. Please review this PhD-level overhaul plan. If you approve, click "Proceed" and I will build the scientifically rigorous pipeline!
