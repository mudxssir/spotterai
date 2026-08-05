# Spotter AI — Freight Rate Prediction

## Approach: Two-Model Architecture

This solution uses a **Two-Model Architecture** to handle different information regimes:

- **Model A (Full Market)** — Used for the 12,000 validation predictions where `market_index` is available. Includes the critical `market_index × distance` interaction feature (0.885 correlation with `posted_rate`).
- **Model B (Pure Physics)** — Used for the 31 December predictions where `market_index` is unknown. Relies solely on physics (haversine distance, circuity, bearing), temporal seasonality, and geo-cluster encoding.

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Tweedie Regression** (`reg:tweedie`) | Freight rates follow a right-skewed compound Poisson-Gamma distribution. Tweedie models this natively without the Jensen's Inequality bias introduced by `log1p` transforms. |
| **Semantic Seasonal Splits** | Instead of arbitrary `TimeSeriesSplit`, Optuna optimizes across two dataset-grounded transitions: Winter→Spring (predicting the surge) and H1→Fall (predicting the cool-down). |
| **Monotonic Constraints** | `distance` is constrained decreasing (longer haul = lower $/mile), `weight` is constrained increasing. This enforces freight physics the model cannot violate. |
| **No exogenous variables for December** | `market_index` is unknown for future dates. Using it would constitute lookahead bias. |
| **Geo-cluster encoding** | K-Means fitted on training coordinates captures regional pricing power ($1.95–$2.38/mile spread across clusters). |

## Pipeline Modules

| File | Purpose |
|------|---------|
| `phd_features.py` | Feature engineering: Haversine, circuity, bearing, temporal, market interactions, geo-clusters |
| `phd_preprocessing.py` | Dual Scikit-Learn preprocessor (full-market & physics-only) with leak-proof isolation |
| `phd_modeling.py` | Optuna Bayesian optimizer with semantic seasonal cross-validation |
| `phd_pipeline.py` | Two-model orchestrator |

## Performance (Walk-Forward Semantic Validation)

| Metric | Model A | Model B |
|--------|---------|---------|
| MAE | $133.75 | $161.85 |
| MAPE | 5.86% | 6.72% |
| R² | 0.83 | 0.83 |
| Within 10% | 95.4% | 93.4% |

## How to Run

```bash
pip install -r requirements.txt
python phd_pipeline.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

## Outputs

- `validation_predictions.csv` — 12,000 predictions (Model A)
- `december_predictions.csv` — 31 daily predictions for Dec 2025 (Model B)
- `scorer_results/candidate_december.png` — December forecast chart
