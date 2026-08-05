import pandas as pd
import numpy as np
import warnings
from xgboost import XGBRegressor

from phd_features import (
    execute_feature_factory, fit_geo_clusterer, apply_geo_clusters
)
from phd_preprocessing import (
    get_preprocessor, get_preprocessor_full, get_feature_names
)
from phd_modeling import PhDOptimizer

warnings.filterwarnings('ignore')

print("=" * 60)
print("PhD Pipeline v2: Two-Model Architecture")
print("=" * 60)

# ═══════════════════════════════════════════════════════════
# 1. DATA INGESTION
# ═══════════════════════════════════════════════════════════
print("\n[1/8] Loading data...")
train_df = pd.read_csv('train-test.csv')
val_df   = pd.read_csv('validation.csv')
dec_df   = pd.read_csv('december-chart-inputs.csv')

# December coordinate imputation (from training data only)
lex_lat = train_df[train_df['pickup'] == 'Lexington']['pickup_lat'].median()
lex_lon = train_df[train_df['pickup'] == 'Lexington']['pickup_lon'].median()
fw_lat  = train_df[train_df['delivery'] == 'Fort Wayne']['delivery_lat'].median()
fw_lon  = train_df[train_df['delivery'] == 'Fort Wayne']['delivery_lon'].median()
dec_df['pickup_lat']   = lex_lat
dec_df['pickup_lon']   = lex_lon
dec_df['delivery_lat'] = fw_lat
dec_df['delivery_lon'] = fw_lon

# ═══════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════
print("[2/8] Feature engineering...")

# Model A features (with market interactions)
train_feat_A = execute_feature_factory(train_df, include_market=True)
val_feat_A   = execute_feature_factory(val_df,   include_market=True)

# Model B features (physics only, for December)
train_feat_B = execute_feature_factory(train_df, include_market=False)
dec_feat_B   = execute_feature_factory(dec_df,   include_market=False)

# Geo-clustering: fit on training, apply to all
geo_clusterer = fit_geo_clusterer(train_df)
train_feat_A  = apply_geo_clusters(train_feat_A, geo_clusterer)
val_feat_A    = apply_geo_clusters(val_feat_A,   geo_clusterer)
train_feat_B  = apply_geo_clusters(train_feat_B, geo_clusterer)
dec_feat_B    = apply_geo_clusters(dec_feat_B,   geo_clusterer)

# Sort chronologically
train_feat_A = train_feat_A.sort_values('date').reset_index(drop=True)
train_feat_B = train_feat_B.sort_values('date').reset_index(drop=True)

# ═══════════════════════════════════════════════════════════
# 3. SAMPLE WEIGHTS
# ═══════════════════════════════════════════════════════════
print("[3/8] Calculating sample weights...")
def get_sample_weights(df):
    weights = np.ones(len(df))
    mask = (df['equipment'] == 'Dry Van') & (df['distance'] >= 250) & (df['distance'] <= 500)
    weights[mask] = 1.5
    return weights

train_weights_A = get_sample_weights(train_feat_A)
train_weights_B = get_sample_weights(train_feat_B)

# ═══════════════════════════════════════════════════════════
# 4. MODEL A — FULL MARKET (for Validation)
# ═══════════════════════════════════════════════════════════
print("\n" + "─" * 60)
print("MODEL A: Full Market (market_index × distance)")
print("─" * 60)

prep_A, num_A, cat_A = get_preprocessor_full()
X_train_A = train_feat_A[num_A + cat_A]
y_train_A = train_feat_A['posted_rate']

X_train_proc_A = prep_A.fit_transform(X_train_A)
feat_names_A   = get_feature_names(prep_A, num_A, cat_A)
X_train_proc_A = pd.DataFrame(X_train_proc_A, columns=feat_names_A)

print("[4/8] Optimizing Model A (50 Optuna trials)...")
raw_months_A = train_feat_A['month']
opt_A = PhDOptimizer(X_train_proc_A, y_train_A, feat_names_A,
                     train_weights_A, raw_months_A, n_trials=50)
best_params_A, best_mae_A = opt_A.optimize()
print(f"Model A Best Semantic MAE: {best_mae_A:.2f}")

# Production training for Model A
print("[5/8] Training production Model A...")
best_params_A['n_estimators'] = 500
best_params_A['monotone_constraints'] = opt_A.monotone_str
best_params_A['objective'] = 'reg:tweedie'
best_params_A['tweedie_variance_power'] = 1.5
best_params_A['random_state'] = 42

split_A = int(len(X_train_proc_A) * 0.85)
best_params_A['early_stopping_rounds'] = 20
model_A = XGBRegressor(**best_params_A)
model_A.fit(
    X_train_proc_A.iloc[:split_A], y_train_A.iloc[:split_A],
    eval_set=[(X_train_proc_A.iloc[split_A:], y_train_A.iloc[split_A:])],
    sample_weight=train_weights_A[:split_A],
    verbose=False
)

# Predict validation
X_val_raw_A  = val_feat_A[num_A + cat_A]
X_val_proc_A = pd.DataFrame(prep_A.transform(X_val_raw_A), columns=feat_names_A)
val_preds = model_A.predict(X_val_proc_A)

val_df['predicted_rate'] = val_preds
val_df[['load_id', 'predicted_rate']].to_csv('validation_predictions.csv', index=False)
print(f"  Validation predictions saved. Median: ${np.median(val_preds):.2f}")

# ═══════════════════════════════════════════════════════════
# 5. MODEL B — PURE PHYSICS (for December)
# ═══════════════════════════════════════════════════════════
print("\n" + "─" * 60)
print("MODEL B: Pure Physics (no market_index)")
print("─" * 60)

prep_B, num_B, cat_B = get_preprocessor()
X_train_B = train_feat_B[num_B + cat_B]
y_train_B = train_feat_B['posted_rate']

X_train_proc_B = prep_B.fit_transform(X_train_B)
feat_names_B   = get_feature_names(prep_B, num_B, cat_B)
X_train_proc_B = pd.DataFrame(X_train_proc_B, columns=feat_names_B)

print("[6/8] Optimizing Model B (50 Optuna trials)...")
raw_months_B = train_feat_B['month']
opt_B = PhDOptimizer(X_train_proc_B, y_train_B, feat_names_B,
                     train_weights_B, raw_months_B, n_trials=50)
best_params_B, best_mae_B = opt_B.optimize()
print(f"Model B Best Semantic MAE: {best_mae_B:.2f}")

# Production training for Model B
print("[7/8] Training production Model B...")
best_params_B['n_estimators'] = 500
best_params_B['monotone_constraints'] = opt_B.monotone_str
best_params_B['objective'] = 'reg:tweedie'
best_params_B['tweedie_variance_power'] = 1.5
best_params_B['random_state'] = 42

split_B = int(len(X_train_proc_B) * 0.85)
best_params_B['early_stopping_rounds'] = 20
model_B = XGBRegressor(**best_params_B)
model_B.fit(
    X_train_proc_B.iloc[:split_B], y_train_B.iloc[:split_B],
    eval_set=[(X_train_proc_B.iloc[split_B:], y_train_B.iloc[split_B:])],
    sample_weight=train_weights_B[:split_B],
    verbose=False
)

# Predict December
X_dec_raw_B  = dec_feat_B[num_B + cat_B]
X_dec_proc_B = pd.DataFrame(prep_B.transform(X_dec_raw_B), columns=feat_names_B)
dec_preds = model_B.predict(X_dec_proc_B)

dec_df['predicted_rate'] = dec_preds
dec_out = dec_df[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date', 'predicted_rate']]
dec_out['date'] = pd.to_datetime(dec_out['date']).dt.strftime('%Y-%m-%d')
dec_out.to_csv('december_predictions.csv', index=False)
print(f"  December predictions saved. Median: ${np.median(dec_preds):.2f}")

# ═══════════════════════════════════════════════════════════
# 8. SUMMARY
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[8/8] EXECUTION COMPLETE")
print("=" * 60)
print(f"Model A (Full Market) Semantic MAE:  {best_mae_A:.2f}")
print(f"Model B (Pure Physics) Semantic MAE: {best_mae_B:.2f}")
print(f"Validation median prediction: ${np.median(val_preds):.2f}")
print(f"December median prediction:   ${np.median(dec_preds):.2f}")
print("=" * 60)
