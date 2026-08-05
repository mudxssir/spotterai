"""
=============================================================================
OVERFITTING & LEAKAGE STRESS TEST
=============================================================================
Three definitive tests that cannot be faked:

1. Train vs Validation gap — if training MAE is drastically lower than 
   validation MAE, the model memorized the training data.
2. Target shuffle test — scramble the target and retrain. If the model 
   still scores well, a feature is leaking the answer.
3. Temporal degradation test — does the model degrade gracefully as we 
   predict further into the future, or does it cliff-dive?
=============================================================================
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
from phd_features import execute_feature_factory, fit_geo_clusterer, apply_geo_clusters
from phd_preprocessing import get_preprocessor_full, get_preprocessor, get_feature_names

np.random.seed(42)

train_df = pd.read_csv('train-test.csv')
train_df['date'] = pd.to_datetime(train_df['date'])

# Build features
train_A = execute_feature_factory(train_df, include_market=True)
train_B = execute_feature_factory(train_df, include_market=False)
geo = fit_geo_clusterer(train_df)
train_A = apply_geo_clusters(train_A, geo)
train_B = apply_geo_clusters(train_B, geo)
train_A = train_A.sort_values('date').reset_index(drop=True)
train_B = train_B.sort_values('date').reset_index(drop=True)

weights = np.ones(len(train_A))
mask = (train_A['equipment']=='Dry Van') & (train_A['distance']>=250) & (train_A['distance']<=500)
weights[mask] = 1.5

months = train_A['month']
tr_mask = months.isin([1,2,3,4,5,6])
va_mask = months.isin([7,8,9,10])

xgb_params = dict(
    n_estimators=300, learning_rate=0.023, max_depth=4,
    subsample=0.64, colsample_bytree=1.0, min_child_weight=7,
    reg_alpha=1.18, reg_lambda=0.91,
    objective='reg:tweedie', tweedie_variance_power=1.5, random_state=42
)

# ═══════════════════════════════════════════════════════════════
print("=" * 70)
print("TEST 1: OVERFITTING DIAGNOSTIC (Train vs Validation Gap)")
print("=" * 70)
# ═══════════════════════════════════════════════════════════════

for model_name, train_feat, get_prep in [
    ("Model A (Full Market)", train_A, get_preprocessor_full),
    ("Model B (Pure Physics)", train_B, get_preprocessor)
]:
    prep, num, cat = get_prep()
    X_raw = train_feat[num + cat]
    y = train_feat['posted_rate']
    
    X_tr = pd.DataFrame(prep.fit_transform(X_raw[tr_mask]), 
                         columns=get_feature_names(prep, num, cat))
    X_va = pd.DataFrame(prep.transform(X_raw[va_mask]), 
                         columns=get_feature_names(prep, num, cat))
    
    m = XGBRegressor(**xgb_params)
    m.fit(X_tr, y[tr_mask], eval_set=[(X_va, y[va_mask])], 
          sample_weight=weights[tr_mask], verbose=False)
    
    train_preds = m.predict(X_tr)
    val_preds   = m.predict(X_va)
    
    train_mae = mean_absolute_error(y[tr_mask], train_preds)
    val_mae   = mean_absolute_error(y[va_mask], val_preds)
    train_r2  = r2_score(y[tr_mask], train_preds)
    val_r2    = r2_score(y[va_mask], val_preds)
    
    gap_mae = ((val_mae - train_mae) / train_mae) * 100
    gap_r2  = train_r2 - val_r2
    
    print(f"\n  --- {model_name} ---")
    print(f"  Training MAE:    ${train_mae:.2f}")
    print(f"  Validation MAE:  ${val_mae:.2f}")
    print(f"  Gap:             {gap_mae:+.1f}%")
    print(f"  Training R²:     {train_r2:.4f}")
    print(f"  Validation R²:   {val_r2:.4f}")
    print(f"  R² drop:         {gap_r2:.4f}")
    
    if gap_mae < 50:
        print(f"  VERDICT: PASS — Gap is <50%, model generalizes well")
    elif gap_mae < 100:
        print(f"  VERDICT: CAUTION — Moderate gap, slight overfitting possible")
    else:
        print(f"  VERDICT: FAIL — Severe overfitting detected")

# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 2: TARGET SHUFFLE TEST (Leakage Detection)")
print("=" * 70)
print("\nConcept: Scramble the target variable and retrain.")
print("If the model still scores well, a feature is leaking the answer.")
# ═══════════════════════════════════════════════════════════════

for model_name, train_feat, get_prep in [
    ("Model A (Full Market)", train_A, get_preprocessor_full),
    ("Model B (Pure Physics)", train_B, get_preprocessor)
]:
    prep, num, cat = get_prep()
    X_raw = train_feat[num + cat]
    y = train_feat['posted_rate']
    
    # Shuffle the target within the training set
    y_shuffled = y.copy()
    y_shuffled.iloc[tr_mask.values] = np.random.permutation(y[tr_mask].values)
    
    X_tr = pd.DataFrame(prep.fit_transform(X_raw[tr_mask]), 
                         columns=get_feature_names(prep, num, cat))
    X_va = pd.DataFrame(prep.transform(X_raw[va_mask]), 
                         columns=get_feature_names(prep, num, cat))
    
    m = XGBRegressor(**xgb_params)
    m.fit(X_tr, y_shuffled[tr_mask], verbose=False)
    
    shuffle_preds = m.predict(X_va)
    shuffle_mae = mean_absolute_error(y[va_mask], shuffle_preds)
    shuffle_r2  = r2_score(y[va_mask], shuffle_preds)
    
    # Compare to a naive baseline (always predict the mean)
    naive_mae = mean_absolute_error(y[va_mask], np.full(va_mask.sum(), y[tr_mask].mean()))
    
    print(f"\n  --- {model_name} ---")
    print(f"  Shuffled target val MAE:  ${shuffle_mae:.2f}")
    print(f"  Shuffled target val R²:   {shuffle_r2:.4f}")
    print(f"  Naive baseline MAE:       ${naive_mae:.2f}")
    
    if shuffle_r2 < 0.05:
        print(f"  VERDICT: PASS — Shuffled model learned nothing (R²≈0). No leakage.")
    else:
        print(f"  VERDICT: FAIL — Shuffled model still has signal. LEAKAGE DETECTED.")

# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 3: TEMPORAL DEGRADATION (Month-by-Month)")
print("=" * 70)
print("\nConcept: Train on Jan-Jun, predict each month Jul-Oct separately.")
print("Healthy model degrades gradually. Leaky model stays suspiciously flat.")
# ═══════════════════════════════════════════════════════════════

for model_name, train_feat, get_prep in [
    ("Model A (Full Market)", train_A, get_preprocessor_full),
    ("Model B (Pure Physics)", train_B, get_preprocessor)
]:
    prep, num, cat = get_prep()
    X_raw = train_feat[num + cat]
    y = train_feat['posted_rate']
    
    X_tr = pd.DataFrame(prep.fit_transform(X_raw[tr_mask]), 
                         columns=get_feature_names(prep, num, cat))
    
    m = XGBRegressor(**xgb_params)
    m.fit(X_tr, y[tr_mask], sample_weight=weights[tr_mask], verbose=False)
    
    print(f"\n  --- {model_name} ---")
    print(f"  {'Month':>8}  {'MAE':>10}  {'MAPE':>8}  {'R²':>8}  {'Within10%':>10}")
    
    for mo in [7, 8, 9, 10]:
        mo_mask = months == mo
        X_mo = pd.DataFrame(prep.transform(X_raw[mo_mask]), 
                             columns=get_feature_names(prep, num, cat))
        preds = m.predict(X_mo)
        y_mo = y[mo_mask].values
        mae_mo = mean_absolute_error(y_mo, preds)
        mape_mo = np.mean(np.abs((y_mo - preds) / y_mo)) * 100
        r2_mo = r2_score(y_mo, preds)
        w10 = (np.abs((y_mo - preds) / y_mo) <= 0.10).mean() * 100
        mo_name = {7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct'}[mo]
        print(f"  {mo_name:>8}  ${mae_mo:>9.2f}  {mape_mo:>7.2f}%  {r2_mo:>8.4f}  {w10:>9.1f}%")

# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 4: FEATURE IMPORTANCE SANITY CHECK")
print("=" * 70)
print("\nConcept: If a leaked feature dominates importance, that's suspicious.")
# ═══════════════════════════════════════════════════════════════

for model_name, train_feat, get_prep in [
    ("Model A (Full Market)", train_A, get_preprocessor_full),
    ("Model B (Pure Physics)", train_B, get_preprocessor)
]:
    prep, num, cat = get_prep()
    X_raw = train_feat[num + cat]
    y = train_feat['posted_rate']
    
    X_all = pd.DataFrame(prep.fit_transform(X_raw), 
                          columns=get_feature_names(prep, num, cat))
    
    m = XGBRegressor(**xgb_params)
    m.fit(X_all, y, sample_weight=weights, verbose=False)
    
    imp = pd.Series(m.feature_importances_, index=X_all.columns).sort_values(ascending=False)
    
    print(f"\n  --- {model_name} ---")
    print(f"  Top 10 features by importance:")
    for feat, score in imp.head(10).items():
        print(f"    {feat:<25} {score:.4f}")

print("\n" + "=" * 70)
print("ALL STRESS TESTS COMPLETE")
print("=" * 70)
