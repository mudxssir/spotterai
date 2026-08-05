import pandas as pd
import numpy as np
import optuna
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

print("Loading datasets...")
train = pd.read_csv('train-test.csv')
val = pd.read_csv('validation.csv')
dec = pd.read_csv('december-chart-inputs.csv')

# --- 1. Imputing December Cold Start ---
lex_lat = train[train['pickup'] == 'Lexington']['pickup_lat'].median()
lex_lon = train[train['pickup'] == 'Lexington']['pickup_lon'].median()
fw_lat = train[train['delivery'] == 'Fort Wayne']['delivery_lat'].median()
fw_lon = train[train['delivery'] == 'Fort Wayne']['delivery_lon'].median()

dec['pickup_lat'] = lex_lat
dec['pickup_lon'] = lex_lon
dec['delivery_lat'] = fw_lat
dec['delivery_lon'] = fw_lon

# Extract day directly and group by day to avoid exact timestamp duplicates
val['day'] = pd.to_datetime(val['date']).dt.day
daily_market = val.groupby('day')[['market_index', 'quote_signal']].mean().reset_index()

dec['date'] = pd.to_datetime(dec['date'])
dec['day'] = dec['date'].dt.day

# Merge the November day mapped to December day
dec = dec.merge(daily_market, on='day', how='left')
# Forward fill the 31st using the 30th
dec['market_index'] = dec['market_index'].fillna(method='ffill')
dec['quote_signal'] = dec['quote_signal'].fillna(method='ffill')
dec = dec.drop(columns=['day'])

# --- 2. Feature Engineering ---
def haversine(lat1, lon1, lat2, lon2):
    R = 3959.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def calculate_bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - (np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    initial_bearing = np.degrees(np.arctan2(x, y))
    return (initial_bearing + 360) % 360

def engineer_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    df['haversine_dist'] = haversine(df['pickup_lat'], df['pickup_lon'], df['delivery_lat'], df['delivery_lon'])
    df['circuity_factor'] = df['distance'] / (df['haversine_dist'] + 1e-5)
    df['bearing'] = calculate_bearing(df['pickup_lat'], df['pickup_lon'], df['delivery_lat'], df['delivery_lon'])
    df['payload_penalty'] = df['weight'].fillna(df['weight'].median()) * df['distance'] * df['circuity_factor']
    return df

print("Engineering features...")
train_feat = engineer_features(train)
val_feat = engineer_features(val)
dec_feat = engineer_features(dec)

# Sort by date for Chronological Split
train_feat = train_feat.sort_values('date').reset_index(drop=True)
split_idx = int(len(train_feat) * 0.85)

train_split = train_feat.iloc[:split_idx]
eval_split = train_feat.iloc[split_idx:]

# --- 3. Objective Sample Weighting ---
print("Calculating sample weights...")
def get_sample_weights(df):
    weights = np.ones(len(df))
    mask = (df['equipment'] == 'Dry Van') & (df['distance'] >= 250) & (df['distance'] <= 500)
    weights[mask] = 1.5
    return weights

train_weights = get_sample_weights(train_split)

# --- 4. Preprocessing Setup ---
num_cols = ['distance', 'weight', 'month', 'day_of_week', 'day_of_month', 'is_weekend', 'haversine_dist', 'circuity_factor', 'bearing', 'payload_penalty', 'market_index', 'quote_signal']
cat_cols = ['equipment']

num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_cols),
    ('cat', cat_transformer, cat_cols)
])

# Fit preprocessor on train_split
X_train_raw = train_split[num_cols + cat_cols]
y_train_raw = train_split['posted_rate']

X_train_proc = preprocessor.fit_transform(X_train_raw)
feature_names = num_cols + list(preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_cols))
X_train_proc = pd.DataFrame(X_train_proc, columns=feature_names)

X_eval_raw = eval_split[num_cols + cat_cols]
y_eval_raw = eval_split['posted_rate']
X_eval_proc = pd.DataFrame(preprocessor.transform(X_eval_raw), columns=feature_names)

# Monotonic constraints
monotone_constraints = {}
for i, col in enumerate(feature_names):
    if col == 'distance':
        monotone_constraints[col] = -1
    elif col == 'weight':
        monotone_constraints[col] = 1
    else:
        monotone_constraints[col] = 0

# --- 5. Custom Time-Series Split ---
def objective(trial):
    param = {
        "n_estimators": 100,
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 5, 8),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "random_state": 42,
        "monotone_constraints": str(tuple(monotone_constraints[col] for col in feature_names)),
        "early_stopping_rounds": 10
    }
    
    y_train_log = np.log1p(y_train_raw)
    y_eval_log = np.log1p(y_eval_raw)
    
    model = XGBRegressor(**param)
    
    model.fit(
        X_train_proc, y_train_log, 
        eval_set=[(X_eval_proc, y_eval_log)], 
        verbose=False,
        sample_weight=train_weights
    )
    
    preds_log = model.predict(X_eval_proc)
    preds = np.expm1(preds_log)
    
    mae = mean_absolute_error(y_eval_raw, preds)
    return mae

print("Starting Optuna optimization...")
study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=5)
print(f"Best validation MAE: {study.best_value}")

best_params = study.best_params
best_params['n_estimators'] = 500
best_params['monotone_constraints'] = str(tuple(monotone_constraints[col] for col in feature_names))
best_params['random_state'] = 42
best_params['early_stopping_rounds'] = 20

print("Training final model with best params...")
final_model = XGBRegressor(**best_params)
y_train_log = np.log1p(y_train_raw)
y_eval_log = np.log1p(y_eval_raw)
final_model.fit(
    X_train_proc, y_train_log,
    eval_set=[(X_eval_proc, y_eval_log)],
    verbose=False,
    sample_weight=train_weights
)

print("Predicting validation and December...")
X_val_raw = val_feat[num_cols + cat_cols]
X_val_proc = pd.DataFrame(preprocessor.transform(X_val_raw), columns=feature_names)

val_preds_log = final_model.predict(X_val_proc)
val_preds = np.expm1(val_preds_log)
val['predicted_rate'] = val_preds
val[['load_id', 'predicted_rate']].to_csv('validation_predictions.csv', index=False)

X_dec_raw = dec_feat[num_cols + cat_cols]
X_dec_proc = pd.DataFrame(preprocessor.transform(X_dec_raw), columns=feature_names)
dec_preds_log = final_model.predict(X_dec_proc)
dec_preds = np.expm1(dec_preds_log)
dec['predicted_rate'] = dec_preds

dec_out = dec[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date', 'predicted_rate']]
dec_out.to_csv('december_predictions.csv', index=False)

print("Custom training finished successfully.")
