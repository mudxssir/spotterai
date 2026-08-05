import pandas as pd
import numpy as np
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor

print("Loading datasets...")
train = pd.read_csv('train-test.csv')
val = pd.read_csv('validation.csv')
dec = pd.read_csv('december-chart-inputs.csv')

# --- 1. Impute December "Cold Start" Missing Data ---
print("Imputing December cold start data...")
# Lex/Fort Wayne Lat/Lons
lex_lat = train[train['pickup'] == 'Lexington']['pickup_lat'].median()
lex_lon = train[train['pickup'] == 'Lexington']['pickup_lon'].median()
fw_lat = train[train['delivery'] == 'Fort Wayne']['delivery_lat'].median()
fw_lon = train[train['delivery'] == 'Fort Wayne']['delivery_lon'].median()

dec['pickup_lat'] = lex_lat
dec['pickup_lon'] = lex_lon
dec['delivery_lat'] = fw_lat
dec['delivery_lon'] = fw_lon

# Market Index / Quote Signal from late November
val['date'] = pd.to_datetime(val['date'])
late_nov = val[val['date'] >= '2025-11-15']
median_market = late_nov['market_index'].median()
median_quote = late_nov['quote_signal'].median()

dec['market_index'] = median_market
dec['quote_signal'] = median_quote

# --- 2. Feature Engineering Function ---
def haversine(lat1, lon1, lat2, lon2):
    R = 3959.0 # miles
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
    initial_bearing = np.arctan2(x, y)
    initial_bearing = np.degrees(initial_bearing)
    return (initial_bearing + 360) % 360

def engineer_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    
    df['haversine_dist'] = haversine(df['pickup_lat'], df['pickup_lon'], df['delivery_lat'], df['delivery_lon'])
    df['circuity_factor'] = df['distance'] / (df['haversine_dist'] + 1e-5)
    df['bearing'] = calculate_bearing(df['pickup_lat'], df['pickup_lon'], df['delivery_lat'], df['delivery_lon'])
    
    # Payload penalty
    df['payload_penalty'] = df['weight'].fillna(df['weight'].median()) * df['distance'] * df['circuity_factor']
    
    return df

print("Engineering features...")
train_feat = engineer_features(train)
val_feat = engineer_features(val)
dec_feat = engineer_features(dec)

# --- 3. Pipeline Setup ---
num_cols = ['distance', 'weight', 'month', 'day_of_week', 'haversine_dist', 'circuity_factor', 'bearing', 'payload_penalty', 'market_index', 'quote_signal']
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

# Model with Target Transformation
xgb = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model = TransformedTargetRegressor(
    regressor=Pipeline(steps=[('preprocessor', preprocessor), ('xgb', xgb)]),
    func=np.log1p,
    inverse_func=np.expm1
)

# --- 4. Training ---
print("Training model...")
X_train = train_feat[num_cols + cat_cols]
y_train = train_feat['posted_rate']
model.fit(X_train, y_train)

# --- 5. Predicting Validation Set ---
print("Predicting validation set...")
X_val = val_feat[num_cols + cat_cols]
val_preds = model.predict(X_val)
val['predicted_rate'] = val_preds

# Save validation_predictions.csv
val_pred_df = val[['load_id', 'predicted_rate']]
val_pred_df.to_csv('validation_predictions.csv', index=False)
print("Saved validation_predictions.csv")

# --- 6. Predicting December Chart ---
print("Predicting December chart...")
X_dec = dec_feat[num_cols + cat_cols]
dec_preds = model.predict(X_dec)
dec['predicted_rate'] = dec_preds

# Save december predictions matching required output format
dec_out = dec[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date', 'predicted_rate']]
# date format should be YYYY-MM-DD
# dec_out['date'] = dec_out['date'].dt.strftime('%Y-%m-%d')
dec_out.to_csv('december_predictions.csv', index=False)
print("Saved december_predictions.csv")

print("All tasks finished successfully.")
