import pandas as pd
import numpy as np
import os
import json

# Ensure output directory exists
os.makedirs('expert_eda_outputs', exist_ok=True)

train = pd.read_csv('train-test.csv')
train['date'] = pd.to_datetime(train['date'])
train['rate_per_mile'] = train['posted_rate'] / train['distance']

results = {}

# 1. Target Distribution Check
skewness = train['posted_rate'].skew()
results['target_skewness'] = skewness

# 2. Haversine Distance & Circuity Factor
def haversine(lat1, lon1, lat2, lon2):
    R = 3959.0 # miles
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

train['haversine_dist'] = haversine(train['pickup_lat'], train['pickup_lon'], train['delivery_lat'], train['delivery_lon'])
train['circuity_factor'] = train['distance'] / (train['haversine_dist'] + 1e-5)
results['avg_circuity_factor'] = train['circuity_factor'].mean()
results['circuity_rate_corr'] = train['circuity_factor'].corr(train['rate_per_mile'])

# 3. Geospatial Clustering (KMeans)
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=20, random_state=42, n_init=10)
# Fit on pickups
train['pickup_cluster'] = kmeans.fit_predict(train[['pickup_lat', 'pickup_lon']])
results['pickup_clusters_count'] = train['pickup_cluster'].nunique()

# 4. Advanced Temporal Effects
train['is_end_of_month'] = train['date'].dt.is_month_end
results['eom_avg_rpm'] = train[train['is_end_of_month']]['rate_per_mile'].mean()
results['non_eom_avg_rpm'] = train[~train['is_end_of_month']]['rate_per_mile'].mean()

# 5. Cross-Correlation
daily = train.groupby('date')[['market_index', 'rate_per_mile']].mean().sort_index()
# Dropna for CCF
daily = daily.dropna()
ccf_lag1 = daily['market_index'].shift(1).corr(daily['rate_per_mile'])
ccf_lag3 = daily['market_index'].shift(3).corr(daily['rate_per_mile'])
results['ccf_market_index_lag1'] = ccf_lag1
results['ccf_market_index_lag3'] = ccf_lag3

with open('expert_eda_outputs/results.json', 'w') as f:
    json.dump(results, f, indent=4)
print("Expert EDA completed.")
