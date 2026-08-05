import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import json

# Ensure output directory exists
os.makedirs('advanced_eda_outputs', exist_ok=True)

# Load data
train = pd.read_csv('train-test.csv')
train['date'] = pd.to_datetime(train['date'])
train['rate_per_mile'] = train['posted_rate'] / train['distance']

results = {}

# Module 7: Geospatial Imbalances (Headhaul vs. Backhaul)
pickups = train['pickup'].value_counts()
deliveries = train['delivery'].value_counts()

# Calculate outbound RPM per city
city_outbound_rpm = train.groupby('pickup')['rate_per_mile'].mean()

city_stats = pd.DataFrame({
    'outbound_loads': pickups,
    'inbound_loads': deliveries,
    'outbound_rpm': city_outbound_rpm
}).fillna(0)

city_stats['inbound_outbound_ratio'] = city_stats['inbound_loads'] / (city_stats['outbound_loads'] + 1)
# High ratio means more inbound than outbound (Consumer / Backhaul origin)
# If a city is a "Consumer", trucks go there but struggle to leave, so OUTBOUND rates from there should be cheap (carriers willing to take anything to leave). Let's check correlation.
io_corr = city_stats['inbound_outbound_ratio'].corr(city_stats['outbound_rpm'])

results['module_7'] = {
    'inbound_outbound_ratio_rpm_corr': io_corr
}

# Module 8: Distance Tiers
bins = [0, 250, 500, 1000, np.inf]
labels = ['Local (<250)', 'Short (250-500)', 'Medium (500-1000)', 'Long (1000+)']
train['distance_tier'] = pd.cut(train['distance'], bins=bins, labels=labels)

distance_tier_rpm = train.groupby('distance_tier', observed=False)['rate_per_mile'].mean().to_dict()
results['module_8'] = {
    'distance_tier_rpm': distance_tier_rpm
}

# Module 9: Target Lane (Lexington to Fort Wayne)
target_lane = train[(train['pickup'] == 'Lexington') & (train['delivery'] == 'Fort Wayne')]
if len(target_lane) > 0:
    results['module_9'] = {
        'count': len(target_lane),
        'avg_rate': target_lane['posted_rate'].mean(),
        'avg_rpm': target_lane['rate_per_mile'].mean()
    }
else:
    # Any loads from Lexington?
    lex_loads = train[train['pickup'] == 'Lexington']
    results['module_9'] = {
        'count': 0,
        'lexington_outbound_avg_rpm': lex_loads['rate_per_mile'].mean() if len(lex_loads) > 0 else 0
    }

# Module 10: Multi-Variate
# market_index correlation with RPM for Reefers vs Dry Van
corr_reefer = train[train['equipment'] == 'Reefer']['market_index'].corr(train[train['equipment'] == 'Reefer']['rate_per_mile'])
corr_van = train[train['equipment'] == 'Dry Van']['market_index'].corr(train[train['equipment'] == 'Dry Van']['rate_per_mile'])

results['module_10'] = {
    'market_index_rpm_corr_reefer': corr_reefer,
    'market_index_rpm_corr_van': corr_van
}

# Module 11: Auto-correlation
# Average daily rate
daily_rates = train.groupby('date')['rate_per_mile'].mean().sort_index()
lag1_corr = daily_rates.autocorr(lag=1)
lag7_corr = daily_rates.autocorr(lag=7)

results['module_11'] = {
    'daily_rpm_autocorr_lag1': lag1_corr,
    'daily_rpm_autocorr_lag7': lag7_corr
}

with open('advanced_eda_outputs/results.json', 'w') as f:
    json.dump(results, f, indent=4)
print("Advanced EDA completed")
