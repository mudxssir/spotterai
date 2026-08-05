import pandas as pd
import numpy as np
import os
import json

# Ensure output directory exists
os.makedirs('boss_level_outputs', exist_ok=True)

train = pd.read_csv('train-test.csv')
train['date'] = pd.to_datetime(train['date'])
train['rate_per_mile'] = train['posted_rate'] / train['distance']

results = {}

# 1. Deadhead Risk Score (Destination Outbound Probability)
# Boss says: "You analyzed origin imbalance. But what matters is DESTINATION imbalance. If I send a truck to a city, can it get out?"
pickups = train['pickup'].value_counts()
deliveries = train['delivery'].value_counts()
city_stats = pd.DataFrame({'outbound': pickups, 'inbound': deliveries}).fillna(0)
# Deadhead risk: High if inbound is high but outbound is low
city_stats['deadhead_risk'] = city_stats['inbound'] / (city_stats['outbound'] + 1)
# Map deadhead risk of the DELIVERY city back to the load
train['delivery_deadhead_risk'] = train['delivery'].map(city_stats['deadhead_risk'])
results['deadhead_risk_rpm_corr'] = train['delivery_deadhead_risk'].corr(train['rate_per_mile'])

# 2. Freight Bearing (Directionality)
# Boss says: "Freight flowing East costs different than freight flowing West because of imports."
def calculate_bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - (np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    initial_bearing = np.arctan2(x, y)
    initial_bearing = np.degrees(initial_bearing)
    compass_bearing = (initial_bearing + 360) % 360
    return compass_bearing

train['bearing'] = calculate_bearing(train['pickup_lat'], train['pickup_lon'], train['delivery_lat'], train['delivery_lon'])
# Categorize into N, S, E, W
conditions = [
    (train['bearing'] >= 315) | (train['bearing'] < 45),
    (train['bearing'] >= 45) & (train['bearing'] < 135),
    (train['bearing'] >= 135) & (train['bearing'] < 225),
    (train['bearing'] >= 225) & (train['bearing'] < 315)
]
choices = ['North', 'East', 'South', 'West']
train['direction'] = np.select(conditions, choices, default='Unknown')
direction_rpm = train.groupby('direction')['rate_per_mile'].mean().to_dict()
results['direction_rpm'] = direction_rpm

# 3. Market Volatility (Panic Indicator)
# Boss says: "Brokers don't care about the index itself, they care if it jumps unexpectedly. Panic pays."
daily_market = train.groupby('date')['market_index'].mean().sort_index()
daily_volatility = daily_market.pct_change()
# Map back to train
train['market_volatility'] = train['date'].map(daily_volatility)
results['market_volatility_rpm_corr'] = train['market_volatility'].corr(train['rate_per_mile'])

# 4. Weight-Distance-Circuity Payload Penalty
# Boss says: "Weight matters, but only when you are burning fuel over long, twisty miles."
def haversine(lat1, lon1, lat2, lon2):
    R = 3959.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c
train['haversine_dist'] = haversine(train['pickup_lat'], train['pickup_lon'], train['delivery_lat'], train['delivery_lon'])
train['circuity'] = train['distance'] / (train['haversine_dist'] + 1e-5)
train['payload_penalty'] = train['weight'] * train['distance'] * train['circuity']
results['payload_penalty_corr'] = train['payload_penalty'].corr(train['rate_per_mile'])

with open('boss_level_outputs/results.json', 'w') as f:
    json.dump(results, f, indent=4)
print("Boss Level EDA completed.")
