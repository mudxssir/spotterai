import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import json

# Ensure output directory exists
os.makedirs('eda_outputs', exist_ok=True)

# Load data
train = pd.read_csv('train-test.csv')
train['date'] = pd.to_datetime(train['date'])
val = pd.read_csv('validation.csv')
val['date'] = pd.to_datetime(val['date'])

results = {}

# Module 1: Basic Structure
results['module_1'] = {
    'train_shape': train.shape,
    'val_shape': val.shape,
    'train_missing': train.isnull().sum().to_dict(),
    'val_missing': val.isnull().sum().to_dict(),
    'dtypes': train.dtypes.astype(str).to_dict()
}

# Module 2: Freight Mechanics
# Rate per mile
train['rate_per_mile'] = train['posted_rate'] / train['distance']
equipment_stats = train.groupby('equipment').agg(
    avg_rate=('posted_rate', 'mean'),
    avg_rpm=('rate_per_mile', 'mean'),
    count=('load_id', 'count')
).reset_index().to_dict(orient='records')
results['module_2'] = {
    'equipment_stats': equipment_stats,
    'distance_corr': train['distance'].corr(train['posted_rate']),
    'weight_corr': train['weight'].corr(train['posted_rate'])
}

plt.figure(figsize=(10,6))
train.groupby('equipment')['rate_per_mile'].mean().plot(kind='bar')
plt.title('Average Rate Per Mile by Equipment')
plt.ylabel('Rate Per Mile ($)')
plt.savefig('eda_outputs/equipment_rpm.png')
plt.close()

# Module 3: Business Context (Spotter's Lens)
results['module_3'] = {
    'market_index_corr': train['market_index'].corr(train['posted_rate']),
    'quote_signal_corr': train['quote_signal'].corr(train['posted_rate']),
    'market_index_rpm_corr': train['market_index'].corr(train['rate_per_mile']),
    'quote_signal_rpm_corr': train['quote_signal'].corr(train['rate_per_mile'])
}

plt.figure(figsize=(10,6))
plt.scatter(train['market_index'], train['rate_per_mile'], alpha=0.1)
plt.title('Market Index vs Rate Per Mile')
plt.xlabel('Market Index')
plt.ylabel('Rate Per Mile ($)')
plt.savefig('eda_outputs/market_index_rpm.png')
plt.close()

# Module 4: Temporal / Seasonality
train['month'] = train['date'].dt.month
train['day_of_week'] = train['date'].dt.dayofweek
monthly_stats = train.groupby('month')['rate_per_mile'].mean().to_dict()
dow_stats = train.groupby('day_of_week')['rate_per_mile'].mean().to_dict()
results['module_4'] = {
    'monthly_rpm': monthly_stats,
    'dow_rpm': dow_stats
}

plt.figure(figsize=(10,6))
train.groupby('month')['rate_per_mile'].mean().plot(kind='line', marker='o')
plt.title('Monthly Seasonality of Rate Per Mile')
plt.xlabel('Month')
plt.ylabel('Rate Per Mile ($)')
plt.savefig('eda_outputs/monthly_seasonality.png')
plt.close()

# Module 5: Geospatial
top_pickups = train['pickup'].value_counts().head(5).to_dict()
top_deliveries = train['delivery'].value_counts().head(5).to_dict()
results['module_5'] = {
    'top_pickups': top_pickups,
    'top_deliveries': top_deliveries
}

# Module 6: Outliers
q1 = train['rate_per_mile'].quantile(0.25)
q3 = train['rate_per_mile'].quantile(0.75)
iqr = q3 - q1
outlier_threshold = q3 + 1.5 * iqr
outliers_count = (train['rate_per_mile'] > outlier_threshold).sum()
results['module_6'] = {
    'q1_rpm': q1,
    'q3_rpm': q3,
    'outliers_count': int(outliers_count),
    'outlier_percentage': float(outliers_count / len(train) * 100)
}

# Save results
with open('eda_outputs/results.json', 'w') as f:
    json.dump(results, f, indent=4)

print("EDA completed. Results saved to eda_outputs/")
