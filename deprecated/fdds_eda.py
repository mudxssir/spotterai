import pandas as pd
import numpy as np
import os
import json

os.makedirs('fdds_outputs', exist_ok=True)

train = pd.read_csv('train-test.csv')
train['date'] = pd.to_datetime(train['date'])
train['rate_per_mile'] = train['posted_rate'] / train['distance']
train['day_of_week'] = train['date'].dt.day_name()

results = {}

# 1. The Friday Trap (Weekend Layover Penalty)
# If distance is between 400 and 800 miles, picking up on Friday means the driver is stuck over the weekend.
medium_haul = train[(train['distance'] >= 400) & (train['distance'] <= 800)]
friday_trap_rpm = medium_haul[medium_haul['day_of_week'] == 'Friday']['rate_per_mile'].mean()
tuesday_mid_rpm = medium_haul[medium_haul['day_of_week'] == 'Tuesday']['rate_per_mile'].mean()

results['friday_trap_rpm'] = friday_trap_rpm
results['tuesday_mid_rpm'] = tuesday_mid_rpm
results['friday_premium'] = friday_trap_rpm - tuesday_mid_rpm

# 2. On-The-Ground Regional Geography
# Let's see if we can identify state or broad regions from Lat/Lon to see equipment dominance.
# Rough bounding boxes for CA and TX
ca_loads = train[(train['pickup_lat'] > 32.5) & (train['pickup_lat'] < 42.0) & (train['pickup_lon'] < -114.0)]
tx_loads = train[(train['pickup_lat'] > 25.8) & (train['pickup_lat'] < 36.5) & (train['pickup_lon'] > -106.6) & (train['pickup_lon'] < -93.5)]

ca_equip = ca_loads['equipment'].value_counts(normalize=True).to_dict()
tx_equip = tx_loads['equipment'].value_counts(normalize=True).to_dict()

results['california_equipment_share'] = ca_equip
results['texas_equipment_share'] = tx_equip

# CA Reefer Premium vs National
ca_reefer_rpm = ca_loads[ca_loads['equipment'] == 'Reefer']['rate_per_mile'].mean()
nat_reefer_rpm = train[train['equipment'] == 'Reefer']['rate_per_mile'].mean()
results['ca_reefer_premium'] = ca_reefer_rpm - nat_reefer_rpm

with open('fdds_outputs/results.json', 'w') as f:
    json.dump(results, f, indent=4)
print("FDDS EDA completed.")
