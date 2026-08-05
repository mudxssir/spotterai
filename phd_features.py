import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

# ─────────────────────────────────────────────────────────────────────
# Pure Physics Functions (No summary stats, no data-dependent logic)
# ─────────────────────────────────────────────────────────────────────

def haversine_vectorized(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance in miles."""
    R = 3959.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def calculate_bearing_vectorized(lat1, lon1, lat2, lon2):
    """Vectorized initial bearing from pickup to delivery."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - (np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    initial_bearing = np.degrees(np.arctan2(x, y))
    return (initial_bearing + 360) % 360

def apply_physics_engine(df):
    """
    Pure physical features of freight movement.
    STRICT RULE: No summary statistics or imputations here.
    """
    df = df.copy()
    
    df['haversine_dist'] = haversine_vectorized(
        df['pickup_lat'], df['pickup_lon'],
        df['delivery_lat'], df['delivery_lon']
    )
    df['circuity_factor'] = df['distance'] / (df['haversine_dist'] + 1e-5)
    df['bearing'] = calculate_bearing_vectorized(
        df['pickup_lat'], df['pickup_lon'],
        df['delivery_lat'], df['delivery_lon']
    )
    # Payload penalty: NaN propagates naturally when weight is missing
    df['payload_penalty'] = df['weight'] * df['distance'] * df['circuity_factor']
    
    return df

def apply_temporal_extraction(df):
    """Deep calendar features for pricing seasonality."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['is_weekend_trap'] = df['day_of_week'].isin([4, 5]).astype(int)
    df['is_eom_surge'] = (df['day_of_month'] >= 27).astype(int)
    return df

# ─────────────────────────────────────────────────────────────────────
# Market Interaction Features (Model A only)
# ─────────────────────────────────────────────────────────────────────

def apply_market_interactions(df):
    """
    Creates the multiplicative market interaction features.
    market_index alone has 0.034 correlation with posted_rate.
    market_index * distance has 0.885 correlation — it is a rate MULTIPLIER.
    NaN propagates naturally when market_index is missing.
    """
    df = df.copy()
    df['mi_x_distance'] = df['market_index'] * df['distance']
    return df

# ─────────────────────────────────────────────────────────────────────
# Geo-Cluster Feature (Fitted on training data only)
# ─────────────────────────────────────────────────────────────────────

def fit_geo_clusterer(train_df, n_clusters=8):
    """
    Fits a K-Means clusterer on training coordinate data ONLY.
    Returns the fitted clusterer so it can be applied to val/dec without leakage.
    """
    coord_cols = ['pickup_lat', 'pickup_lon', 'delivery_lat', 'delivery_lon']
    coords = train_df[coord_cols].dropna()
    clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusterer.fit(coords)
    return clusterer

def apply_geo_clusters(df, clusterer):
    """Applies a pre-fitted geo-clusterer to any dataframe."""
    df = df.copy()
    coord_cols = ['pickup_lat', 'pickup_lon', 'delivery_lat', 'delivery_lon']
    coords = df[coord_cols].fillna(0)  # KMeans cannot handle NaN
    df['geo_cluster'] = clusterer.predict(coords)
    return df

# ─────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────

def execute_feature_factory(df, include_market=False):
    """
    Orchestrates feature engineering.
    include_market=True adds market_index interaction features (Model A).
    include_market=False is pure physics only (Model B / December).
    """
    df = apply_physics_engine(df)
    df = apply_temporal_extraction(df)
    if include_market:
        df = apply_market_interactions(df)
    return df
