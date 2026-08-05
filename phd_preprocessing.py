from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ─────────────────────────────────────────────────────────────────────
# Base feature lists
# ─────────────────────────────────────────────────────────────────────

BASE_NUM_COLS = [
    'distance', 'weight', 'month', 'day_of_week', 'day_of_month',
    'is_weekend_trap', 'is_eom_surge', 'haversine_dist',
    'circuity_factor', 'bearing', 'payload_penalty', 'geo_cluster'
]

MARKET_NUM_COLS = [
    'market_index', 'mi_x_distance'
]

CAT_COLS = ['equipment']

# ─────────────────────────────────────────────────────────────────────
# Builder
# ─────────────────────────────────────────────────────────────────────

def _build_preprocessor(num_cols, cat_cols):
    """Internal builder for both preprocessor variants."""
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
    ], remainder='drop')
    return preprocessor

# ─────────────────────────────────────────────────────────────────────
# Model B: Pure Physics (December forecasting)
# ─────────────────────────────────────────────────────────────────────

def get_preprocessor():
    """
    Physics-only preprocessor. No market_index, no quote_signal.
    Used for Model B (December predictions where market_index is unknown).
    """
    num_cols = BASE_NUM_COLS
    cat_cols = CAT_COLS
    return _build_preprocessor(num_cols, cat_cols), num_cols, cat_cols

# ─────────────────────────────────────────────────────────────────────
# Model A: Full Market (Validation predictions)
# ─────────────────────────────────────────────────────────────────────

def get_preprocessor_full():
    """
    Full-market preprocessor. Includes market_index and the killer
    market_index × distance interaction feature (0.885 correlation).
    Used for Model A (Validation predictions where market_index is known).
    """
    num_cols = BASE_NUM_COLS + MARKET_NUM_COLS
    cat_cols = CAT_COLS
    return _build_preprocessor(num_cols, cat_cols), num_cols, cat_cols

# ─────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────

def get_feature_names(preprocessor, num_cols, cat_cols):
    """Extracts feature names post-transformation."""
    cat_names = preprocessor.named_transformers_['cat']\
        .named_steps['onehot'].get_feature_names_out(cat_cols)
    return num_cols + list(cat_names)
