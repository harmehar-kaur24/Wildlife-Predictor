"""
features.py
-----------
Feature engineering for the wildlife survival predictor.

Takes the cleaned DataFrame and transforms it into a numeric matrix
that machine learning models can learn from.

Features we create:
    - Age in days (already numeric)
    - Intake month as sin/cos (cyclical — December is close to January)
    - Sex as binary flags (is_male, is_female)
    - Species group as binary flags (one-hot encoded)
    - Is juvenile flag (animals under 90 days old)
    - Is summer flag (June-August — peak wildlife casualty season)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


TARGET = "survived"

# Exactly which columns the model trains on
# Keeping this as a named constant means the rest of the code
# can always reference it — no magic strings scattered around
FEATURE_COLUMNS = [
    "age_days",
    "intake_month_sin",
    "intake_month_cos",
    "is_male",
    "is_juvenile",
    "is_summer",
    "is_pigeon_dove",
    "is_raptor",
    "is_waterfowl",
    "is_other_bird",
    "is_female"
]


def encode_month_cyclically(month_series):
    """
    Convert month (1-12) into two numeric features using sin and cos.

    Formula:
        angle       = 2π × month / 12
        month_sin   = sin(angle)
        month_cos   = cos(angle)

    These two numbers together uniquely identify any month on a circle.

    Args:
        month_series: Series of integers 1-12.

    Returns:
        DataFrame with 'intake_month_sin' and 'intake_month_cos'.
    """
    angle = 2 * np.pi * month_series / 12
    return pd.DataFrame({
        "intake_month_sin": np.sin(angle),
        "intake_month_cos": np.cos(angle),
    }, index=month_series.index)


def engineer_features(df):
    """
    Create all model features from the cleaned DataFrame.

    Args:
        df: Cleaned DataFrame from data_loader.

    Returns:
        DataFrame with all engineered feature columns added.
    """
    df = df.copy()

    # Sex encoding
    df["is_male"]   = (df["sex"] == "Male").astype(int)
    df["is_female"] = (df["sex"] == "Female").astype(int)
    # "Unknown" sex = both flags 0 (the reference category)

    # Life stage
    # Juveniles under 90 days are more fragile but also more numerous
    # in rescue — worth isolating this effect as its own feature
    df["is_juvenile"] = (df["age_days"] < 90).astype(int)

    # Seasonal feature
    # Summer = peak baby season + heat stress + more human activity
    # all of which affect both admission rates and survival
    df["is_summer"] = df["intake_month"].apply(
        lambda m: 1 if m in [6, 7, 8] else 0
    )

    # Species group encoding
    df["is_pigeon_dove"]  = (df["species_group"] == "Pigeon/Dove").astype(int)
    df["is_raptor"]       = (df["species_group"] == "Raptor").astype(int)
    df["is_waterfowl"]    = (df["species_group"] == "Waterfowl").astype(int)
    df["is_other_bird"]   = (df["species_group"] == "Other Bird").astype(int)
    # "Other Wildlife" = all species flags 0 (the reference category)

    # Cyclical month encoding
    month_encoded = encode_month_cyclically(df["intake_month"])
    df["intake_month_sin"] = month_encoded["intake_month_sin"]
    df["intake_month_cos"] = month_encoded["intake_month_cos"]

    return df


def get_feature_matrix(df):
    """
    Extract the feature matrix X and target vector y.

    Args:
        df: DataFrame with engineered features.

    Returns:
        Tuple of (X, y).

    Raises:
        ValueError: If any expected feature columns are missing.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].copy()
    return X, y


def scale_features(X_train, X_test):
    """
    Standardise features to zero mean and unit variance.

    We fit the scaler ONLY on training data, then apply the same
    transformation to test data.

    Why does this matter?
    If we fit on all data, the scaler has 'seen' the test set
    distribution. That means the model indirectly learns from test
    data during training — called data leakage — which gives falsely
    optimistic accuracy scores.

    Args:
        X_train: Training feature matrix.
        X_test:  Test feature matrix.

    Returns:
        (X_train_scaled, X_test_scaled, fitted_scaler)
    """
    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), # learns mean and std from training data
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), # applies same transform to test data
        columns=X_test.columns,
        index=X_test.index
    )

    return X_train_scaled, X_test_scaled, scaler
