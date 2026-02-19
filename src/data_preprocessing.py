"""
Enhanced Data Preprocessing Pipeline (v2)
==========================================
Handles 30+ features, target encoding, lag features,
and produces train/val/test splits for the stacking ensemble.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os


TARGET_COL = "Yield_tons_per_hectare"
CATEGORICAL_COLS = ["Region", "Crop", "Season", "Soil_Type"]


def load_and_preprocess(data_path, artifacts_dir="models"):
    """Full preprocessing pipeline with target encoding and lag features."""
    os.makedirs(artifacts_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    df = df.dropna()

    # ─── Target Encoding for categoricals ───────────────────────────────
    # Store both label encoding (for prediction) and target encoding (as feature)
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[f"{col}_encoded"] = le.fit_transform(df[col])
        encoders[col] = le
        print(f"   Encoded {col}: {list(le.classes_)}")

    # Target encoding: mean yield per category (smoothed)
    target_encodings = {}
    global_mean = df[TARGET_COL].mean()
    for col in CATEGORICAL_COLS:
        means = df.groupby(col)[TARGET_COL].agg(["mean", "count"])
        smoothing = 10  # Bayesian smoothing factor
        smooth_mean = (means["count"] * means["mean"] + smoothing * global_mean) / (means["count"] + smoothing)
        target_encodings[col] = smooth_mean.to_dict()
        df[f"{col}_target_enc"] = df[col].map(smooth_mean)

    joblib.dump(encoders, os.path.join(artifacts_dir, "label_encoders.joblib"))
    joblib.dump(target_encodings, os.path.join(artifacts_dir, "target_encodings.joblib"))

    # ─── Feature Engineering ────────────────────────────────────────────
    df["Temp_Rain_Interaction"] = df["Temperature_C"] * df["Rainfall_mm"] / 1000
    df["NPK_Balance"] = (df["Nitrogen_kg_ha"] / (df["Phosphorus_kg_ha"] + 1)) * \
                        (df["Potassium_kg_ha"] / (df["Phosphorus_kg_ha"] + 1))
    df["Heat_Stress"] = np.maximum(0, df["Temperature_C"] - 35)
    df["Moisture_Index"] = df["Soil_Moisture_pct"] * df["Humidity_pct"] / 100
    df["Water_Balance"] = df["Rainfall_mm"] - df["Evapotranspiration_mm"] * 30  # monthly balance
    df["Drought_Index"] = np.maximum(0, df["Evapotranspiration_mm"] * 30 - df["Rainfall_mm"]) / (df["Evapotranspiration_mm"] * 30 + 1)
    df["Wind_Rain_Interaction"] = df["Wind_Speed_ms"] * df["Rainfall_mm"] / 100

    # ─── Define final feature set ───────────────────────────────────────
    feature_names = [
        # Base features
        "Year", "Month", "Temperature_C", "Rainfall_mm", "Humidity_pct",
        "Solar_Radiation_Wm2", "Wind_Speed_ms", "Evapotranspiration_mm",
        "Soil_Moisture_pct", "Soil_pH", "Organic_Matter_pct",
        "Nitrogen_kg_ha", "Phosphorus_kg_ha", "Potassium_kg_ha",
        "Fertilizer_Used", "Irrigation_Used", "Crop_Rotation",
        "Days_to_Harvest", "Sowing_DOY",
        # New features
        "Elevation_m", "Groundwater_Depth_m", "Pest_Pressure_Index",
        "GDD", "Growth_Stage",
        # Lag features
        "Rainfall_Lag1", "Rainfall_Lag2", "Temp_Lag1",
        "Temp_Anomaly", "Prev_Season_Yield",
        # Label encoded
        "Region_encoded", "Crop_encoded", "Season_encoded", "Soil_Type_encoded",
        # Target encoded
        "Region_target_enc", "Crop_target_enc", "Season_target_enc", "Soil_Type_target_enc",
        # Engineered
        "Temp_Rain_Interaction", "NPK_Balance", "Heat_Stress",
        "Moisture_Index", "Water_Balance", "Drought_Index", "Wind_Rain_Interaction",
    ]

    X = df[feature_names]  # Keep as DataFrame so tree models get feature names
    y = df[TARGET_COL].values

    # ─── Time-based Split ───────────────────────────────────────────────
    train_mask = df["Year"] <= 2019
    val_mask = (df["Year"] >= 2020) & (df["Year"] <= 2022)
    test_mask = df["Year"] >= 2023

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # ─── Scale Features (for PyTorch) ───────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(artifacts_dir, "scaler.joblib"))

    print(f"\nPreprocessing complete:")
    print(f"   Train: {X_train.shape[0]} samples")
    print(f"   Val:   {X_val.shape[0]} samples")
    print(f"   Test:  {X_test.shape[0]} samples")
    print(f"   Features: {len(feature_names)}")

    return (X_train_scaled, X_val_scaled, X_test_scaled,
            X_train, X_val, X_test,  # DataFrames with feature names for tree models
            y_train, y_val, y_test,
            feature_names, encoders, scaler, df, target_encodings)

