"""
SHAP Explainability Module (v2)
================================
Generates SHAP analysis on the XGBoost model from the ensemble.
Produces feature importance bar chart, beeswarm plot, and JSON data.
"""

import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import os


# Pretty feature names for display
FEATURE_DISPLAY = {
    "Temperature_C": "Temperature (C)",
    "Rainfall_mm": "Rainfall (mm)",
    "Humidity_pct": "Humidity (%)",
    "Solar_Radiation_Wm2": "Solar Radiation",
    "Wind_Speed_ms": "Wind Speed (m/s)",
    "Evapotranspiration_mm": "Evapotranspiration (mm)",
    "Soil_Moisture_pct": "Soil Moisture (%)",
    "Soil_pH": "Soil pH",
    "Organic_Matter_pct": "Organic Matter (%)",
    "Nitrogen_kg_ha": "Nitrogen (kg/ha)",
    "Phosphorus_kg_ha": "Phosphorus (kg/ha)",
    "Potassium_kg_ha": "Potassium (kg/ha)",
    "Fertilizer_Used": "Fertilizer Used",
    "Irrigation_Used": "Irrigation Used",
    "Crop_Rotation": "Crop Rotation",
    "Days_to_Harvest": "Days to Harvest",
    "Sowing_DOY": "Sowing Day of Year",
    "Elevation_m": "Elevation (m)",
    "Groundwater_Depth_m": "Groundwater Depth (m)",
    "Pest_Pressure_Index": "Pest Pressure",
    "GDD": "Growing Degree Days",
    "Growth_Stage": "Growth Stage",
    "Rainfall_Lag1": "Rainfall (prev month)",
    "Rainfall_Lag2": "Rainfall (2 months ago)",
    "Temp_Lag1": "Temp (prev month)",
    "Temp_Anomaly": "Temperature Anomaly",
    "Prev_Season_Yield": "Previous Season Yield",
    "Region_encoded": "Region",
    "Crop_encoded": "Crop",
    "Season_encoded": "Season",
    "Soil_Type_encoded": "Soil Type",
    "Region_target_enc": "Region (target enc)",
    "Crop_target_enc": "Crop (target enc)",
    "Season_target_enc": "Season (target enc)",
    "Soil_Type_target_enc": "Soil Type (target enc)",
    "Temp_Rain_Interaction": "Temp x Rainfall",
    "NPK_Balance": "NPK Balance",
    "Heat_Stress": "Heat Stress",
    "Moisture_Index": "Moisture Index",
    "Water_Balance": "Water Balance",
    "Drought_Index": "Drought Index",
    "Wind_Rain_Interaction": "Wind x Rainfall",
}


def generate_shap_analysis(model, X_test, feature_names, output_dir="models",
                            max_samples=500):
    """Generate SHAP analysis with plots and JSON data."""
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Convert DataFrame to numpy if needed
    X_arr = np.array(X_test)

    print("   Computing SHAP values...")
    explainer = shap.TreeExplainer(model)

    # Sample if too large
    if len(X_arr) > max_samples:
        idx = np.random.choice(len(X_arr), max_samples, replace=False)
        X_sample = X_arr[idx]
    else:
        X_sample = X_arr

    shap_values = explainer.shap_values(X_sample)

    # Mean absolute SHAP importance
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_order = np.argsort(mean_abs_shap)[::-1]

    # Display names
    display_names = [FEATURE_DISPLAY.get(f, f) for f in feature_names]

    # ─── Bar Chart (Top 15) ─────────────────────────────────────────
    top_n = min(15, len(feature_names))
    top_idx = importance_order[:top_n]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))[::-1]
    bars = ax.barh(range(top_n), mean_abs_shap[top_idx][::-1], color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([display_names[i] for i in top_idx][::-1], fontsize=10)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
    ax.set_title("Top Feature Importance (SHAP)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "shap_importance_bar.png"), dpi=150)
    plt.close()

    # ─── Beeswarm Plot ──────────────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values[:, top_idx], X_sample[:, top_idx],
            feature_names=[display_names[i] for i in top_idx],
            show=False, max_display=top_n
        )
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "shap_summary.png"), dpi=150)
        plt.close()
    except Exception as e:
        print(f"   Warning: Beeswarm plot failed: {e}")

    # ─── JSON Data ──────────────────────────────────────────────────
    shap_data = []
    for idx in importance_order:
        shap_data.append({
            "feature": display_names[idx],
            "raw_feature": feature_names[idx],
            "importance": round(float(mean_abs_shap[idx]), 4),
        })

    json_path = os.path.join(output_dir, "shap_importance.json")
    with open(json_path, "w") as f:
        json.dump(shap_data, f, indent=2)

    print(f"   SHAP analysis saved:")
    print(f"     Bar chart: {os.path.join(plots_dir, 'shap_importance_bar.png')}")
    print(f"     JSON:      {json_path}")
    print(f"   Top 5 features:")
    for i in range(min(5, len(shap_data))):
        print(f"     {i+1}. {shap_data[i]['feature']}: {shap_data[i]['importance']:.4f}")

    return shap_data
