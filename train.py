"""
Enhanced Training Pipeline (v2)
================================
Orchestrates:
1. Dataset generation (18K+ rows, 30+ features)
2. Preprocessing with target encoding
3. Stacking ensemble (XGBoost + LightGBM + RF + Ridge meta)
4. Optuna hyperparameter tuning
5. PyTorch CropYieldNet on CUDA
6. SHAP analysis on XGBoost
7. Saves training report
"""

import os
import sys
import json
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.makedirs(os.path.join(BASE, "models", "plots"), exist_ok=True)


def main():
    print("=" * 60)
    print("  CropVision AI — Enhanced Training Pipeline v2")
    print("  Stacking Ensemble + Optuna + CUDA + SHAP")
    print("=" * 60)

    # ── Step 1: Generate Dataset ──────────────────────────────────────
    data_path = os.path.join(BASE, "data", "crop_yield_dataset.csv")
    if not os.path.exists(data_path) or True:  # Always regenerate for new features
        print("\n[Step 1] Generating enhanced dataset...")
        from data.generate_dataset import generate_dataset
        generate_dataset()
    print(f"   Dataset: {data_path}")

    # ── Step 2: Preprocessing ─────────────────────────────────────────
    print("\n[Step 2] Preprocessing data...")
    from src.data_preprocessing import load_and_preprocess
    (X_train_s, X_val_s, X_test_s,
     X_train, X_val, X_test,
     y_train, y_val, y_test,
     feature_names, encoders, scaler, df, target_encodings) = load_and_preprocess(
        data_path, artifacts_dir=os.path.join(BASE, "models")
    )

    # ── Step 3: Stacking Ensemble ─────────────────────────────────────
    print("\n[Step 3] Training stacking ensemble...")
    from src.model import train_stacking_ensemble, evaluate_model, predict_ensemble
    models = train_stacking_ensemble(
        X_train, y_train, X_val, y_val,
        artifacts_dir=os.path.join(BASE, "models"),
        tune=True  # Enable Optuna
    )

    # Evaluate ensemble
    ensemble_metrics = evaluate_model(
        None, X_test, y_test, model_name="Stacking Ensemble",
        is_ensemble=True, models_dict=models
    )

    # Evaluate individual models
    xgb_metrics = evaluate_model(models["xgboost"], X_test, y_test, model_name="XGBoost")
    lgb_metrics = evaluate_model(models["lightgbm"], X_test, y_test, model_name="LightGBM")
    rf_metrics = evaluate_model(models["randomforest"], X_test, y_test, model_name="RandomForest")

    # ── Step 4: PyTorch on CUDA ───────────────────────────────────────
    print("\n[Step 4] Training PyTorch CropYieldNet...")
    from src.model import train_pytorch_model
    pytorch_model, device = train_pytorch_model(
        X_train_s, y_train, X_val_s, y_val,
        artifacts_dir=os.path.join(BASE, "models"),
        epochs=150, batch_size=256, lr=1e-3,
    )
    pytorch_metrics = evaluate_model(
        pytorch_model, X_test_s, y_test,
        model_name="PyTorch CropYieldNet", device=device
    )

    # ── Step 5: SHAP Analysis ─────────────────────────────────────────
    print("\n[Step 5] SHAP explainability analysis...")
    from src.explainability import generate_shap_analysis
    shap_data = generate_shap_analysis(
        models["xgboost"], X_test, feature_names,
        output_dir=os.path.join(BASE, "models")
    )

    # ── Step 6: Save Report ───────────────────────────────────────────
    def clean_metrics(m):
        return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                for k, v in m.items() if k != "predictions"}

    report = {
        "dataset": {
            "total_samples": len(df),
            "train_samples": len(y_train),
            "val_samples": len(y_val),
            "test_samples": len(y_test),
            "features": len(feature_names),
            "crops": sorted(df["Crop"].unique().tolist()),
            "regions": sorted(df["Region"].unique().tolist()),
            "year_range": f"{df['Year'].min()}-{df['Year'].max()}",
            "feature_names": feature_names,
        },
        "ensemble_metrics": clean_metrics(ensemble_metrics),
        "xgboost_metrics": clean_metrics(xgb_metrics),
        "lightgbm_metrics": clean_metrics(lgb_metrics),
        "randomforest_metrics": clean_metrics(rf_metrics),
        "pytorch_metrics": clean_metrics(pytorch_metrics),
        "meta_weights": {
            "xgboost": round(float(models["meta"].coef_[0]), 4),
            "lightgbm": round(float(models["meta"].coef_[1]), 4),
            "randomforest": round(float(models["meta"].coef_[2]), 4),
        },
        "shap_top_features": shap_data[:10] if shap_data else [],
    }

    report_path = os.path.join(BASE, "models", "training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\n  Results:")
    print(f"    Ensemble R2:  {ensemble_metrics['r2']:.4f}")
    print(f"    XGBoost R2:   {xgb_metrics['r2']:.4f}")
    print(f"    LightGBM R2:  {lgb_metrics['r2']:.4f}")
    print(f"    RF R2:        {rf_metrics['r2']:.4f}")
    print(f"    PyTorch R2:   {pytorch_metrics['r2']:.4f}")
    print(f"\n  Run 'python app.py' to start the dashboard!")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
