"""
Enhanced Model Architecture (v2)
=================================
Stacking Ensemble:
  Layer 1: XGBoost + LightGBM + RandomForest (trained independently)
  Layer 2: Ridge Regression meta-learner combines predictions
Plus: PyTorch CropYieldNet on CUDA for deep learning comparison
Optuna: Hyperparameter tuning for XGBoost
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
import time
import json


# ============================================================================
# 1. OPTUNA HYPERPARAMETER TUNING
# ============================================================================

def tune_xgboost_optuna(X_train, y_train, X_val, y_val, n_trials=30):
    """Use Optuna to find optimal XGBoost hyperparameters."""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("   Optuna not installed, using default hyperparameters")
        return None

    print(f"   Running Optuna ({n_trials} trials)...")

    def objective(trial):
        params = {
            "n_estimators": 2000,
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "tree_method": "hist",
            "early_stopping_rounds": 30,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        pred = model.predict(X_val)
        return np.sqrt(mean_squared_error(y_val, pred))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    print(f"   Best RMSE: {study.best_value:.4f}")
    print(f"   Best params: {study.best_params}")
    return study.best_params


# ============================================================================
# 2. STACKING ENSEMBLE
# ============================================================================

def train_stacking_ensemble(X_train, y_train, X_val, y_val, artifacts_dir="models",
                             tune=True):
    """Train a 3-model stacking ensemble with Ridge meta-learner."""
    os.makedirs(artifacts_dir, exist_ok=True)
    print("\n" + "="*55)
    print("  STACKING ENSEMBLE TRAINING")
    print("="*55)

    # ─── Model 1: XGBoost (with optional Optuna tuning) ────────────────
    print("\n[1/3] XGBoost...")
    if tune:
        best_params = tune_xgboost_optuna(X_train, y_train, X_val, y_val, n_trials=30)
    else:
        best_params = None

    xgb_params = {
        "n_estimators": 2000,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "tree_method": "hist",
        "early_stopping_rounds": 30,
    }
    if best_params:
        xgb_params.update(best_params)

    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)
    joblib.dump(xgb_model, os.path.join(artifacts_dir, "xgboost_model.joblib"))
    print(f"   XGBoost rounds used: {xgb_model.best_iteration}")

    # ─── Model 2: LightGBM ─────────────────────────────────────────────
    print("\n[2/3] LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=1500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=10,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=-1,
    )
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(30, verbose=True), lgb.log_evaluation(50)]
    )
    joblib.dump(lgb_model, os.path.join(artifacts_dir, "lightgbm_model.joblib"))

    # ─── Model 3: Random Forest ────────────────────────────────────────
    print("\n[3/3] Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=500,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, os.path.join(artifacts_dir, "randomforest_model.joblib"))
    print("   RF trained")

    # ─── Meta-Learner: Ridge Regression on OOF predictions ─────────────
    print("\n[Meta] Training Ridge meta-learner on validation predictions...")
    meta_features_val = np.column_stack([
        xgb_model.predict(X_val),
        lgb_model.predict(X_val),
        rf_model.predict(X_val),
    ])

    meta_model = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])
    meta_model.fit(meta_features_val, y_val)
    joblib.dump(meta_model, os.path.join(artifacts_dir, "meta_model.joblib"))

    print(f"   Meta weights: XGB={meta_model.coef_[0]:.3f}, LGB={meta_model.coef_[1]:.3f}, RF={meta_model.coef_[2]:.3f}")
    print(f"   Meta alpha: {meta_model.alpha_}")

    models = {
        "xgboost": xgb_model,
        "lightgbm": lgb_model,
        "randomforest": rf_model,
        "meta": meta_model,
    }

    return models


def predict_ensemble(models, X):
    """Get stacking ensemble prediction."""
    meta_features = np.column_stack([
        models["xgboost"].predict(X),
        models["lightgbm"].predict(X),
        models["randomforest"].predict(X),
    ])
    return models["meta"].predict(meta_features)


def predict_with_confidence(models, X, n_trees_xgb=None):
    """Get prediction with confidence interval from ensemble disagreement."""
    preds = np.column_stack([
        models["xgboost"].predict(X),
        models["lightgbm"].predict(X),
        models["randomforest"].predict(X),
    ])
    ensemble_pred = models["meta"].predict(preds)
    std = preds.std(axis=1)  # disagreement between models

    return {
        "prediction": ensemble_pred,
        "lower_bound": ensemble_pred - 1.96 * std,
        "upper_bound": ensemble_pred + 1.96 * std,
        "confidence_std": std,
    }


# ============================================================================
# 3. PYTORCH DEEP NETWORK (CUDA)
# ============================================================================

class CropYieldNet(nn.Module):
    """Deep neural network with residual connections for crop yield prediction."""
    def __init__(self, input_dim, hidden_dims=[512, 256, 128, 64]):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dims[0])
        self.bn_input = nn.BatchNorm1d(hidden_dims[0])

        self.blocks = nn.ModuleList()
        self.residuals = nn.ModuleList()
        for i in range(len(hidden_dims) - 1):
            block = nn.Sequential(
                nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                nn.BatchNorm1d(hidden_dims[i + 1]),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.blocks.append(block)
            # Residual projection if dimensions differ
            if hidden_dims[i] != hidden_dims[i + 1]:
                self.residuals.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            else:
                self.residuals.append(nn.Identity())

        self.output = nn.Linear(hidden_dims[-1], 1)
        self.relu = nn.GELU()
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        x = self.relu(self.bn_input(self.input_proj(x)))
        x = self.dropout(x)
        for block, res in zip(self.blocks, self.residuals):
            identity = res(x)
            x = block(x) + identity  # Residual connection
        return self.output(x).squeeze(-1)


def train_pytorch_model(X_train, y_train, X_val, y_val, artifacts_dir="models",
                        epochs=150, batch_size=256, lr=1e-3):
    """Train PyTorch model on CUDA GPU."""
    os.makedirs(artifacts_dir, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n   GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
    else:
        device = torch.device("cpu")
        print("\n   No GPU detected, using CPU")

    print(f"   Training CropYieldNet on {device}...")

    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = CropYieldNet(input_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.HuberLoss(delta=1.0)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {param_count:,}")

    best_val_loss = float('inf')
    patience, patience_counter = 20, 0
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1:3d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(artifacts_dir, "pytorch_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"   Early stopping at epoch {epoch+1}")
                break

    elapsed = time.time() - start_time
    print(f"   Training time: {elapsed:.1f}s | Best val loss: {best_val_loss:.4f}")

    model.load_state_dict(torch.load(os.path.join(artifacts_dir, "pytorch_model.pt"), weights_only=True))
    return model, device


# ============================================================================
# 4. EVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test, model_name="Model", device=None,
                   is_ensemble=False, models_dict=None):
    """Evaluate model and return metrics."""
    print(f"\n   {model_name} -- Test Set Evaluation")
    print("   " + "-" * 40)

    if is_ensemble and models_dict:
        y_pred = predict_ensemble(models_dict, X_test)
    elif isinstance(model, nn.Module):
        model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(np.array(X_test)).to(device)
            y_pred = model(X_t).cpu().numpy()
    else:
        y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100

    print(f"   MAE:  {mae:.4f} tons/ha")
    print(f"   RMSE: {rmse:.4f} tons/ha")
    print(f"   R2:   {r2:.4f}")
    print(f"   MAPE: {mape:.2f}%")

    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape, "predictions": y_pred}
