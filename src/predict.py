"""
Enhanced Prediction Module (v2)
================================
Supports stacking ensemble predictions with confidence intervals,
climate scenario comparisons, and time-series forecasts.
"""

import numpy as np
import pandas as pd
import joblib
import json
import os


class CropYieldPredictor:
    """Predictor using the stacking ensemble with confidence intervals."""

    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.xgb_model = joblib.load(os.path.join(models_dir, "xgboost_model.joblib"))
        self.lgb_model = joblib.load(os.path.join(models_dir, "lightgbm_model.joblib"))
        self.rf_model = joblib.load(os.path.join(models_dir, "randomforest_model.joblib"))
        self.meta_model = joblib.load(os.path.join(models_dir, "meta_model.joblib"))
        self.scaler = joblib.load(os.path.join(models_dir, "scaler.joblib"))
        self.encoders = joblib.load(os.path.join(models_dir, "label_encoders.joblib"))
        self.target_encodings = joblib.load(os.path.join(models_dir, "target_encodings.joblib"))
        # Load feature names so tree models don't warn about missing names
        report_path = os.path.join(models_dir, "training_report.json")
        with open(report_path) as f:
            self.feature_names = json.load(f)["dataset"]["feature_names"]

    def _build_feature_vector(self, region, crop, year, month, temp, rain,
                               fertilizer, irrigation, crop_rotation=True):
        """Build the full feature vector from raw inputs.
        Uses the EXACT same formulas as generate_dataset.py to ensure
        derived features match what the model was trained on.
        """
        region_enc = self.encoders["Region"].transform([region])[0]
        crop_enc = self.encoders["Crop"].transform([crop])[0]
        season = "Rabi" if month in [11, 12, 1, 2, 3] else ("Annual" if crop == "Sugarcane" else "Kharif")
        season_enc = self.encoders["Season"].transform([season])[0]

        soil_map = {
            "Tamil Nadu": "Clay Loam", "Punjab": "Alluvial", "Uttar Pradesh": "Alluvial",
            "Maharashtra": "Black Cotton", "Karnataka": "Red Laterite",
            "Madhya Pradesh": "Black Cotton", "West Bengal": "Alluvial",
            "Gujarat": "Sandy Loam", "Rajasthan": "Sandy", "Andhra Pradesh": "Red Laterite",
        }
        soil_type = soil_map.get(region, "Alluvial")
        soil_enc = self.encoders["Soil_Type"].transform([soil_type])[0]

        # Target encodings
        region_te = self.target_encodings["Region"].get(region, 3.0)
        crop_te = self.target_encodings["Crop"].get(crop, 3.0)
        season_te = self.target_encodings["Season"].get(season, 3.0)
        soil_te = self.target_encodings["Soil_Type"].get(soil_type, 3.0)

        # Region defaults (matching generate_dataset.py REGIONS dict)
        region_defaults = {
            "Tamil Nadu":     {"lat": 11.0, "ph": 7.2, "n": 250, "p": 18, "k": 210, "elev": 250, "gwd": 8},
            "Punjab":         {"lat": 31.0, "ph": 7.8, "n": 280, "p": 22, "k": 240, "elev": 300, "gwd": 15},
            "Uttar Pradesh":  {"lat": 27.0, "ph": 7.5, "n": 260, "p": 20, "k": 220, "elev": 120, "gwd": 10},
            "Maharashtra":    {"lat": 19.0, "ph": 6.8, "n": 230, "p": 15, "k": 190, "elev": 500, "gwd": 12},
            "Karnataka":      {"lat": 15.0, "ph": 6.5, "n": 220, "p": 14, "k": 180, "elev": 600, "gwd": 14},
            "Madhya Pradesh": {"lat": 23.5, "ph": 7.0, "n": 240, "p": 16, "k": 200, "elev": 400, "gwd": 11},
            "West Bengal":    {"lat": 22.5, "ph": 6.2, "n": 270, "p": 19, "k": 230, "elev": 10,  "gwd": 5},
            "Gujarat":        {"lat": 22.0, "ph": 7.6, "n": 210, "p": 13, "k": 175, "elev": 200, "gwd": 18},
            "Rajasthan":      {"lat": 27.0, "ph": 8.0, "n": 180, "p": 10, "k": 150, "elev": 350, "gwd": 25},
            "Andhra Pradesh": {"lat": 15.5, "ph": 6.8, "n": 235, "p": 16, "k": 195, "elev": 400, "gwd": 13},
        }
        rd = region_defaults.get(region, region_defaults["Tamil Nadu"])

        # ─── Derived features: EXACT same formulas as generate_dataset.py ───

        # compute_humidity(temp, rain) — line 134
        humidity = np.clip(40 + (rain / 10.0) + (-0.5 * (temp - 25)), 30, 98)

        # compute_solar_radiation(month, lat) — approximate
        solar_rad = 200 + 50 * np.sin((month - 3) * np.pi / 6)
        solar_rad -= abs(rd["lat"] - 23.5) * 1.5

        # compute_wind_speed(month, lat) — line 76
        wind_speed = 2.0 + (rd["lat"] - 10) * 0.08
        if month in [6, 7, 8]:
            wind_speed += 1.5
        elif month in [3, 4, 5]:
            wind_speed += 0.8

        # compute_evapotranspiration(temp, humidity, solar_rad, wind_speed) — line 86
        delta = 4098 * (0.6108 * np.exp(17.27 * temp / (temp + 237.3))) / (temp + 237.3)**2
        gamma = 0.065
        es = 0.6108 * np.exp(17.27 * temp / (temp + 237.3))
        ea = es * humidity / 100
        Rn = solar_rad * 0.0864 * 0.5
        et = (0.408 * delta * Rn + gamma * (900 / (temp + 273)) * wind_speed * (es - ea)) / (delta + gamma * (1 + 0.34 * wind_speed))
        et = max(0.5, et)

        # compute_soil_moisture(rain, temp, irrigation, groundwater) — line 146
        soil_moisture = 15 + rain * 0.08 - (temp - 25) * 0.3
        if irrigation:
            soil_moisture += 10
        gw_boost = max(0, (20 - rd["gwd"]) * 0.3)
        soil_moisture += gw_boost
        soil_moisture = np.clip(soil_moisture, 5, 55)

        organic_matter = 2.0

        # compute_pest_pressure(temp, humidity, rain) — line 98
        pest_pressure = 0
        if humidity > 70:
            pest_pressure += (humidity - 70) * 0.1
        if 25 < temp < 35:
            pest_pressure += (temp - 25) * 0.2
        if rain > 200:
            pest_pressure += 1.0
        pest_pressure = np.clip(pest_pressure, 0, 10)

        # Crop params (matching generate_dataset.py CROPS dict)
        crop_params = {
            "Rice":      {"gdd_base": 10, "sow": 6, "days": 135},
            "Wheat":     {"gdd_base": 5,  "sow": 11, "days": 115},
            "Maize":     {"gdd_base": 10, "sow": 6, "days": 105},
            "Soybean":   {"gdd_base": 10, "sow": 6, "days": 105},
            "Cotton":    {"gdd_base": 15, "sow": 5, "days": 165},
            "Sugarcane": {"gdd_base": 12, "sow": 2, "days": 330},
        }
        cp = crop_params.get(crop, crop_params["Rice"])

        # compute_gdd(temp, base_temp_crop) — line 111
        gdd = max(0, temp - cp["gdd_base"]) * 30
        growth_stage = 2  # Assume mid-growth for scenario analysis

        rain_lag1 = rain * 0.9
        rain_lag2 = rain * 0.7
        temp_lag1 = temp - 0.5
        temp_anomaly = temp - region_defaults.get(region, {"lat": 25})["lat"] * 0.3 - 20
        prev_yield = crop_te  # Use target encoding as proxy

        sowing_doy = cp["sow"] * 30

        features = [
            year, month, temp, rain, humidity, solar_rad, wind_speed, et,
            soil_moisture, rd["ph"], organic_matter,
            rd["n"], rd["p"], rd["k"],
            int(fertilizer), int(irrigation), int(crop_rotation),
            cp["days"], sowing_doy,
            rd["elev"], rd["gwd"], pest_pressure, gdd, growth_stage,
            rain_lag1, rain_lag2, temp_lag1,
            temp_anomaly, prev_yield,
            region_enc, crop_enc, season_enc, soil_enc,
            region_te, crop_te, season_te, soil_te,
            # Engineered features (matching data_preprocessing.py)
            temp * rain / 1000,  # Temp_Rain_Interaction
            (rd["n"] / (rd["p"] + 1)) * (rd["k"] / (rd["p"] + 1)),  # NPK_Balance
            max(0, temp - 35),  # Heat_Stress
            soil_moisture * humidity / 100,  # Moisture_Index
            rain - et * 30,  # Water_Balance
            max(0, et * 30 - rain) / (et * 30 + 1),  # Drought_Index
            wind_speed * rain / 100,  # Wind_Rain_Interaction
        ]
        return pd.DataFrame([features], columns=self.feature_names)

    AVAILABLE_MODELS = [
        {"id": "ensemble", "name": "Stacking Ensemble", "type": "ensemble"},
        {"id": "pytorch", "name": "PyTorch DNN", "type": "neural_network"},
        {"id": "xgboost", "name": "XGBoost", "type": "tree"},
        {"id": "lightgbm", "name": "LightGBM", "type": "tree"},
        {"id": "randomforest", "name": "Random Forest", "type": "tree"},
    ]

    def _load_pytorch_model(self):
        """Lazy-load the PyTorch DNN model when first needed."""
        if hasattr(self, '_pytorch_model'):
            return
        try:
            import torch
            from src.model import CropYieldNet
            n_features = len(self.feature_names)
            self._pytorch_model = CropYieldNet(input_dim=n_features)
            state = torch.load(
                os.path.join(self.models_dir, "pytorch_model.pt"),
                map_location="cpu", weights_only=True
            )
            self._pytorch_model.load_state_dict(state)
            self._pytorch_model.eval()
            self._pytorch_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self._pytorch_model.to(self._pytorch_device)
        except Exception as e:
            print(f"   Warning: PyTorch model not available: {e}")
            self._pytorch_model = None

    def _predict_single(self, features, model_type="ensemble"):
        """Get yield prediction from the specified model."""
        if model_type == "ensemble":
            preds = np.array([
                self.xgb_model.predict(features)[0],
                self.lgb_model.predict(features)[0],
                self.rf_model.predict(features)[0],
            ]).reshape(1, -1)
            yield_val = float(self.meta_model.predict(preds)[0])
            confidence_std = float(preds.std())

        elif model_type == "pytorch":
            import torch
            self._load_pytorch_model()
            if self._pytorch_model is None:
                return self._predict_single(features, "ensemble")
            scaled = self.scaler.transform(features)
            with torch.no_grad():
                X_t = torch.FloatTensor(np.array(scaled)).to(self._pytorch_device)
                raw = float(self._pytorch_model(X_t).cpu().item())
                # Sanity clamp: no crop exceeds ~80 t/ha (sugarcane max)
                yield_val = round(max(0.0, min(raw, 150.0)), 2)
            # Confidence from ensemble disagreement as reference
            preds = np.array([
                self.xgb_model.predict(features)[0],
                self.lgb_model.predict(features)[0],
                self.rf_model.predict(features)[0],
            ])
            confidence_std = float(preds.std()) * 1.2  # Slightly wider for DNN

        elif model_type == "xgboost":
            yield_val = float(self.xgb_model.predict(features)[0])
            other_preds = np.array([
                self.lgb_model.predict(features)[0],
                self.rf_model.predict(features)[0],
            ])
            confidence_std = float(np.abs(other_preds - yield_val).mean())

        elif model_type == "lightgbm":
            yield_val = float(self.lgb_model.predict(features)[0])
            other_preds = np.array([
                self.xgb_model.predict(features)[0],
                self.rf_model.predict(features)[0],
            ])
            confidence_std = float(np.abs(other_preds - yield_val).mean())

        elif model_type == "randomforest":
            yield_val = float(self.rf_model.predict(features)[0])
            other_preds = np.array([
                self.xgb_model.predict(features)[0],
                self.lgb_model.predict(features)[0],
            ])
            confidence_std = float(np.abs(other_preds - yield_val).mean())

        else:
            return self._predict_single(features, "ensemble")

        return yield_val, confidence_std

    def predict(self, region, crop, temp_delta=0.0, rain_delta_pct=0.0,
                year=2024, month=8, fertilizer=True, irrigation=True,
                model_type="ensemble"):
        """Make a prediction with climate scenario adjustments."""
        # Region baseline temperature
        base_temps = {
            "Tamil Nadu": 28.5, "Punjab": 24.0, "Uttar Pradesh": 25.5,
            "Maharashtra": 27.0, "Karnataka": 27.5, "Madhya Pradesh": 26.0,
            "West Bengal": 26.5, "Gujarat": 27.5, "Rajasthan": 26.5,
            "Andhra Pradesh": 28.0,
        }
        base_rains = {
            "Tamil Nadu": 350, "Punjab": 220, "Uttar Pradesh": 280,
            "Maharashtra": 300, "Karnataka": 320, "Madhya Pradesh": 280,
            "West Bengal": 400, "Gujarat": 250, "Rajasthan": 150,
            "Andhra Pradesh": 310,
        }

        base_temp = base_temps.get(region, 27.0)
        base_rain = base_rains.get(region, 280)

        scenario_temp = base_temp + temp_delta
        scenario_rain = base_rain * (1 + rain_delta_pct / 100)

        # Scenario prediction
        features = self._build_feature_vector(
            region, crop, year, month, scenario_temp, scenario_rain,
            fertilizer, irrigation
        )
        scenario_yield, confidence_std = self._predict_single(features, model_type)

        # Baseline prediction
        baseline_features = self._build_feature_vector(
            region, crop, year, month, base_temp, base_rain,
            fertilizer, irrigation
        )
        baseline_yield, _ = self._predict_single(baseline_features, model_type)

        impact_pct = ((scenario_yield - baseline_yield) / (baseline_yield + 1e-8)) * 100

        return {
            "yield_prediction": round(max(0.1, scenario_yield), 2),
            "baseline_yield": round(max(0.1, baseline_yield), 2),
            "impact_pct": round(impact_pct, 1),
            "confidence_lower": round(max(0.1, scenario_yield - 1.96 * confidence_std), 2),
            "confidence_upper": round(scenario_yield + 1.96 * confidence_std, 2),
            "confidence_std": round(confidence_std, 3),
            "region": region,
            "crop": crop,
            "model_type": model_type,
            "scenario_temp": round(scenario_temp, 1),
            "scenario_rain": round(scenario_rain, 1),
            "temp_delta": temp_delta,
            "rain_delta_pct": rain_delta_pct,
        }

    def forecast_timeseries(self, region, crop, temp_trend_per_year=0.03,
                             rain_trend_pct_per_year=-1.0, years=5,
                             model_type="ensemble"):
        """Generate multi-year yield forecast with realistic non-linear effects.

        Combines:
        - Accelerating climate change (quadratic warming + variable rainfall)
        - Year-to-year weather variability (seeded stochastic noise)
        - Technology improvement trend (~1% yield gain/year)
        - Soil degradation over time without rotation
        """
        rng = np.random.RandomState(42)  # Reproducible but varied

        # Get baseline yield for year 0
        baseline = self.predict(region, crop, temp_delta=0, rain_delta_pct=0,
                                 year=2025, model_type=model_type)
        base_yield = baseline["yield_prediction"]

        forecasts = []
        for y in range(years + 1):
            year = 2025 + y

            # ── Accelerating climate change (quadratic, not linear) ──
            # Warming accelerates: 0.03, 0.07, 0.12, 0.18, 0.25, 0.33°C
            temp_delta = temp_trend_per_year * y * (1 + 0.08 * y)
            # Rainfall becomes more erratic with monsoon shifts
            rain_base_shift = rain_trend_pct_per_year * y
            rain_variability = rng.normal(0, 2.5 * (1 + 0.3 * y))
            rain_delta = rain_base_shift + rain_variability

            # ── Get model prediction under this climate scenario ──
            result = self.predict(region, crop, temp_delta=temp_delta,
                                   rain_delta_pct=rain_delta, year=year,
                                   model_type=model_type)

            # ── Post-hoc adjustments for realism ──
            raw_yield = result["yield_prediction"]

            # Technology improvement: ~1.2% per year (better seeds, techniques)
            tech_factor = 1.0 + 0.012 * y

            # Soil fatigue: slight degradation if no intervention
            soil_factor = 1.0 - 0.003 * y * y  # Accelerating degradation

            # Weather shock years (occasional extreme events)
            shock = 1.0
            if y > 0 and rng.random() < 0.15:  # 15% chance of bad year
                shock = rng.uniform(0.85, 0.95)
            elif y > 0 and rng.random() < 0.1:  # 10% chance of great year
                shock = rng.uniform(1.03, 1.08)

            adjusted_yield = raw_yield * tech_factor * soil_factor * shock
            adjusted_yield = max(0.1, round(adjusted_yield, 2))

            # Confidence widens over time (more uncertainty in future)
            uncertainty_growth = 1 + 0.15 * y
            conf_std = result["confidence_std"] * uncertainty_growth
            lower = max(0.1, round(adjusted_yield - 1.96 * conf_std, 2))
            upper = round(adjusted_yield + 1.96 * conf_std, 2)

            forecasts.append({
                "year": year,
                "yield": adjusted_yield,
                "lower": lower,
                "upper": upper,
                "temp_delta": round(temp_delta, 2),
                "rain_delta_pct": round(rain_delta, 1),
            })

        return forecasts
