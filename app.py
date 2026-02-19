"""
CropVision AI — Flask API Server (v2)
=======================================
Serves the web dashboard and provides REST endpoints for:
- Yield predictions with confidence intervals
- Climate scenario comparisons
- SHAP feature importance
- Regional heatmaps
- Profit calculator
- Time-series forecasts
- Training report
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")
STATIC_DIR = os.path.join(BASE, "static")

app = Flask(__name__, static_folder=STATIC_DIR)
CORS(app)

# ─── Lazy-load predictor ────────────────────────────────────────────
_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from src.predict import CropYieldPredictor
        _predictor = CropYieldPredictor(MODELS_DIR)
    return _predictor


# ─── Static Files ───────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(STATIC_DIR, filename)


# ─── Available Models ───────────────────────────────────────────────
@app.route("/api/models")
def models():
    try:
        pred = get_predictor()
        report_path = os.path.join(MODELS_DIR, "training_report.json")
        with open(report_path) as f:
            report = json.load(f)

        models_list = []
        for m in pred.AVAILABLE_MODELS:
            key = f"{m['id']}_metrics"
            metrics = report.get(key, {})
            models_list.append({
                **m,
                "r2": metrics.get("r2"),
                "mae": metrics.get("mae"),
            })
        return jsonify({"status": "ok", "data": models_list})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Prediction API ─────────────────────────────────────────────────
@app.route("/api/predict")
def predict():
    try:
        pred = get_predictor()
        region = request.args.get("region", "Tamil Nadu")
        crop = request.args.get("crop", "Rice")
        temp_delta = float(request.args.get("temp_delta", 0))
        rain_delta = float(request.args.get("rain_delta", 0))
        fertilizer = int(request.args.get("fertilizer", 1))
        irrigation = int(request.args.get("irrigation", 1))
        year = int(request.args.get("year", 2024))
        month = int(request.args.get("month", 8))
        model = request.args.get("model", "ensemble")

        result = pred.predict(
            region=region, crop=crop,
            temp_delta=temp_delta, rain_delta_pct=rain_delta,
            year=year, month=month,
            fertilizer=bool(fertilizer), irrigation=bool(irrigation),
            model_type=model,
        )
        return jsonify({"status": "ok", "data": result})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Climate Scenarios ──────────────────────────────────────────────
@app.route("/api/scenarios")
def scenarios():
    try:
        pred = get_predictor()
        crop = request.args.get("crop", "Rice")
        region = request.args.get("region", "Tamil Nadu")
        model = request.args.get("model", "ensemble")

        presets = [
            {"name": "Baseline", "temp_delta": 0, "rain_delta": 0},
            {"name": "+1.5C", "temp_delta": 1.5, "rain_delta": -5},
            {"name": "+2C", "temp_delta": 2.0, "rain_delta": -10},
            {"name": "+3C", "temp_delta": 3.0, "rain_delta": -15},
            {"name": "Drought", "temp_delta": 2.0, "rain_delta": -60},
            {"name": "Heavy Rain", "temp_delta": 0, "rain_delta": 50},
            {"name": "Worst Case", "temp_delta": 4.0, "rain_delta": -50},
            {"name": "Best Case", "temp_delta": -0.5, "rain_delta": 5},
        ]

        results = []
        for s in presets:
            r = pred.predict(region=region, crop=crop,
                             temp_delta=s["temp_delta"],
                             rain_delta_pct=s["rain_delta"],
                             model_type=model)
            results.append({
                "name": s["name"],
                "temp_delta": s["temp_delta"],
                "rain_delta": s["rain_delta"],
                "yield": r["yield_prediction"],
                "impact_pct": r["impact_pct"],
                "confidence_lower": r["confidence_lower"],
                "confidence_upper": r["confidence_upper"],
            })

        return jsonify({"status": "ok", "data": results})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Feature Importance ─────────────────────────────────────────────
@app.route("/api/feature-importance")
def feature_importance():
    try:
        path = os.path.join(MODELS_DIR, "shap_importance.json")
        with open(path) as f:
            data = json.load(f)
        return jsonify({"status": "ok", "data": data})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Regional Heatmap ───────────────────────────────────────────────
@app.route("/api/heatmap")
def heatmap():
    try:
        pred = get_predictor()
        crop = request.args.get("crop", "Rice")
        temp_delta = float(request.args.get("temp_delta", 0))
        rain_delta = float(request.args.get("rain_delta", 0))
        model = request.args.get("model", "ensemble")

        regions = [
            "Tamil Nadu", "Punjab", "Uttar Pradesh", "Maharashtra",
            "Karnataka", "Madhya Pradesh", "West Bengal", "Gujarat",
            "Rajasthan", "Andhra Pradesh",
        ]
        results = []
        for region in regions:
            r = pred.predict(region=region, crop=crop,
                             temp_delta=temp_delta, rain_delta_pct=rain_delta,
                             model_type=model)
            results.append({
                "region": region,
                "yield": r["yield_prediction"],
                "baseline": r["baseline_yield"],
                "impact_pct": r["impact_pct"],
                "confidence_lower": r["confidence_lower"],
                "confidence_upper": r["confidence_upper"],
            })

        return jsonify({"status": "ok", "data": results})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Training Report ────────────────────────────────────────────────
@app.route("/api/training-report")
def training_report():
    try:
        path = os.path.join(MODELS_DIR, "training_report.json")
        with open(path) as f:
            data = json.load(f)
        return jsonify({"status": "ok", "data": data})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Profit Calculator ──────────────────────────────────────────────
@app.route("/api/profit")
def profit():
    try:
        from src.profit_calculator import calculate_profit, MSP_PRICES

        pred = get_predictor()
        crop = request.args.get("crop", "Rice")
        region = request.args.get("region", "Tamil Nadu")
        area = float(request.args.get("area", 1.0))
        price_override = request.args.get("price_per_ton")
        temp_delta = float(request.args.get("temp_delta", 0))
        rain_delta = float(request.args.get("rain_delta", 0))
        model = request.args.get("model", "ensemble")

        # Get yield prediction
        result = pred.predict(region=region, crop=crop,
                              temp_delta=temp_delta, rain_delta_pct=rain_delta,
                              model_type=model)
        yield_val = result["yield_prediction"]
        baseline_yield = result["baseline_yield"]

        price = float(price_override) if price_override else MSP_PRICES.get(crop, 20000)

        # Calculate profits
        scenario_profit = calculate_profit(crop, yield_val, area, price)
        baseline_profit = calculate_profit(crop, baseline_yield, area, price)

        return jsonify({
            "status": "ok",
            "data": {
                "scenario": scenario_profit,
                "baseline": baseline_profit,
                "profit_impact": round(scenario_profit["profit"] - baseline_profit["profit"], 0),
                "yield_data": result,
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Future Price Projections ────────────────────────────────────────
@app.route("/api/price-projections")
def price_projections():
    try:
        from src.profit_calculator import project_future_prices, MSP_PRICES, PRODUCTION_COSTS

        crop = request.args.get("crop", "Rice")
        years = int(request.args.get("years", 5))
        inflation = request.args.get("inflation")
        inflation = float(inflation) if inflation else None

        projections = project_future_prices(crop, years, inflation)
        return jsonify({
            "status": "ok",
            "data": {
                "projections": projections,
                "current_msp": MSP_PRICES.get(crop, 0),
                "cost_breakdown": PRODUCTION_COSTS.get(crop, {}),
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── Time-Series Forecast ───────────────────────────────────────────
@app.route("/api/forecast")
def forecast():
    try:
        pred = get_predictor()
        crop = request.args.get("crop", "Rice")
        region = request.args.get("region", "Tamil Nadu")
        years = int(request.args.get("years", 5))
        temp_trend = float(request.args.get("temp_trend", 0.03))
        rain_trend = float(request.args.get("rain_trend", -0.5))
        model = request.args.get("model", "ensemble")

        forecasts = pred.forecast_timeseries(
            region, crop,
            temp_trend_per_year=temp_trend,
            rain_trend_pct_per_year=rain_trend,
            years=years,
            model_type=model,
        )
        return jsonify({"status": "ok", "data": forecasts})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ─── All Crop Prices ────────────────────────────────────────────────
@app.route("/api/crop-prices")
def crop_prices():
    try:
        from src.profit_calculator import MSP_PRICES, PRODUCTION_COSTS, PRICE_TRENDS
        data = []
        for crop, price in MSP_PRICES.items():
            costs = PRODUCTION_COSTS.get(crop, {})
            data.append({
                "crop": crop,
                "msp_per_ton": price,
                "cost_per_ha": sum(costs.values()),
                "cost_breakdown": costs,
                "annual_trend_pct": PRICE_TRENDS.get(crop, 5.0),
            })
        return jsonify({"status": "ok", "data": data})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    print("\nCropVision AI -- Dashboard Server v2")
    print("=" * 55)
    print("  Dashboard: http://localhost:5000")
    print("  API:       http://localhost:5000/api/")
    print("=" * 55)

    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
