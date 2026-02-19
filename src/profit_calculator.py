"""
Yield Profit Calculator
========================
Calculates expected revenue, costs, and profit based on:
- Predicted yield (tons/ha)
- Current MSP (Minimum Support Price) for Indian crops
- Future price projections with user-adjustable inflation
- Cost of production estimates per crop
"""

import numpy as np

# ─── MSP Prices (INR per ton) — India 2024-25 ─────────────────────────
# Source: Commission for Agricultural Costs and Prices (CACP)
MSP_PRICES = {
    "Rice":      22030,   # Paddy common grade
    "Wheat":     22750,   # Wheat MSP
    "Maize":     20900,   # Maize MSP
    "Soybean":   46000,   # Yellow soybean
    "Cotton":    67280,   # Medium staple
    "Sugarcane": 3150,    # Fair & Remunerative Price
}

# ─── Average Cost of Production (INR per hectare) ──────────────────────
# Includes seeds, fertilizer, labor, irrigation, pesticides
PRODUCTION_COSTS = {
    "Rice":      {"seed": 3000, "fertilizer": 8000, "labor": 18000, "irrigation": 6000, "pesticide": 4000, "other": 6000},
    "Wheat":     {"seed": 2500, "fertilizer": 7000, "labor": 14000, "irrigation": 5000, "pesticide": 3000, "other": 6500},
    "Maize":     {"seed": 2000, "fertilizer": 6000, "labor": 12000, "irrigation": 4000, "pesticide": 3500, "other": 7500},
    "Soybean":   {"seed": 3500, "fertilizer": 5000, "labor": 12000, "irrigation": 3000, "pesticide": 3500, "other": 5000},
    "Cotton":    {"seed": 4000, "fertilizer": 9000, "labor": 22000, "irrigation": 5000, "pesticide": 6000, "other": 9000},
    "Sugarcane": {"seed": 15000, "fertilizer": 18000, "labor": 40000, "irrigation": 15000, "pesticide": 8000, "other": 24000},
}

# ─── Historical Price Trend (annual % change) ──────────────────────────
PRICE_TRENDS = {
    "Rice":      5.2,   # ~5% annual MSP increase
    "Wheat":     5.5,
    "Maize":     4.8,
    "Soybean":   6.0,
    "Cotton":    5.0,
    "Sugarcane": 3.5,
}


def calculate_profit(crop, yield_tons_per_ha, area_hectares=1.0,
                     price_per_ton=None, cost_override=None):
    """
    Calculate revenue, costs, and profit for a crop.

    Args:
        crop: Crop name
        yield_tons_per_ha: Predicted yield
        area_hectares: Farm area
        price_per_ton: Override price (if None, uses MSP)
        cost_override: Override total cost per ha

    Returns:
        dict with revenue, costs, profit, profit_per_ha, roi
    """
    if price_per_ton is None:
        price_per_ton = MSP_PRICES.get(crop, 20000)

    total_production = yield_tons_per_ha * area_hectares
    revenue = total_production * price_per_ton

    if cost_override:
        total_cost = cost_override * area_hectares
    else:
        costs = PRODUCTION_COSTS.get(crop, {"seed": 3000, "fertilizer": 7000, "labor": 15000, "irrigation": 5000, "pesticide": 4000, "other": 6000})
        cost_per_ha = sum(costs.values())
        total_cost = cost_per_ha * area_hectares

    profit = revenue - total_cost
    cost_per_ha = total_cost / area_hectares
    roi = (profit / total_cost * 100) if total_cost > 0 else 0

    return {
        "crop": crop,
        "yield_tons_per_ha": round(yield_tons_per_ha, 2),
        "area_hectares": area_hectares,
        "price_per_ton": price_per_ton,
        "total_production_tons": round(total_production, 2),
        "revenue": round(revenue, 0),
        "cost_per_ha": round(cost_per_ha, 0),
        "total_cost": round(total_cost, 0),
        "profit": round(profit, 0),
        "profit_per_ha": round(profit / area_hectares, 0),
        "roi_percent": round(roi, 1),
        "cost_breakdown": PRODUCTION_COSTS.get(crop, {}),
    }


def project_future_prices(crop, years_ahead=5, inflation_override=None):
    """
    Project future crop prices using historical trend.

    Args:
        crop: Crop name
        years_ahead: Number of years to project
        inflation_override: Override annual % increase

    Returns:
        list of {year, price} dicts
    """
    base_price = MSP_PRICES.get(crop, 20000)
    annual_increase = inflation_override if inflation_override is not None else PRICE_TRENDS.get(crop, 5.0)

    projections = []
    for y in range(years_ahead + 1):
        price = base_price * (1 + annual_increase / 100) ** y
        projections.append({
            "year": 2025 + y,
            "price_per_ton": round(price, 0),
            "change_from_base": round((price - base_price) / base_price * 100, 1),
        })

    return projections


def calculate_scenario_profits(crop, yield_baseline, yield_scenario,
                                area_hectares=1.0, years_ahead=5):
    """
    Compare profits: baseline vs climate scenario, current vs future prices.

    Returns:
        dict with current and projected profit comparisons
    """
    price = MSP_PRICES.get(crop, 20000)
    future_prices = project_future_prices(crop, years_ahead)

    baseline_current = calculate_profit(crop, yield_baseline, area_hectares, price)
    scenario_current = calculate_profit(crop, yield_scenario, area_hectares, price)

    # Future projections
    future_comparisons = []
    for fp in future_prices:
        base_fut = calculate_profit(crop, yield_baseline, area_hectares, fp["price_per_ton"])
        scen_fut = calculate_profit(crop, yield_scenario, area_hectares, fp["price_per_ton"])
        future_comparisons.append({
            "year": fp["year"],
            "price_per_ton": fp["price_per_ton"],
            "baseline_profit": base_fut["profit"],
            "scenario_profit": scen_fut["profit"],
            "profit_difference": round(scen_fut["profit"] - base_fut["profit"], 0),
        })

    return {
        "current": {
            "baseline": baseline_current,
            "scenario": scenario_current,
            "profit_impact": round(scenario_current["profit"] - baseline_current["profit"], 0),
        },
        "future_projections": future_comparisons,
        "price_trend_pct": PRICE_TRENDS.get(crop, 5.0),
    }
