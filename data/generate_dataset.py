"""
Enhanced Synthetic Crop Yield Dataset Generator (v2)
=====================================================
Generates a large, realistic dataset for Indian agriculture:
- 10 regions × 6 crops × 25 years × 12 months → ~18,000 rows
- 30+ features including climate, soil, management, and derived indices
- Temporal lag features for weather memory effects
- Physics-inspired yield formula with realistic noise
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

# ─── Region Profiles (calibrated to real Indian agricultural zones) ──────
REGIONS = {
    "Tamil Nadu":     {"lat": 11.0, "base_temp": 28.5, "monsoon_rain": 350, "soil_ph": 7.2, "soil_type": "Clay Loam",    "nitrogen": 250, "phosphorus": 18, "potassium": 210, "elevation": 250,  "groundwater_depth": 8},
    "Punjab":         {"lat": 31.0, "base_temp": 24.0, "monsoon_rain": 220, "soil_ph": 7.8, "soil_type": "Alluvial",     "nitrogen": 280, "phosphorus": 22, "potassium": 240, "elevation": 300,  "groundwater_depth": 15},
    "Uttar Pradesh":  {"lat": 27.0, "base_temp": 25.5, "monsoon_rain": 280, "soil_ph": 7.5, "soil_type": "Alluvial",     "nitrogen": 260, "phosphorus": 20, "potassium": 220, "elevation": 120,  "groundwater_depth": 10},
    "Maharashtra":    {"lat": 19.0, "base_temp": 27.0, "monsoon_rain": 300, "soil_ph": 6.8, "soil_type": "Black Cotton", "nitrogen": 230, "phosphorus": 15, "potassium": 190, "elevation": 500,  "groundwater_depth": 12},
    "Karnataka":      {"lat": 15.0, "base_temp": 27.5, "monsoon_rain": 320, "soil_ph": 6.5, "soil_type": "Red Laterite", "nitrogen": 220, "phosphorus": 14, "potassium": 180, "elevation": 600,  "groundwater_depth": 14},
    "Madhya Pradesh": {"lat": 23.5, "base_temp": 26.0, "monsoon_rain": 280, "soil_ph": 7.0, "soil_type": "Black Cotton", "nitrogen": 240, "phosphorus": 16, "potassium": 200, "elevation": 400,  "groundwater_depth": 11},
    "West Bengal":    {"lat": 22.5, "base_temp": 26.5, "monsoon_rain": 400, "soil_ph": 6.2, "soil_type": "Alluvial",     "nitrogen": 270, "phosphorus": 19, "potassium": 230, "elevation": 10,   "groundwater_depth": 5},
    "Gujarat":        {"lat": 22.0, "base_temp": 27.5, "monsoon_rain": 250, "soil_ph": 7.6, "soil_type": "Sandy Loam",   "nitrogen": 210, "phosphorus": 13, "potassium": 175, "elevation": 200,  "groundwater_depth": 18},
    "Rajasthan":      {"lat": 27.0, "base_temp": 26.5, "monsoon_rain": 150, "soil_ph": 8.0, "soil_type": "Sandy",        "nitrogen": 180, "phosphorus": 10, "potassium": 150, "elevation": 350,  "groundwater_depth": 25},
    "Andhra Pradesh": {"lat": 15.5, "base_temp": 28.0, "monsoon_rain": 310, "soil_ph": 6.8, "soil_type": "Red Laterite", "nitrogen": 235, "phosphorus": 16, "potassium": 195, "elevation": 400,  "groundwater_depth": 13},
}

# ─── Crop Profiles (6 crops) ────────────────────────────────────────────
CROPS = {
    "Rice":       {"opt_temp": (24, 32), "opt_rain": (200, 400), "opt_ph": (5.5, 7.0), "base_yield": 4.5, "season": "Kharif",  "days_range": (120, 150), "base_temp_gdd": 10, "sowing_month": 6,  "msp_per_ton": 22030, "cost_per_ha": 45000},
    "Wheat":      {"opt_temp": (15, 25), "opt_rain": (100, 250), "opt_ph": (6.0, 7.5), "base_yield": 3.8, "season": "Rabi",    "days_range": (100, 130), "base_temp_gdd": 5,  "sowing_month": 11, "msp_per_ton": 22750, "cost_per_ha": 38000},
    "Maize":      {"opt_temp": (20, 30), "opt_rain": (150, 300), "opt_ph": (5.8, 7.0), "base_yield": 5.0, "season": "Kharif",  "days_range": (90, 120),  "base_temp_gdd": 10, "sowing_month": 6,  "msp_per_ton": 20900, "cost_per_ha": 35000},
    "Soybean":    {"opt_temp": (20, 30), "opt_rain": (150, 300), "opt_ph": (6.0, 7.0), "base_yield": 2.2, "season": "Kharif",  "days_range": (90, 120),  "base_temp_gdd": 10, "sowing_month": 6,  "msp_per_ton": 46000, "cost_per_ha": 32000},
    "Cotton":     {"opt_temp": (25, 35), "opt_rain": (100, 200), "opt_ph": (6.0, 8.0), "base_yield": 1.8, "season": "Kharif",  "days_range": (150, 180), "base_temp_gdd": 15, "sowing_month": 5,  "msp_per_ton": 67280, "cost_per_ha": 55000},
    "Sugarcane":  {"opt_temp": (25, 35), "opt_rain": (200, 350), "opt_ph": (6.0, 7.5), "base_yield": 70,  "season": "Annual",  "days_range": (300, 365), "base_temp_gdd": 12, "sowing_month": 2,  "msp_per_ton": 3150,  "cost_per_ha": 120000},
}

SEASONS_MONTHS = {
    "Kharif":  [6, 7, 8, 9, 10],
    "Rabi":    [11, 12, 1, 2, 3],
    "Annual":  list(range(1, 13)),
}

YEARS = list(range(2000, 2025))


def seasonal_temperature(base_temp, month, lat, year):
    """Monthly temperature with latitude effect + climate trend."""
    amplitude = 6.0 + (lat - 15) * 0.3
    temp = base_temp + amplitude * np.sin(2 * np.pi * (month - 1) / 12 - np.pi / 3)
    # Climate warming trend: +0.02 C/year
    temp += 0.02 * (year - 2000)
    return temp + np.random.normal(0, 1.5)


def seasonal_rainfall(monsoon_rain, month, year):
    """Monthly rainfall with monsoon peak + climate variability."""
    if month in [7, 8]:
        rain = monsoon_rain * np.random.uniform(0.8, 1.2)
    elif month in [6, 9]:
        rain = monsoon_rain * 0.6 * np.random.uniform(0.7, 1.3)
    elif month in [10, 11]:
        rain = monsoon_rain * 0.2 * np.random.uniform(0.5, 1.5)
    elif month in [12, 1, 2]:
        rain = monsoon_rain * 0.05 * np.random.uniform(0.3, 2.0)
    else:
        rain = monsoon_rain * 0.1 * np.random.uniform(0.5, 1.5)
    # Increasing variability due to climate change
    variability = 1.0 + 0.005 * (year - 2000)
    return max(0, rain * np.random.uniform(1/variability, variability))


def compute_wind_speed(month, lat):
    """Seasonal wind speed (m/s) based on latitude and monsoon."""
    base = 2.0 + (lat - 10) * 0.08
    if month in [6, 7, 8]:  # monsoon winds
        base += 1.5
    elif month in [3, 4, 5]:  # pre-monsoon
        base += 0.8
    return max(0.5, base + np.random.normal(0, 0.6))


def compute_evapotranspiration(temp, humidity, solar_rad, wind_speed):
    """Simplified Penman-Monteith reference ET (mm/day)."""
    # Simplified ET0 formula
    delta = 4098 * (0.6108 * np.exp(17.27 * temp / (temp + 237.3))) / (temp + 237.3)**2
    gamma = 0.065  # psychrometric constant
    es = 0.6108 * np.exp(17.27 * temp / (temp + 237.3))
    ea = es * humidity / 100
    Rn = solar_rad * 0.0864 * 0.5  # convert W/m2 to MJ/m2/day approx
    et0 = (0.408 * delta * Rn + gamma * (900 / (temp + 273)) * wind_speed * (es - ea)) / (delta + gamma * (1 + 0.34 * wind_speed))
    return max(0.5, et0 + np.random.normal(0, 0.3))


def compute_pest_pressure(temp, humidity, rain):
    """Pest/disease pressure index (0-10) based on conditions."""
    # High humidity + warm temp = high pest pressure
    base = 0
    if humidity > 70:
        base += (humidity - 70) * 0.1
    if 25 < temp < 35:
        base += (temp - 25) * 0.2
    if rain > 200:
        base += 1.0  # standing water increases disease
    return np.clip(base + np.random.normal(0, 0.5), 0, 10)


def compute_gdd(temp, base_temp_crop, days_in_month=30):
    """Growing Degree Days for the month."""
    daily_gdd = max(0, temp - base_temp_crop)
    return daily_gdd * days_in_month


def get_crop_growth_stage(month, sowing_month, days_range):
    """Return growth stage (0-4) based on months since sowing."""
    months_since_sow = (month - sowing_month) % 12
    total_months = days_range[1] / 30
    progress = months_since_sow / total_months
    if progress < 0.15:
        return 0  # Germination
    elif progress < 0.35:
        return 1  # Vegetative
    elif progress < 0.55:
        return 2  # Flowering (most sensitive)
    elif progress < 0.80:
        return 3  # Grain filling
    else:
        return 4  # Maturity


def compute_humidity(temp, rain):
    base = 40 + (rain / 10.0)
    temp_effect = -0.5 * (temp - 25)
    return np.clip(base + temp_effect + np.random.normal(0, 5), 30, 98)


def compute_solar_radiation(month, lat):
    base = 250 - abs(lat - 23.5) * 2
    seasonal = 50 * np.sin(2 * np.pi * (month - 3) / 12)
    return max(100, base + seasonal + np.random.normal(0, 20))


def compute_soil_moisture(rain, temp, irrigation, groundwater):
    base = 15 + rain * 0.08 - (temp - 25) * 0.3
    if irrigation:
        base += 10
    # Shallow groundwater helps
    gw_boost = max(0, (20 - groundwater) * 0.3)
    base += gw_boost
    return np.clip(base + np.random.normal(0, 3), 5, 55)


def temperature_factor(temp, opt_range):
    opt_center = (opt_range[0] + opt_range[1]) / 2
    opt_width = (opt_range[1] - opt_range[0]) / 2
    return np.exp(-0.5 * ((temp - opt_center) / (opt_width * 1.2)) ** 2)


def rainfall_factor(rain, opt_range):
    """Rainfall impact on yield with strong drought penalty."""
    if rain < opt_range[0]:
        # Quadratic penalty — drought impact accelerates as deficit grows
        ratio = rain / opt_range[0]
        return max(0.1, ratio ** 1.5)  # e.g. at 50% of optimal: 0.35, at 25%: 0.13
    elif rain <= opt_range[1]:
        return 1.0
    else:
        excess = (rain - opt_range[1]) / opt_range[1]
        return max(0.15, 1.0 - 0.6 * excess)


def ph_factor(ph, opt_range):
    if opt_range[0] <= ph <= opt_range[1]:
        return 1.0
    elif ph < opt_range[0]:
        return max(0.4, 1.0 - 0.15 * (opt_range[0] - ph))
    else:
        return max(0.4, 1.0 - 0.15 * (ph - opt_range[1]))


def nutrient_factor(n, p, k):
    n_score = min(1.0, n / 280)
    p_score = min(1.0, p / 22)
    k_score = min(1.0, k / 240)
    return 0.5 * min(n_score, p_score, k_score) + 0.5 * (n_score + p_score + k_score) / 3


def compute_yield(cp, temp, rain, ph, n, p, k, soil_moisture, solar_rad,
                  fertilizer, irrigation, year, et, pest_pressure, gdd,
                  growth_stage, elevation, wind_speed, crop_rotation):
    """Enhanced physics-inspired yield computation with strong water stress."""
    t_factor = temperature_factor(temp, cp["opt_temp"])
    r_factor = rainfall_factor(rain, cp["opt_rain"])
    p_factor = ph_factor(ph, cp["opt_ph"])
    n_factor = nutrient_factor(n, p, k)

    sm_factor = max(0.5, 1.0 - 0.02 * abs(soil_moisture - 30))
    sr_factor = min(1.0, solar_rad / 250)

    fert_bonus = 1.15 if fertilizer else 0.85
    irrig_bonus = 1.10 if irrigation else 0.90

    # Technology improvement trend
    tech_trend = 1.0 + 0.008 * (year - 2000)

    # ET factor: too much ET relative to moisture = water stress
    et_factor = max(0.6, 1.0 - 0.03 * max(0, et - soil_moisture * 0.15))

    # Pest pressure penalty
    pest_factor = max(0.5, 1.0 - 0.04 * pest_pressure)

    # GDD factor: need minimum heat accumulation
    expected_gdd = (cp["opt_temp"][0] + cp["opt_temp"][1]) / 2 * 30
    gdd_factor = min(1.0, gdd / expected_gdd) if expected_gdd > 0 else 1.0

    # ── WATER STRESS: direct penalty when rainfall is well below optimal ──
    # This ensures drought is always harmful regardless of secondary effects
    opt_rain_mid = (cp["opt_rain"][0] + cp["opt_rain"][1]) / 2
    if rain < opt_rain_mid:
        water_deficit_ratio = rain / opt_rain_mid
        water_stress = max(0.2, water_deficit_ratio ** 1.3)
    else:
        water_stress = 1.0

    # Growth stage sensitivity: flowering stage (2) is most vulnerable to stress
    if growth_stage == 2:  # Flowering
        t_factor = t_factor ** 1.5  # More sensitive to temperature
        r_factor = r_factor ** 1.3  # More sensitive to water
        water_stress = water_stress ** 1.2  # Even more drought-sensitive
    elif growth_stage == 0:  # Germination
        sm_factor = sm_factor ** 1.2  # Needs good moisture

    # Elevation effect: slight penalty at high altitudes for tropical crops
    elev_factor = max(0.7, 1.0 - 0.0002 * max(0, elevation - 500))

    # Wind effect: high wind = lodging risk
    wind_factor = max(0.7, 1.0 - 0.03 * max(0, wind_speed - 4))

    # Crop rotation benefit
    rotation_bonus = 1.08 if crop_rotation else 0.95

    base = cp["base_yield"]
    yield_val = (base * t_factor * r_factor * p_factor * n_factor *
                 sm_factor * sr_factor * fert_bonus * irrig_bonus *
                 tech_trend * et_factor * pest_factor * gdd_factor *
                 elev_factor * wind_factor * rotation_bonus *
                 water_stress)  # Added water stress factor

    noise = np.random.normal(1.0, 0.06)
    yield_val *= noise

    return max(0.1, round(yield_val, 2))


def get_season(month):
    for season, months in SEASONS_MONTHS.items():
        if month in months:
            return season
    return "Kharif"


def generate_dataset():
    """Generate the expanded dataset (~18,000 rows)."""
    records = []
    prev_yields = {}  # For lag yield feature

    for year in YEARS:
        for region_name, rp in REGIONS.items():
            for crop_name, cp in CROPS.items():
                growing_months = SEASONS_MONTHS[cp["season"]]
                prev_rain = []
                prev_temp = []

                for month in growing_months:
                    temp = seasonal_temperature(rp["base_temp"], month, rp["lat"], year)
                    rain = seasonal_rainfall(rp["monsoon_rain"], month, year)
                    humidity = compute_humidity(temp, rain)
                    solar_rad = compute_solar_radiation(month, rp["lat"])
                    wind_speed = compute_wind_speed(month, rp["lat"])

                    soil_ph = rp["soil_ph"] + np.random.normal(0, 0.2)
                    organic_matter = 1.5 + np.random.exponential(0.8)
                    nitrogen = rp["nitrogen"] + np.random.normal(0, 20)
                    phosphorus = rp["phosphorus"] + np.random.normal(0, 3)
                    potassium = rp["potassium"] + np.random.normal(0, 15)

                    fertilizer = np.random.random() < 0.7
                    irrigation = np.random.random() < (0.8 if region_name in ["Punjab", "Tamil Nadu", "Uttar Pradesh"] else 0.4)
                    crop_rotation = np.random.random() < 0.5

                    soil_moisture = compute_soil_moisture(rain, temp, irrigation, rp["groundwater_depth"])
                    et = compute_evapotranspiration(temp, humidity, solar_rad, wind_speed)
                    pest_pressure = compute_pest_pressure(temp, humidity, rain)
                    gdd = compute_gdd(temp, cp["base_temp_gdd"])
                    growth_stage = get_crop_growth_stage(month, cp["sowing_month"], cp["days_range"])

                    days_to_harvest = np.random.randint(cp["days_range"][0], cp["days_range"][1] + 1)
                    sowing_doy = cp["sowing_month"] * 30 + np.random.randint(-10, 10)

                    # Lag features
                    rain_lag1 = prev_rain[-1] if len(prev_rain) >= 1 else rain * 0.8
                    rain_lag2 = prev_rain[-2] if len(prev_rain) >= 2 else rain * 0.6
                    temp_lag1 = prev_temp[-1] if len(prev_temp) >= 1 else temp

                    # Temperature anomaly (vs region baseline)
                    temp_anomaly = temp - rp["base_temp"]

                    # Previous season yield
                    key = (region_name, crop_name, year - 1)
                    prev_yield = prev_yields.get(key, cp["base_yield"] * 0.9)

                    yield_val = compute_yield(
                        cp, temp, rain, soil_ph, nitrogen, phosphorus,
                        potassium, soil_moisture, solar_rad, fertilizer,
                        irrigation, year, et, pest_pressure, gdd,
                        growth_stage, rp["elevation"], wind_speed, crop_rotation
                    )

                    season = get_season(month)

                    records.append({
                        "Year": year,
                        "Month": month,
                        "Season": season,
                        "Region": region_name,
                        "Crop": crop_name,
                        "Soil_Type": rp["soil_type"],
                        # Climate
                        "Temperature_C": round(temp, 1),
                        "Rainfall_mm": round(rain, 1),
                        "Humidity_pct": round(humidity, 1),
                        "Solar_Radiation_Wm2": round(solar_rad, 1),
                        "Wind_Speed_ms": round(wind_speed, 1),
                        "Evapotranspiration_mm": round(et, 2),
                        # Soil
                        "Soil_Moisture_pct": round(soil_moisture, 1),
                        "Soil_pH": round(soil_ph, 2),
                        "Organic_Matter_pct": round(organic_matter, 2),
                        "Nitrogen_kg_ha": round(nitrogen, 1),
                        "Phosphorus_kg_ha": round(phosphorus, 1),
                        "Potassium_kg_ha": round(potassium, 1),
                        # Management
                        "Fertilizer_Used": int(fertilizer),
                        "Irrigation_Used": int(irrigation),
                        "Crop_Rotation": int(crop_rotation),
                        "Days_to_Harvest": days_to_harvest,
                        "Sowing_DOY": sowing_doy,
                        # New features
                        "Elevation_m": rp["elevation"],
                        "Groundwater_Depth_m": rp["groundwater_depth"],
                        "Pest_Pressure_Index": round(pest_pressure, 2),
                        "GDD": round(gdd, 1),
                        "Growth_Stage": growth_stage,
                        # Lag features
                        "Rainfall_Lag1": round(rain_lag1, 1),
                        "Rainfall_Lag2": round(rain_lag2, 1),
                        "Temp_Lag1": round(temp_lag1, 1),
                        "Temp_Anomaly": round(temp_anomaly, 1),
                        "Prev_Season_Yield": round(prev_yield, 2),
                        # Target
                        "Yield_tons_per_hectare": yield_val,
                    })

                    prev_rain.append(rain)
                    prev_temp.append(temp)

                # Store yield for lag feature next year
                if records:
                    last_yield = records[-1]["Yield_tons_per_hectare"]
                    prev_yields[(region_name, crop_name, year)] = last_yield

    df = pd.DataFrame(records)

    output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "crop_yield_dataset.csv")
    df.to_csv(output_path, index=False)

    print(f"Dataset generated: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Crops: {df['Crop'].unique().tolist()}")
    print(f"   Regions: {df['Region'].nunique()} regions")
    print(f"   Years: {df['Year'].min()} - {df['Year'].max()}")
    print(f"   Yield range: {df['Yield_tons_per_hectare'].min():.2f} - {df['Yield_tons_per_hectare'].max():.2f}")
    print(f"\nYield statistics by crop:")
    print(df.groupby("Crop")["Yield_tons_per_hectare"].describe().round(2).to_string())
    return df


if __name__ == "__main__":
    generate_dataset()
