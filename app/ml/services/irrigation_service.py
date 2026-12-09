"""
SmartCrop AI - Smart Irrigation Service
Integrates FAO-56 Penman-Monteith crop evapotranspiration (ETc = ET0 * Kc)
with a Random Forest classifier and duration regressor for precision watering.
"""

import os
import joblib
import numpy as np
from app.schemas.features import SmartIrrigationRequest, SmartIrrigationResponse

_MODEL_BUNDLE = None

def _load_irrigation_model():
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        model_path = os.path.join("models", "smart_irrigation_model.pkl")
        if os.path.exists(model_path):
            _MODEL_BUNDLE = joblib.load(model_path)
        else:
            raise RuntimeError(f"Smart irrigation model artifact not found at {model_path}.")

def schedule_irrigation(req: SmartIrrigationRequest) -> SmartIrrigationResponse:
    _load_irrigation_model()

    clf = _MODEL_BUNDLE['classifier']
    reg = _MODEL_BUNDLE['regressor']
    le_crop = _MODEL_BUNDLE['le_crop']
    le_weather = _MODEL_BUNDLE['le_weather']
    le_action = _MODEL_BUNDLE['le_action']
    kc_lookup = _MODEL_BUNDLE.get('fao56_kc', {})

    crop_clean = req.crop.capitalize() if req.crop else "Tomato"
    crop_code = int(le_crop.transform([crop_clean])[0]) if crop_clean in le_crop.classes_ else 0

    # Parse weather string
    weather_str = req.weather or "Sunny"
    if "rain" in weather_str.lower():
        weather_clean = "Rainy"
    elif "cloud" in weather_str.lower():
        weather_clean = "Cloudy"
    elif "hot" in weather_str.lower() or "dry" in weather_str.lower():
        weather_clean = "Hot & Dry"
    else:
        weather_clean = "Sunny"

    weather_code = int(le_weather.transform([weather_clean])[0]) if weather_clean in le_weather.classes_ else 0

    # Crop Kc factor from FAO-56
    kc_info = kc_lookup.get(crop_clean, {'kc_mid': 0.95})
    kc = float(kc_info.get('kc_mid', 0.95))

    temp = req.temperature if req.temperature is not None else 35.0
    hum = req.humidity if req.humidity is not None else 45.0
    moist = req.soil_moisture

    # FAO-56 simplified reference ET0 (mm/day)
    et0 = 0.0023 * (temp + 17.8) * np.sqrt(max(1.0, 45.0 - temp)) * (1.0 - hum / 100.0 + 0.3)
    etc = round(float(max(1.5, et0 * kc)), 2)

    features = np.array([[crop_code, kc, temp, hum, moist, weather_code, round(et0, 2), etc]])

    action_idx = clf.predict(features)[0]
    action_str = le_action.inverse_transform([action_idx])[0]

    if action_str == "Irrigate now":
        duration = int(round(float(reg.predict(features)[0])))
        duration = max(20, min(120, duration))
        reasoning = (
            f"Soil moisture at {moist}% is below the critical threshold for {crop_clean} (Kc={kc}). "
            f"With high ambient temperature ({temp}°C) and daily crop evapotranspiration ETc of {etc} mm/day, "
            f"irrigate for approximately {duration} minutes via drip or furrow to restore field capacity."
        )
    else:
        duration = 0
        reasoning = (
            f"Soil moisture at {moist}% is adequate for current crop growth stage of {crop_clean} (Kc={kc}). "
            f"Evapotranspiration is manageable ({etc} mm/day); withhold irrigation to prevent root rot and conserve water."
        )

    return SmartIrrigationResponse(
        recommendation=action_str,
        duration_minutes=duration,
        crop_kc=kc,
        evapotranspiration_etc=etc,
        reasoning=reasoning
    )
