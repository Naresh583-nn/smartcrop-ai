"""
SmartCrop AI - Crop Recommendation ML Service
Loads trained multi-class model (RandomForest/XGBoost) from disk,
computes top-3 crop probabilities, feature importance reasoning, and agronomic planting tips.
"""

import os
import joblib
import json
import numpy as np
from app.schemas.features import CropRecommendationRequest, CropRecommendationResponse, CropProb

_MODEL_BUNDLE = None
_CROP_KNOWLEDGE = None

def _load_model():
    global _MODEL_BUNDLE, _CROP_KNOWLEDGE
    if _MODEL_BUNDLE is None:
        model_path = os.path.join("models", "crop_recommendation_model.pkl")
        if os.path.exists(model_path):
            _MODEL_BUNDLE = joblib.load(model_path)
        else:
            raise RuntimeError(f"Crop model artifact not found at {model_path}. Run training/train_all.py first.")

    if _CROP_KNOWLEDGE is None:
        know_path = os.path.join("models", "crop_knowledge.json")
        if os.path.exists(know_path):
            with open(know_path, 'r', encoding='utf-8') as f:
                _CROP_KNOWLEDGE = json.load(f)
        else:
            _CROP_KNOWLEDGE = {}

def predict_crop(req: CropRecommendationRequest) -> CropRecommendationResponse:
    _load_model()

    # Climate default estimates if omitted based on location & season
    temp = req.temperature
    hum = req.humidity
    rain = req.rainfall

    if temp is None or hum is None or rain is None:
        loc = (req.location or "").lower()
        season = (req.weather_season or "").lower()

        if "monsoon" in season or "rain" in season:
            temp = temp or 26.5
            hum = hum or 82.0
            rain = rain or 210.0
        elif "winter" in season or "rabi" in season:
            temp = temp or 18.0
            hum = hum or 55.0
            rain = rain or 45.0
        elif "summer" in season or "zaid" in season:
            temp = temp or 32.0
            hum = hum or 40.0
            rain = rain or 25.0
        else:
            temp = temp or 25.0
            hum = hum or 70.0
            rain = rain or 120.0

    features = np.array([[req.N, req.P, req.K, temp, hum, req.ph, rain]])

    model = _MODEL_BUNDLE['model']
    scaler = _MODEL_BUNDLE['scaler']
    le = _MODEL_BUNDLE['label_encoder']
    is_scaled = _MODEL_BUNDLE.get('is_scaled', False)

    X_in = scaler.transform(features) if is_scaled else features

    # Probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_in)[0]
    else:
        probs = np.zeros(len(le.classes_))
        pred_idx = model.predict(X_in)[0]
        probs[pred_idx] = 1.0

    top_indices = np.argsort(probs)[::-1][:3]
    top_3 = []
    for idx in top_indices:
        crop_name = le.inverse_transform([idx])[0]
        prob_val = float(round(probs[idx], 4))
        top_3.append(CropProb(crop=crop_name.title(), probability=prob_val))

    best_crop = top_3[0].crop
    best_crop_key = best_crop.lower()
    confidence = top_3[0].probability

    # Reasoning based on NPK and climate
    dominant_feat = max(_MODEL_BUNDLE.get('feature_importances', {}).items(), key=lambda x: x[1], default=('Rainfall', 0.2))[0]
    reasoning = (
        f"Based on your soil nutrient profile (N={req.N}, P={req.P}, K={req.K}, pH={req.ph}) "
        f"and regional climate ({req.weather_season or 'Monsoon'}, {temp}°C, {hum}% humidity, {rain}mm rainfall), "
        f"{best_crop} is the optimal agronomical match. The key driving environmental factor is {dominant_feat}."
    )

    # Planting tips from knowledge table
    crop_info = _CROP_KNOWLEDGE.get(best_crop_key, {})
    planting_tips = crop_info.get(
        'planting_tips',
        f"Ensure appropriate seed spacing and basal fertilizer application for {best_crop}."
    )

    return CropRecommendationResponse(
        recommended_crop=best_crop,
        confidence=confidence,
        top_3=top_3,
        reasoning=reasoning,
        planting_tips=planting_tips,
        feature_importances=_MODEL_BUNDLE.get('feature_importances', {})
    )
