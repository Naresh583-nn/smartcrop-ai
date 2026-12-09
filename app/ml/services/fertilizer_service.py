"""
SmartCrop AI - Fertilizer Recommendation ML Service
Performs Random Forest inference on soil NPK levels, soil texture, and target crop,
and outputs recommended commercial fertilizer, application dosage, timing, and nutrient reasoning.
"""

import os
import joblib
import numpy as np
from app.schemas.features import FertilizerRequest, FertilizerResponse

_MODEL_BUNDLE = None

def _load_fertilizer_model():
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        model_path = os.path.join("models", "fertilizer_model.pkl")
        if os.path.exists(model_path):
            _MODEL_BUNDLE = joblib.load(model_path)
        else:
            raise RuntimeError(f"Fertilizer model artifact not found at {model_path}.")

def predict_fertilizer(req: FertilizerRequest) -> FertilizerResponse:
    _load_fertilizer_model()

    le_soil = _MODEL_BUNDLE['le_soil']
    le_crop = _MODEL_BUNDLE['le_crop']
    le_target = _MODEL_BUNDLE['le_target']
    model = _MODEL_BUNDLE['model']
    rules = _MODEL_BUNDLE.get('fertilizer_rules', {})

    # Safe label encoding with fallback
    soil_clean = req.soil_type.capitalize() if req.soil_type else "Loamy"
    if soil_clean not in le_soil.classes_:
        soil_code = 0
    else:
        soil_code = int(le_soil.transform([soil_clean])[0])

    crop_clean = req.crop.capitalize() if req.crop else "Rice"
    if crop_clean not in le_crop.classes_:
        crop_code = 0
    else:
        crop_code = int(le_crop.transform([crop_clean])[0])

    temp = req.temperature or 26.0
    hum = req.humidity or 65.0
    moist = req.moisture or 45.0

    features = np.array([[temp, hum, moist, soil_code, crop_code, req.N, req.K, req.P]])
    pred_idx = model.predict(features)[0]
    fert_name = le_target.inverse_transform([pred_idx])[0]

    rule_info = rules.get(fert_name, {
        'rate': '50 kg/acre',
        'timing': 'Apply as basal dose during sowing or transplanting.',
        'reasoning': f"Applies targeted NPK nutrient balance for {req.crop} under current soil test levels."
    })

    return FertilizerResponse(
        fertilizer=fert_name,
        application_rate=rule_info.get('rate', '50 kg/acre'),
        timing=rule_info.get('timing', 'Apply in split doses according to crop phenological stages.'),
        reasoning=rule_info.get('reasoning', f"Soil test indicates specific nutrient deficit addressed by {fert_name}.")
    )
