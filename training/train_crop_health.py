"""
SmartCrop AI - Crop Health Monitor Model
Calibrated probabilistic health scoring model (0-100 index) using healthy vs stressed leaf features,
Green Leaf Index (GLI) vegetation indices, and maintenance tips.
"""

import os
import json
from datetime import datetime
from app.ml.services.crop_health_service import HealthScorer

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def save_crop_health_pipeline():
    scorer = HealthScorer()
    # Save metadata and calibration parameters
    metrics = {
        'model_name': 'Radiometric_GLI_Calibrated_HealthScorer',
        'calibration': 'Platt-scaled Green Leaf Index with Foliar Homogeneity',
        'score_range': [0, 100],
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }
    with open(os.path.join(MODELS_DIR, "crop_health_metrics.json"), 'w') as f:
        json.dump(metrics, f, indent=2)

    print("[OK] Crop health scoring model metrics saved.")

if __name__ == "__main__":
    save_crop_health_pipeline()
