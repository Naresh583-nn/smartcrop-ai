"""
SmartCrop AI - Fertilizer Recommendation Model
Trains a Random Forest classifier on Kaggle fertilizer prediction dataset,
maps nutrient deficits to commercial fertilizers (Urea, DAP, 14-35-14, 28-28, 17-17-17, 20-20, 10-26-26),
and generates agronomic application rates and reasoning.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

SEED = 42
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Application rate and nutrient reasoning lookup
FERTILIZER_RULES = {
    'Urea': {
        'rate': '45 to 55 kg/acre (1 bag of 45kg neem-coated urea)',
        'timing': 'Apply 50% as basal and remaining in two equal splits at active tillering and panicle initiation.',
        'reasoning': 'Soil exhibits pronounced Nitrogen deficiency relative to standard vegetative canopy demands. Urea provides 46% readily assimilable amide nitrogen.'
    },
    'DAP': {
        'rate': '50 kg/acre (1 bag of Di-Ammonium Phosphate)',
        'timing': 'Drill 100% as basal application at sowing/planting near root zone.',
        'reasoning': 'Soil Phosphorus is severely depleted while Nitrogen is moderate. DAP delivers 18% Nitrogen and 46% Phosphorus (P2O5) to stimulate vigorous early root development.'
    },
    '10-26-26': {
        'rate': '50 to 75 kg/acre',
        'timing': 'Apply as basal dressing during final land preparation.',
        'reasoning': 'High requirement for Potassium and Phosphorus with low Nitrogen demand. Ideal for grain filling, disease hardening, and root strength.'
    },
    '17-17-17': {
        'rate': '60 kg/acre',
        'timing': 'Split into two equal doses: basal and 30 days after sowing.',
        'reasoning': 'Even, balanced macro-nutrient requirement across N, P, and K. Replenishes all three primary elements in equal measure.'
    },
    '28-28': {
        'rate': '50 kg/acre',
        'timing': 'Apply at early vegetative and branching/tillering stage.',
        'reasoning': 'High Nitrogen and high Phosphorus required simultaneously for rapid leaf area expansion and root architecture.'
    },
    '14-35-14': {
        'rate': '50 kg/acre',
        'timing': 'Apply basal dose at planting time.',
        'reasoning': 'Phosphorus-dominant complex fertilizer. Boosts blossom initiation, nodulation in legumes, and sturdy stem development.'
    },
    '20-20': {
        'rate': '50 kg/acre (Ammonium Phosphate Sulphate)',
        'timing': 'Apply at basal or top-dressing.',
        'reasoning': 'Supplies equal 20% Nitrogen and Phosphorus plus 13% essential Sulphur for chlorophyll and oil synthesis.'
    }
}

def train():
    print("=" * 60)
    print("Training Fertilizer Recommendation Classifier")
    print("=" * 60)

    train_df = pd.read_csv("data/processed/fertilizer_train.csv")
    test_df = pd.read_csv("data/processed/fertilizer_test.csv")

    le_soil = LabelEncoder()
    le_crop = LabelEncoder()
    le_target = LabelEncoder()

    train_df['Soil_Code'] = le_soil.fit_transform(train_df['Soil_Type'])
    test_df['Soil_Code'] = le_soil.transform(test_df['Soil_Type'])

    train_df['Crop_Code'] = le_crop.fit_transform(train_df['Crop_Type'])
    test_df['Crop_Code'] = le_crop.transform(test_df['Crop_Type'])

    train_df['Target'] = le_target.fit_transform(train_df['Fertilizer_Name'])
    test_df['Target'] = le_target.transform(test_df['Fertilizer_Name'])

    features = ['Temparature', 'Humidity', 'Moisture', 'Soil_Code', 'Crop_Code', 'Nitrogen', 'Potassium', 'Phosphorous']

    X_train = train_df[features].values
    y_train = train_df['Target'].values
    X_test = test_df[features].values
    y_test = test_df['Target'].values

    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    print(f"Test Accuracy: {acc * 100:.2f}%")

    # Save
    bundle = {
        'model': clf,
        'le_soil': le_soil,
        'le_crop': le_crop,
        'le_target': le_target,
        'features': features,
        'fertilizer_rules': FERTILIZER_RULES,
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }

    joblib.dump(bundle, os.path.join(MODELS_DIR, "fertilizer_model.pkl"))

    with open(os.path.join(MODELS_DIR, "fertilizer_metrics.json"), 'w') as f:
        json.dump({
            'model_name': 'Fertilizer_RandomForest',
            'test_accuracy': acc,
            'classes': list(le_target.classes_),
            'training_date': datetime.now().isoformat()
        }, f, indent=2)

    print("[OK] Fertilizer model and application rules saved.")

if __name__ == "__main__":
    train()
