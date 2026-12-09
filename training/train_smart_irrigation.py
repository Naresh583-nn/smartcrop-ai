"""
SmartCrop AI - Smart Irrigation Schedule Model
Integrates FAO-56 Penman-Monteith crop water requirements (Kc coefficients) with
a Random Forest classifier (Irrigate now vs Wait) and duration regressor (minutes).
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_absolute_error

SEED = 42
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

FAO56_KC = {
    'Tomato': {'kc_ini': 0.60, 'kc_mid': 1.15, 'kc_end': 0.80, 'typical_root_depth_cm': 50},
    'Wheat': {'kc_ini': 0.35, 'kc_mid': 1.15, 'kc_end': 0.40, 'typical_root_depth_cm': 80},
    'Rice': {'kc_ini': 1.05, 'kc_mid': 1.20, 'kc_end': 0.90, 'typical_root_depth_cm': 40},
    'Cotton': {'kc_ini': 0.35, 'kc_mid': 1.20, 'kc_end': 0.65, 'typical_root_depth_cm': 100},
    'Maize': {'kc_ini': 0.30, 'kc_mid': 1.20, 'kc_end': 0.50, 'typical_root_depth_cm': 80},
    'Potato': {'kc_ini': 0.50, 'kc_mid': 1.15, 'kc_end': 0.75, 'typical_root_depth_cm': 45},
    'Sugarcane': {'kc_ini': 0.40, 'kc_mid': 1.25, 'kc_end': 0.75, 'typical_root_depth_cm': 120},
    'Onion': {'kc_ini': 0.70, 'kc_mid': 1.05, 'kc_end': 0.75, 'typical_root_depth_cm': 30}
}

def train():
    print("=" * 60)
    print("Training FAO-56 Smart Irrigation Scheduling Model")
    print("=" * 60)

    train_df = pd.read_csv("data/processed/irrigation_train.csv")
    test_df = pd.read_csv("data/processed/irrigation_test.csv")

    le_crop = LabelEncoder()
    le_weather = LabelEncoder()
    le_action = LabelEncoder()

    train_df['Crop_Code'] = le_crop.fit_transform(train_df['Crop'])
    test_df['Crop_Code'] = le_crop.transform(test_df['Crop'])

    train_df['Weather_Code'] = le_weather.fit_transform(train_df['Weather'])
    test_df['Weather_Code'] = le_weather.transform(test_df['Weather'])

    train_df['Action_Code'] = le_action.fit_transform(train_df['Action'])
    test_df['Action_Code'] = le_action.transform(test_df['Action'])

    features = ['Crop_Code', 'Kc_Factor', 'Temperature', 'Humidity', 'Soil_Moisture', 'Weather_Code', 'ET0_mm', 'ETc_mm']

    X_train = train_df[features].values
    y_action_train = train_df['Action_Code'].values
    y_dur_train = train_df['Duration_Minutes'].values

    X_test = test_df[features].values
    y_action_test = test_df['Action_Code'].values
    y_dur_test = test_df['Duration_Minutes'].values

    # Action classifier
    clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=SEED)
    clf.fit(X_train, y_action_train)

    # Duration regressor (trained on samples requiring irrigation)
    mask_irrigate = y_action_train == le_action.transform(['Irrigate now'])[0]
    reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=SEED)
    reg.fit(X_train[mask_irrigate], y_dur_train[mask_irrigate])

    action_preds = clf.predict(X_test)
    acc = float(accuracy_score(y_action_test, action_preds))
    print(f"Irrigation Action Classification Accuracy: {acc * 100:.2f}%")

    bundle = {
        'classifier': clf,
        'regressor': reg,
        'le_crop': le_crop,
        'le_weather': le_weather,
        'le_action': le_action,
        'fao56_kc': FAO56_KC,
        'features': features,
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }

    joblib.dump(bundle, os.path.join(MODELS_DIR, "smart_irrigation_model.pkl"))

    with open(os.path.join(MODELS_DIR, "irrigation_metrics.json"), 'w') as f:
        json.dump({
            'model_name': 'FAO56_SmartIrrigation_RF',
            'action_accuracy': acc,
            'classes': list(le_action.classes_),
            'training_date': datetime.now().isoformat()
        }, f, indent=2)

    print("[OK] Smart irrigation model and FAO-56 lookup saved.")

if __name__ == "__main__":
    train()
