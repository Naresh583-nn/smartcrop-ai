"""
SmartCrop AI - Crop Yield Prediction Model
Trains a Gradient Boosting Regressor on India Crop Production statistics and IMD rainfall,
computes MAE, RMSE, R², estimates 90% confidence intervals, and generates agronomic yield advice.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def train():
    print("=" * 60)
    print("Training Crop Yield Prediction Regressor (Gradient Boosting)")
    print("=" * 60)

    train_df = pd.read_csv("data/processed/yield_train.csv")
    test_df = pd.read_csv("data/processed/yield_test.csv")

    le_state = LabelEncoder()
    le_season = LabelEncoder()
    le_crop = LabelEncoder()

    train_df['State_Code'] = le_state.fit_transform(train_df['State'])
    test_df['State_Code'] = le_state.transform(test_df['State'])

    train_df['Season_Code'] = le_season.fit_transform(train_df['Season'])
    test_df['Season_Code'] = le_season.transform(test_df['Season'])

    train_df['Crop_Code'] = le_crop.fit_transform(train_df['Crop'])
    test_df['Crop_Code'] = le_crop.transform(test_df['Crop'])

    features = ['State_Code', 'Season_Code', 'Crop_Code', 'Area_Acres', 'Rainfall_mm', 'N', 'P', 'K']

    X_train = train_df[features].values
    y_train = train_df['Yield_Tons_Per_Acre'].values

    X_test = test_df[features].values
    y_test = test_df['Yield_Tons_Per_Acre'].values

    # Median regressor
    reg = GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=SEED)
    reg.fit(X_train, y_train)

    # Lower bound (quantile 0.05) and upper bound (quantile 0.95) for 90% confidence interval
    reg_lower = GradientBoostingRegressor(loss='quantile', alpha=0.05, n_estimators=100, max_depth=4, random_state=SEED)
    reg_lower.fit(X_train, y_train)

    reg_upper = GradientBoostingRegressor(loss='quantile', alpha=0.95, n_estimators=100, max_depth=4, random_state=SEED)
    reg_upper.fit(X_train, y_train)

    preds = reg.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    print(f"MAE:  {mae:.4f} tons/acre")
    print(f"RMSE: {rmse:.4f} tons/acre")
    print(f"R2:   {r2:.4f}")

    bundle = {
        'model': reg,
        'model_lower': reg_lower,
        'model_upper': reg_upper,
        'le_state': le_state,
        'le_season': le_season,
        'le_crop': le_crop,
        'features': features,
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }

    joblib.dump(bundle, os.path.join(MODELS_DIR, "crop_yield_model.pkl"))

    with open(os.path.join(MODELS_DIR, "crop_yield_metrics.json"), 'w') as f:
        json.dump({
            'model_name': 'GradientBoosting_Yield_Regressor',
            'mae': mae,
            'rmse': rmse,
            'r2_score': r2,
            'confidence_level': '90%',
            'training_date': datetime.now().isoformat()
        }, f, indent=2)

    print("[OK] Crop yield regressor and quantile estimators saved.")

if __name__ == "__main__":
    train()
