"""
SmartCrop AI - Farm Finance ROI & Profit/Loss Predictive Model
Trains linear/ridge regression on farm input cost allocations,
computes net return, ROI %, and rule-based agronomic financial advice.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error

SEED = 42
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def train():
    print("=" * 60)
    print("Training Farm Finance & ROI Predictive Model")
    print("=" * 60)

    df = pd.read_csv("data/processed/farm_finance_processed.csv")

    features = ['Seed_Cost', 'Fertilizer_Cost', 'Labor_Cost', 'Machinery_Cost', 'Other_Cost', 'Total_Investment']
    X = df[features].values
    y_profit = df['Net_Profit'].values
    y_roi = df['ROI_Percent'].values

    model_profit = Ridge(alpha=1.0)
    model_profit.fit(X, y_profit)

    model_roi = Ridge(alpha=1.0)
    model_roi.fit(X, y_roi)

    profit_pred = model_profit.predict(X)
    r2_profit = float(r2_score(y_profit, profit_pred))
    mae_profit = float(mean_absolute_error(y_profit, profit_pred))

    print(f"Profit Predictor R2: {r2_profit:.4f} | MAE: Rs. {mae_profit:.2f}")

    bundle = {
        'model_profit': model_profit,
        'model_roi': model_roi,
        'features': features,
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }

    joblib.dump(bundle, os.path.join(MODELS_DIR, "farm_finance_model.pkl"))

    with open(os.path.join(MODELS_DIR, "finance_metrics.json"), 'w') as f:
        json.dump({
            'model_name': 'FarmFinance_RidgeRegressor',
            'r2_score': r2_profit,
            'mae': mae_profit,
            'training_date': datetime.now().isoformat()
        }, f, indent=2)

    print("[OK] Farm finance model and metrics saved.")

if __name__ == "__main__":
    train()
