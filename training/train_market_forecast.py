"""
SmartCrop AI - Market Price Forecast & Mandi Intelligence Model
Fits time series models (Holt-Winters / Exponential Smoothing / SARIMA) on historical commodity series,
computes 6-month weekly projections, trend analysis (Upward/Downward/Stable),
and ranks regional mandis by price net of transport distance.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from statsmodels.tsa.holtwinters import ExponentialSmoothing

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def train():
    print("=" * 60)
    print("Training Market Price Time Series Forecasting Models")
    print("=" * 60)

    df = pd.read_csv("data/raw/market_commodity_prices.csv")
    commodities = df['Commodity'].unique()

    forecast_models = {}
    metrics_report = {}

    for comm in commodities:
        sub = df[df['Commodity'] == comm].copy()
        sub['Date'] = pd.to_datetime(sub['Date'])
        sub = sub.sort_values('Date').set_index('Date')
        series = sub['Price_INR_Quintal']

        # Fit Holt-Winters Exponential Smoothing with additive trend & seasonality
        model = ExponentialSmoothing(
            series,
            trend='add',
            seasonal='add',
            seasonal_periods=12,
            initialization_method='estimated'
        ).fit()

        forecast_models[comm] = {
            'model': model,
            'last_price': float(series.iloc[-1]),
            'mean_price': float(series.mean()),
            'last_date': sub.index[-1].strftime('%Y-%m-%d')
        }

        # In-sample fit check
        fitted = model.fittedvalues
        mape = float(np.mean(np.abs((series - fitted) / series)) * 100.0)
        metrics_report[comm] = {
            'mape_percent': round(mape, 2),
            'last_recorded_price': float(series.iloc[-1])
        }
        print(f"  - {comm:12s}: In-Sample MAPE = {mape:.2f}% | Current Price: Rs. {series.iloc[-1]:.2f}/quintal")

    # Save
    bundle = {
        'forecast_models': forecast_models,
        'commodities': list(commodities),
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }

    joblib.dump(bundle, os.path.join(MODELS_DIR, "market_forecast_models.pkl"))

    with open(os.path.join(MODELS_DIR, "market_metrics.json"), 'w') as f:
        json.dump(metrics_report, f, indent=2)

    print("[OK] Market price forecasting models and metrics saved.")

if __name__ == "__main__":
    train()
