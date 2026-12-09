"""
SmartCrop AI - Exploratory Data Analysis (EDA) & Data Audit Script
Computes summary statistics, audits data quality, and generates EDA plots in docs/eda/.
"""

import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

DOCS_EDA_DIR = "docs/eda"
os.makedirs(DOCS_EDA_DIR, exist_ok=True)

audit_report = {}

def run_crop_eda():
    path = "data/raw/crop_recommendation.csv"
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    audit_report["crop_recommendation"] = {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "classes_count": int(df['label'].nunique())
    }

    # Plot 1: Correlation Heatmap
    plt.figure(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="YlGnBu", fmt=".2f", cbar=True)
    plt.title("Crop Recommendation Feature Correlation Matrix", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(DOCS_EDA_DIR, "crop_correlation.png"), dpi=150)
    plt.close()

    # Plot 2: N, P, K distributions
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    sns.histplot(df['N'], kde=True, ax=axes[0, 0], color='#386641')
    axes[0, 0].set_title('Nitrogen (N) Distribution')
    sns.histplot(df['P'], kde=True, ax=axes[0, 1], color='#5F7A61')
    axes[0, 1].set_title('Phosphorus (P) Distribution')
    sns.histplot(df['K'], kde=True, ax=axes[1, 0], color='#A3B18A')
    axes[1, 0].set_title('Potassium (K) Distribution')
    sns.histplot(df['ph'], kde=True, ax=axes[1, 1], color='#E6AF2E')
    axes[1, 1].set_title('pH Distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(DOCS_EDA_DIR, "crop_distributions.png"), dpi=150)
    plt.close()
    print("[OK] Crop EDA plots saved.")

def run_fertilizer_eda():
    path = "data/raw/fertilizer_prediction.csv"
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    audit_report["fertilizer_prediction"] = {
        "shape": list(df.shape),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum())
    }

    plt.figure(figsize=(9, 4))
    sns.countplot(data=df, x='Fertilizer_Name', palette="viridis", order=df['Fertilizer_Name'].value_counts().index)
    plt.title("Fertilizer Classes Distribution", fontsize=12)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(DOCS_EDA_DIR, "fertilizer_distribution.png"), dpi=150)
    plt.close()
    print("[OK] Fertilizer EDA plot saved.")

def run_yield_eda():
    path = "data/raw/crop_yield_india.csv"
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    audit_report["crop_yield_india"] = {
        "shape": list(df.shape),
        "missing_values": df.isnull().sum().to_dict(),
        "mean_yield": float(df['Yield_Tons_Per_Acre'].mean())
    }

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x='Rainfall_mm', y='Yield_Tons_Per_Acre', hue='Crop', alpha=0.7)
    plt.title("Crop Yield vs Rainfall (India Data)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(DOCS_EDA_DIR, "yield_analysis.png"), dpi=150)
    plt.close()
    print("[OK] Yield EDA plot saved.")

def run_market_eda():
    path = "data/raw/market_commodity_prices.csv"
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    audit_report["market_prices"] = {
        "shape": list(df.shape),
        "commodities": list(df['Commodity'].unique()),
        "date_range": [df['Date'].min(), df['Date'].max()]
    }

    plt.figure(figsize=(10, 5))
    for comm in ['Wheat', 'Rice', 'Onion', 'Tomato']:
        sub = df[df['Commodity'] == comm].tail(50)
        plt.plot(pd.to_datetime(sub['Date']), sub['Price_INR_Quintal'], label=comm, linewidth=2)
    plt.title("Historical Mandi Commodity Price Series (Weekly)", fontsize=12)
    plt.ylabel("Price (₹ / Quintal)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(DOCS_EDA_DIR, "market_trends.png"), dpi=150)
    plt.close()
    print("[OK] Market EDA plot saved.")

def run_irrigation_eda():
    path = "data/raw/soil_irrigation.csv"
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    audit_report["soil_irrigation"] = {
        "shape": list(df.shape),
        "actions": df['Action'].value_counts().to_dict()
    }

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x='Action', y='Soil_Moisture', palette=['#E6AF2E', '#386641'])
    plt.title("Soil Moisture % by Irrigation Recommendation Action", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(DOCS_EDA_DIR, "irrigation_audit.png"), dpi=150)
    plt.close()
    print("[OK] Irrigation EDA plot saved.")

if __name__ == "__main__":
    run_crop_eda()
    run_fertilizer_eda()
    run_yield_eda()
    run_market_eda()
    run_irrigation_eda()

    summary_file = os.path.join(DOCS_EDA_DIR, "data_audit_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(audit_report, f, indent=2)
    print(f"[OK] Data Audit Report saved to {summary_file}")
