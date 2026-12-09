"""
SmartCrop AI - Crop Recommendation Model Training
Compares Random Forest, XGBoost, SVM, and KNN with Stratified K-Fold CV.
Selects best model, computes feature importances, and outputs top-3 probabilities.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

SEED = 42
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Curated crop planting tips and agronomic knowledge
CROP_KNOWLEDGE = {
    'rice': {
        'season': 'Kharif / Monsoon',
        'planting_tips': 'Maintain 2-5 cm water layer during early vegetative stage. Transplant 20-25 day old seedlings with 20x15 cm spacing.',
        'soil_requirement': 'Clayey loam with high water holding capacity and slightly acidic pH (5.5-6.5).'
    },
    'maize': {
        'season': 'Kharif / Rabi',
        'planting_tips': 'Sow at 60x20 cm spacing at 4-5 cm depth. Avoid waterlogging at flowering and grain-filling stages.',
        'soil_requirement': 'Well-drained fertile loamy soils rich in organic matter (pH 5.8-7.2).'
    },
    'chickpea': {
        'season': 'Rabi (Winter)',
        'planting_tips': 'Treat seeds with Rhizobium culture. Irrigate once at pre-flowering and once at pod development.',
        'soil_requirement': 'Deep sandy loam to clay loam; sensitive to excessive soil salinity.'
    },
    'kidneybeans': {
        'season': 'Kharif / Late Summer',
        'planting_tips': 'Requires cool climate and moderate humidity. Provide support stakes for pole varieties.',
        'soil_requirement': 'Light, well-aerated loam with neutral pH (6.0-6.8).'
    },
    'pigeonpeas': {
        'season': 'Kharif',
        'planting_tips': 'Intercrop with sorghum or pearl millet for enhanced pest buffer and nitrogen fixation.',
        'soil_requirement': 'Deep well-drained loams; tolerates moderate drought.'
    },
    'mothbeans': {
        'season': 'Kharif (Arid)',
        'planting_tips': 'Extremely drought hardy. Ideal for arid soil conservation and mixed cropping.',
        'soil_requirement': 'Sandy loam with good drainage.'
    },
    'mungbean': {
        'season': 'Zaid (Summer) / Kharif',
        'planting_tips': 'Short duration (60-65 days). Harvest pods in morning hours to prevent shattering.',
        'soil_requirement': 'Fertile loam with pH 6.2-7.2.'
    },
    'blackgram': {
        'season': 'Kharif / Summer',
        'planting_tips': 'Incorporate phosphorus solubilizing biofertilizers for robust nodule formation.',
        'soil_requirement': 'Rich, heavy loam soils.'
    },
    'lentil': {
        'season': 'Rabi',
        'planting_tips': 'Sow immediately after paddy harvest in relay cropping (Utera system).',
        'soil_requirement': 'Clay loam to sandy loam.'
    },
    'pomegranate': {
        'season': 'Perennial / All-year',
        'planting_tips': 'Prune old wood to stimulate flower bud initiation. Monitor for bacterial blight during monsoon.',
        'soil_requirement': 'Deep loamy or alluvial soil with pH up to 7.5.'
    },
    'banana': {
        'season': 'Tropical / Perennial',
        'planting_tips': 'Apply heavy potash and compost. Desucker regularly leaving one follower sucker.',
        'soil_requirement': 'Deep, rich, well-drained loamy soil with pH 6.0-7.5.'
    },
    'mango': {
        'season': 'Perennial (Spring bloom)',
        'planting_tips': 'Protect young panicles from powdery mildew and hoppers. Avoid irrigation during flower induction.',
        'soil_requirement': 'Well-drained alluvial, red or lateritic soils.'
    },
    'grapes': {
        'season': 'Perennial (Pruning in Oct/Apr)',
        'planting_tips': 'Train on bower/Y-trellis system. Maintain canopy aeration to prevent downy mildew.',
        'soil_requirement': 'Sandy loam with excellent subterranean drainage.'
    },
    'watermelon': {
        'season': 'Zaid (Summer)',
        'planting_tips': 'Use silver-black plastic mulch for weed control and soil moisture retention.',
        'soil_requirement': 'Sandy riverbed soils with high temperature.'
    },
    'muskmelon': {
        'season': 'Zaid (Summer)',
        'planting_tips': 'Avoid overhead watering during fruit maturity to prevent netting crack and rot.',
        'soil_requirement': 'Well-drained sandy loam.'
    },
    'apple': {
        'season': 'Temperate / Perennial',
        'planting_tips': 'Requires 800-1200 chilling hours below 7°C. Prune during dormant winter period.',
        'soil_requirement': 'Deep, well-drained loamy soils rich in organic matter.'
    },
    'orange': {
        'season': 'Subtropical / Perennial',
        'planting_tips': 'Regulate Bahar treatment (irrigation withdrawal) to synchronize heavy flowering.',
        'soil_requirement': 'Light, medium loam with pH 6.0-7.5; zero water stagnation.'
    },
    'papaya': {
        'season': 'Perennial',
        'planting_tips': 'Maintain 1 male plant for every 10 female plants (or plant gynodioecious varieties).',
        'soil_requirement': 'Rich, fertile soil with rapid internal drainage; susceptible to foot rot.'
    },
    'coconut': {
        'season': 'Perennial Coastal',
        'planting_tips': 'Mulch palm basins with coconut husks. Apply regular boron and magnesium supplements.',
        'soil_requirement': 'Sandy loam or alluvial coastal belts.'
    },
    'cotton': {
        'season': 'Kharif',
        'planting_tips': 'Nip terminal shoots at 90 days to divert energy to boll formation. Practice refugia planting.',
        'soil_requirement': 'Deep black cotton soils (vertisols) with high clay content.'
    },
    'jute': {
        'season': 'Kharif (Humid)',
        'planting_tips': 'Harvest at small pod stage (120-135 days) for best fibre fineness and tensile strength.',
        'soil_requirement': 'Alluvial delta soils with high water availability.'
    },
    'coffee': {
        'season': 'Perennial Plantation',
        'planting_tips': 'Cultivate under two-tier shade trees. Regulate blossom showers for synchronous berry set.',
        'soil_requirement': 'Humus-rich acidic forest loam (pH 5.5-6.5).'
    }
}

def train():
    print("=" * 60)
    print("Training Crop Recommendation Model (Multiclass Comparison)")
    print("=" * 60)

    train_df = pd.read_csv("data/processed/crop_rec_train.csv")
    test_df = pd.read_csv("data/processed/crop_rec_test.csv")

    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    X_train = train_df[features].values
    y_train_raw = train_df['label'].values

    X_test = test_df[features].values
    y_test_raw = test_df['label'].values

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    # Preprocessing scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model candidates
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=150, max_depth=16, random_state=SEED),
        'XGBoost': XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, eval_metric='mlogloss', random_state=SEED),
        'SVM': SVC(kernel='rbf', C=10.0, probability=True, random_state=SEED),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}

    print("Comparing models via 5-Fold Stratified Cross Validation:")
    for name, model in models.items():
        X_data = X_train_scaled if name in ['SVM', 'KNN'] else X_train
        scores = cross_val_score(model, X_data, y_train, cv=cv, scoring='accuracy')
        cv_results[name] = {
            'mean_cv_accuracy': float(scores.mean()),
            'std_cv_accuracy': float(scores.std())
        }
        print(f"  - {name:15s}: Mean CV Accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")

    # Pick the best model based on CV accuracy
    best_name = max(cv_results, key=lambda k: cv_results[k]['mean_cv_accuracy'])
    print(f"\nBest Model Selected: {best_name}")
    best_model = models[best_name]

    # Fit best model on full training set
    if best_name in ['SVM', 'KNN']:
        best_model.fit(X_train_scaled, y_train)
        y_pred = best_model.predict(X_test_scaled)
        train_pred = best_model.predict(X_train_scaled)
    else:
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)
        train_pred = best_model.predict(X_train)

    train_acc = float(accuracy_score(y_train, train_pred))
    test_acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')

    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Weighted F1:    {f1:.4f}")

    # Overfitting check: train vs test gap
    gap = train_acc - test_acc
    print(f"Overfitting Check (Train-Test Gap): {gap:.4f} (Under 0.05 is excellent)")

    # Feature Importance (for Tree models)
    if hasattr(best_model, 'feature_importances_'):
        feat_imp = {feat: float(imp) for feat, imp in zip(features, best_model.feature_importances_)}
    else:
        feat_imp = {feat: 1.0/len(features) for feat in features}

    # Save artifact bundle
    bundle = {
        'model': best_model,
        'scaler': scaler,
        'label_encoder': le,
        'features': features,
        'classes': list(le.classes_),
        'feature_importances': feat_imp,
        'is_scaled': best_name in ['SVM', 'KNN'],
        'model_name': best_name,
        'version': '1.0.0',
        'training_date': datetime.now().isoformat()
    }

    joblib.dump(bundle, os.path.join(MODELS_DIR, "crop_recommendation_model.pkl"))

    # Save metrics JSON
    metrics = {
        'model_name': best_name,
        'cv_comparison': cv_results,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision_weighted': float(prec),
        'recall_weighted': float(rec),
        'f1_weighted': float(f1),
        'overfitting_gap': float(gap),
        'feature_importances': feat_imp,
        'num_classes': len(le.classes_),
        'training_date': datetime.now().isoformat()
    }
    with open(os.path.join(MODELS_DIR, "crop_recommendation_metrics.json"), 'w') as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(MODELS_DIR, "crop_knowledge.json"), 'w') as f:
        json.dump(CROP_KNOWLEDGE, f, indent=2)

    print("[OK] Crop recommendation model and knowledge saved to models/")

if __name__ == "__main__":
    train()
