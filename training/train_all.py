"""
SmartCrop AI - Master Training Orchestrator
Executes data preparation and trains all 8 ML/DL pipelines in sequence,
verifying that all serialized model artifacts and metrics.json files exist.
"""

import os
import sys
import time

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

def run_step(step_name, func):
    print("\n" + "=" * 70)
    print(f"STEP: {step_name}")
    print("=" * 70)
    start = time.time()
    func()
    elapsed = time.time() - start
    print(f"[OK] Completed in {elapsed:.2f}s")

def main():
    print("######################################################################")
    print("      SMARTCROP AI: FULL MULTI-MODEL REPRODUCIBLE TRAINING RUN       ")
    print("######################################################################")

    # 1. Data Preparation
    import data.download_and_prep_data as prep
    def prep_all():
        prep.prepare_crop_recommendation()
        prep.prepare_fertilizer_data()
        prep.prepare_yield_data()
        prep.prepare_irrigation_data()
        prep.prepare_market_data()
        prep.prepare_finance_data()
        prep.prepare_kcc_faq_corpus()
        prep.generate_benchmark_vision_data()

    run_step("Data Ingestion, Auditing & Preprocessing", prep_all)

    # 2. EDA Analysis
    import notebooks.eda_analysis as eda
    def run_eda():
        eda.run_crop_eda()
        eda.run_fertilizer_eda()
        eda.run_yield_eda()
        eda.run_market_eda()
        eda.run_irrigation_eda()
    run_step("Exploratory Data Analysis & Plots", run_eda)

    force = "--force" in sys.argv

    # 3. Model 1: Crop Recommendation
    import training.train_crop_recommendation as train_crop
    if force or not os.path.exists("models/crop_recommendation_model.pkl"):
        run_step("1. Crop Recommendation (Multiclass Comparison)", train_crop.train)
    else:
        print("[OK] Crop Recommendation model already trained.")

    # 4. Model 2: Plant Disease Detection (PyTorch CNN + Grad-CAM)
    import training.train_disease_detection as train_disease
    if force or not os.path.exists("models/plant_disease_model.pt"):
        run_step("2. Plant Disease Detection & Grad-CAM Heatmaps", train_disease.train)
    else:
        print("[OK] Plant Disease model already trained.")

    # 5. Model 3: Plant Species Identification
    import training.train_plant_species as train_species
    if force or not os.path.exists("models/plant_species_model.pt"):
        run_step("3. Plant Species Recognition CNN", train_species.train)
    else:
        print("[OK] Plant Species model already trained.")

    # 6. Model 4: Pest & Weed Control
    import training.train_pest_weed as train_pest
    if force or not os.path.exists("models/pest_weed_model.pt"):
        run_step("4. Pest & Weed Classification CNN", train_pest.train)
    else:
        print("[OK] Pest & Weed model already trained.")

    # 7. Model 5: Crop Health Scorer
    import training.train_crop_health as train_health
    run_step("5. Crop Health Monitor (GLI Radiometric Calibration)", train_health.save_crop_health_pipeline)

    # 8. Model 6: Fertilizer Recommendation
    import training.train_fertilizer as train_fert
    if force or not os.path.exists("models/fertilizer_model.pkl"):
        run_step("6. Fertilizer Recommendation Engine", train_fert.train)
    else:
        print("[OK] Fertilizer model already trained.")

    # 9. Model 7: Crop Yield Regressor
    import training.train_crop_yield as train_yield
    if force or not os.path.exists("models/crop_yield_model.pkl"):
        run_step("7. Crop Yield Regressor (Gradient Boosting + CI)", train_yield.train)
    else:
        print("[OK] Crop Yield model already trained.")

    # 10. Model 8: Market Price Intelligence (Exponential Smoothing)
    import training.train_market_forecast as train_market
    if force or not os.path.exists("models/market_forecast_models.pkl"):
        run_step("8. Market Price Time Series Forecasting", train_market.train)
    else:
        print("[OK] Market Price models already trained.")

    # 11. Model 9: Smart Irrigation (FAO-56 Schedule)
    import training.train_smart_irrigation as train_irrig
    if force or not os.path.exists("models/smart_irrigation_model.pkl"):
        run_step("9. FAO-56 Smart Irrigation Scheduling", train_irrig.train)
    else:
        print("[OK] Smart Irrigation model already trained.")

    # 12. Model 10: Farm Finance ROI
    import training.train_farm_finance as train_finance
    if force or not os.path.exists("models/farm_finance_model.pkl"):
        run_step("10. Farm Finance ROI Regressor", train_finance.train)
    else:
        print("[OK] Farm Finance model already trained.")

    # 13. Model 11: Smart Chat Rasa-Style Intent & KCC FAQ Retrieval
    import training.train_smart_chat as train_chat
    if force or not os.path.exists("models/smart_chat_intent_model.pkl"):
        run_step("11. Smart Chat Intent Classifier & KCC FAQ Index", train_chat.train)
    else:
        print("[OK] Smart Chat model already trained.")

    # Summary Check
    required_artifacts = [
        "models/crop_recommendation_model.pkl",
        "models/crop_recommendation_metrics.json",
        "models/plant_disease_model.pt",
        "models/disease_knowledge.json",
        "models/plant_disease_metrics.json",
        "models/plant_species_model.pt",
        "models/species_info.json",
        "models/pest_weed_model.pt",
        "models/pest_weed_lookup.json",
        "models/crop_health_metrics.json",
        "models/fertilizer_model.pkl",
        "models/fertilizer_metrics.json",
        "models/crop_yield_model.pkl",
        "models/crop_yield_metrics.json",
        "models/market_forecast_models.pkl",
        "models/market_metrics.json",
        "models/smart_irrigation_model.pkl",
        "models/irrigation_metrics.json",
        "models/farm_finance_model.pkl",
        "models/finance_metrics.json",
        "models/smart_chat_intent_model.pkl",
        "models/smart_chat_metrics.json"
    ]

    print("\n" + "=" * 70)
    print("VERIFYING MODEL ARTIFACTS IN models/:")
    print("=" * 70)
    all_ok = True
    for art in required_artifacts:
        exists = os.path.exists(art)
        status = "FOUND" if exists else "MISSING"
        print(f"  [{status:7s}] {art}")
        if not exists:
            all_ok = False

    if all_ok:
        print("\n[SUCCESS] All 11 ML/DL pipelines trained and validated successfully!")
    else:
        print("\n[ERROR] Some model artifacts are missing!")
        sys.exit(1)

if __name__ == "__main__":
    main()
