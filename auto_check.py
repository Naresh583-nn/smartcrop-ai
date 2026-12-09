"""
SmartCrop AI - Automated System Health & Performance Diagnostic Checker
Executes direct automated checks against all 11 Machine Learning engines,
the SQLite database persistence layer, and localization dictionaries,
measuring execution latency and verifying functional correctness.
Includes both Cold-Start and Warm-Cache benchmarking to demonstrate performance optimization.
"""

import os
import sys
import time
import json
import io
import tempfile
from PIL import Image

# Optimize Matplotlib cache directory upfront
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "smartcrop_mpl"))

def _create_test_image(color=(34, 139, 34), format="JPEG"):
    img = Image.new("RGB", (224, 224), color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()

def run_single_pass(pass_name="Cold Start"):
    print(f"\n--- Running Diagnostics: {pass_name} ---")
    results = []
    total_start = time.perf_counter()

    def record_check(name, status, latency_ms, details):
        results.append({
            "name": name,
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "details": details
        })
        symbol = "✅ PASS" if status == "OK" else "❌ FAIL"
        print(f"[{symbol}] {name:<35} | {latency_ms:>7.2f} ms | {details}")

    # 1. Database Connection & Tables
    t0 = time.perf_counter()
    try:
        from app.db.session import engine, Base
        from app.db.models import FeatureResultRecord, ChatRecord, FarmExpenseRecord
        Base.metadata.create_all(bind=engine)
        lat = (time.perf_counter() - t0) * 1000
        record_check("Database & SQLite Persistence", "OK", lat, "Tables verified")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Database & SQLite Persistence", "FAIL", lat, str(e))

    # 2. Crop Recommendation ML Engine
    t0 = time.perf_counter()
    try:
        from app.schemas.features import CropRecommendationRequest
        from app.ml.services.crop_recommendation_service import predict_crop
        req = CropRecommendationRequest(
            N=90.0, P=42.0, K=43.0, ph=6.5,
            location="Punjab, India", weather_season="Monsoon season",
            temperature=25.0, humidity=80.0, rainfall=200.0
        )
        res = predict_crop(req)
        lat = (time.perf_counter() - t0) * 1000
        assert res.recommended_crop, "No crop recommended"
        record_check("Crop Recommendation (RF)", "OK", lat, f"Match: {res.recommended_crop} ({res.confidence*100:.1f}%)")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Crop Recommendation (RF)", "FAIL", lat, str(e))

    # 3. Plant Pathology & Grad-CAM Heatmap
    t0 = time.perf_counter()
    try:
        from app.ml.services.disease_detection_service import predict_disease
        dummy_img = _create_test_image(color=(139, 69, 19))
        res = predict_disease(dummy_img)
        lat = (time.perf_counter() - t0) * 1000
        assert res.disease_name, "No disease diagnosed"
        assert res.gradcam_heatmap_base64, "No Grad-CAM heatmap generated"
        record_check("Disease Detection & Grad-CAM (CNN)", "OK", lat, f"Pathology: {res.display_name} [{res.severity}]")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Disease Detection & Grad-CAM (CNN)", "FAIL", lat, str(e))

    # 4. Fertilizer Deficit Optimization
    t0 = time.perf_counter()
    try:
        from app.schemas.features import FertilizerRequest
        from app.ml.services.fertilizer_service import predict_fertilizer
        req = FertilizerRequest(
            crop="Wheat", N=35.0, P=15.0, K=20.0, soil_type="Loamy",
            temperature=26.0, humidity=55.0, moisture=38.0
        )
        res = predict_fertilizer(req)
        lat = (time.perf_counter() - t0) * 1000
        assert res.fertilizer, "No fertilizer advised"
        record_check("Fertilizer Recommendation (ML)", "OK", lat, f"Dose: {res.fertilizer} @ {res.application_rate}")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Fertilizer Recommendation (ML)", "FAIL", lat, str(e))

    # 5. Crop Yield Prediction with Quantile CI
    t0 = time.perf_counter()
    try:
        from app.schemas.features import YieldPredictionRequest
        from app.ml.services.yield_service import predict_yield
        req = YieldPredictionRequest(
            crop="Wheat", area_acres=5.0, N=120.0, P=45.0, K=40.0,
            rainfall_mm=650.0, state="Punjab", season="Rabi"
        )
        res = predict_yield(req)
        lat = (time.perf_counter() - t0) * 1000
        assert res.predicted_yield_per_acre > 0, "Predicted yield is zero"
        ci = res.confidence_interval
        record_check("Crop Yield Prediction (GBM)", "OK", lat, f"{res.predicted_yield_per_acre:.2f} qtl/acre [{ci.lower_bound:.2f}-{ci.upper_bound:.2f}]")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Crop Yield Prediction (GBM)", "FAIL", lat, str(e))

    # 6. Market Price Intelligence & Mandi Router
    t0 = time.perf_counter()
    try:
        from app.schemas.features import MarketForecastRequest
        from app.ml.services.market_service import forecast_market_trend
        req = MarketForecastRequest(crop="Wheat", location="Punjab, India")
        res = forecast_market_trend(req)
        lat = (time.perf_counter() - t0) * 1000
        assert len(res.forecast_6month) == 24, "Incomplete forecast periods"
        record_check("Market Price Intelligence (HW)", "OK", lat, f"Trend: {res.trend} | Mandis: {len(res.best_mandis)}")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Market Price Intelligence (HW)", "FAIL", lat, str(e))

    # 7. Integrated Pest & Weed Classifier
    t0 = time.perf_counter()
    try:
        from app.ml.services.pest_weed_service import predict_pest_weed
        dummy_img = _create_test_image(color=(50, 80, 50))
        res = predict_pest_weed(dummy_img)
        lat = (time.perf_counter() - t0) * 1000
        assert res.type in ["Pest", "Weed"], "Invalid organism type"
        record_check("Pest & Weed Control (CNN)", "OK", lat, f"Target: {res.type} - {res.name}")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Pest & Weed Control (CNN)", "FAIL", lat, str(e))

    # 8. Botanical Plant Species ID
    t0 = time.perf_counter()
    try:
        from app.ml.services.plant_species_service import predict_species
        dummy_img = _create_test_image(color=(255, 105, 180))
        res = predict_species(dummy_img)
        lat = (time.perf_counter() - t0) * 1000
        assert res.common_name, "No flora common name identified"
        record_check("Plant Species ID (CNN)", "OK", lat, f"Flora: {res.common_name} ({res.scientific_name})")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Plant Species ID (CNN)", "FAIL", lat, str(e))

    # 9. Crop Foliage Health Monitor (GLI)
    t0 = time.perf_counter()
    try:
        from app.ml.services.crop_health_service import analyze_crop_health
        dummy_img = _create_test_image(color=(34, 139, 34))
        res = analyze_crop_health(dummy_img)
        lat = (time.perf_counter() - t0) * 1000
        assert 0.0 <= res.health_score <= 100.0, "Health score out of bounds"
        record_check("Crop Foliage Health (GLI)", "OK", lat, f"Vitality: {res.health_score}/100 [GLI: {res.green_leaf_index}]")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Crop Foliage Health (GLI)", "FAIL", lat, str(e))

    # 10. FAO-56 Smart Irrigation Scheduler
    t0 = time.perf_counter()
    try:
        from app.schemas.features import SmartIrrigationRequest
        from app.ml.services.irrigation_service import schedule_irrigation
        req = SmartIrrigationRequest(
            crop="Wheat", weather="Sunny", soil_moisture=30.0,
            temperature=28.0, humidity=45.0
        )
        res = schedule_irrigation(req)
        lat = (time.perf_counter() - t0) * 1000
        assert res.recommendation, "No irrigation recommendation"
        record_check("Smart Irrigation (FAO-56 ETc)", "OK", lat, f"Action: {res.recommendation} ({res.duration_minutes} min)")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Smart Irrigation (FAO-56 ETc)", "FAIL", lat, str(e))

    # 11. Farm Finance & ROI Calculator
    t0 = time.perf_counter()
    try:
        from app.schemas.features import FinanceROIRequest
        from app.ml.services.finance_service import calculate_farm_roi
        req = FinanceROIRequest(
            crop="Wheat", seed_cost=6500.0, fertilizer_cost=12000.0,
            labor_cost=16000.0, machinery_cost=8500.0, other_cost=4500.0,
            expected_revenue=255937.0
        )
        res = calculate_farm_roi(req)
        lat = (time.perf_counter() - t0) * 1000
        assert res.net_profit == 208437.0, "Net profit calculation mismatch"
        record_check("Farm Finance ROI (Analytics)", "OK", lat, f"ROI: {res.roi_percentage:.1f}% | Net: Rs.{res.net_profit:,.0f}")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Farm Finance ROI (Analytics)", "FAIL", lat, str(e))

    # 12. SmartCrop Assistant (Offline GPT & KCC Corpus)
    t0 = time.perf_counter()
    try:
        from app.schemas.features import SmartChatRequest
        from app.ml.services.chat_service import process_chat_message
        req = SmartChatRequest(
            message="What is the best treatment for late blight in tomatoes?",
            language="en", is_voice=False
        )
        res = process_chat_message(req)
        lat = (time.perf_counter() - t0) * 1000
        assert len(res.response_text) > 20, "Empty chat response"
        record_check("SmartCrop Assistant (GPT/KCC)", "OK", lat, f"Intent: {res.intent} | Response generated")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("SmartCrop Assistant (GPT/KCC)", "FAIL", lat, str(e))

    # 13. Weather Service
    t0 = time.perf_counter()
    try:
        from app.ml.services.weather_service import get_weather_forecast
        res = get_weather_forecast(city="Pune")
        lat = (time.perf_counter() - t0) * 1000
        assert len(res.get("forecast_7day", [])) == 7 or len(res.get("forecast_7_day", [])) == 7, "Incomplete forecast"
        record_check("Weather Forecast Service", "OK", lat, f"City: {res['city']} ({res['current_temp']} C)")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Weather Forecast Service", "FAIL", lat, str(e))

    # 14. Multilingual Translation (22 Indian Languages)
    t0 = time.perf_counter()
    try:
        from app.i18n.translator import get_supported_languages, get_all_strings
        langs = get_supported_languages()
        hi_dict = get_all_strings("hi")
        te_dict = get_all_strings("te")
        lat = (time.perf_counter() - t0) * 1000
        assert len(langs) >= 23, "Not all 22 scheduled languages supported"
        assert "app_title" in hi_dict and "app_title" in te_dict
        record_check("Multilingual Engine (22+ Languages)", "OK", lat, f"{len(langs)} languages active, zero-latency dictionaries")
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        record_check("Multilingual Engine (22+ Languages)", "FAIL", lat, str(e))

    total_time = (time.perf_counter() - total_start) * 1000
    passed = sum(1 for r in results if r["status"] == "OK")
    total = len(results)
    
    print("-" * 70)
    print(f"  Summary: {passed}/{total} services operational ({pass_name})")
    print(f"  Total diagnostic time: {total_time:.2f} ms")
    
    return {
        "status": "healthy" if passed == total else "degraded",
        "passed": passed,
        "total": total,
        "total_latency_ms": round(total_time, 2),
        "services": results
    }

def run_system_auto_check():
    print("=" * 70)
    print("  🌱 SmartCrop AI: Automated System Diagnostic & Health Checker")
    print("=" * 70)
    cold_res = run_single_pass("Cold Start Pass")
    warm_res = run_single_pass("Warm In-Memory Pass")
    
    print("=" * 70)
    print(f"  ⚡ PERFORMANCE BENCHMARK RESULT:")
    print(f"  Cold-Start Total Latency : {cold_res['total_latency_ms']:.2f} ms")
    print(f"  Warm In-Memory Latency   : {warm_res['total_latency_ms']:.2f} ms")
    speedup = cold_res['total_latency_ms'] / max(1.0, warm_res['total_latency_ms'])
    print(f"  Speedup Factor           : {speedup:.1f}x Faster with Pre-Warmed In-Memory Models!")
    print("=" * 70)
    
    return warm_res

if __name__ == "__main__":
    result = run_system_auto_check()
    if result["passed"] != result["total"]:
        sys.exit(1)
    sys.exit(0)
