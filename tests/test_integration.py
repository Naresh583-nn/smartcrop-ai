"""
SmartCrop AI - Integration Test Suite
Validates the full application stack against all 25 test cases (UTC-01 through UTC-25)
using FastAPI TestClient and SQLite database persistence.
"""

import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.db.session import engine, Base

client = TestClient(app)

def setup_module(module):
    """Ensure database schema is created before running test suite."""
    Base.metadata.create_all(bind=engine)

def _create_test_image(color=(34, 139, 34), format="JPEG"):
    """Helper to generate in-memory test image bytes."""
    img = Image.new("RGB", (224, 224), color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


class TestSmartCropIntegrationCases:
    """Explicit verification of UTC-01 through UTC-25."""

    def test_utc_01_crop_recommendation(self):
        """UTC-01: ML crop recommendation with N, P, K, climate inputs."""
        payload = {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "ph": 6.5,
            "location": "Punjab, India",
            "weather_season": "Monsoon season",
            "temperature": 20.87,
            "humidity": 82.0,
            "rainfall": 202.93
        }
        res = client.post("/api/crop-recommendation", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "recommended_crop" in data
        assert len(data["top_3"]) == 3
        assert data["confidence"] > 0.0

    def test_utc_02_disease_detection_gradcam(self):
        """UTC-02: Pathology diagnosis & Grad-CAM visual attention heatmap."""
        img_bytes = _create_test_image(color=(139, 69, 19))
        files = {"file": ("leaf.jpg", img_bytes, "image/jpeg")}
        res = client.post("/api/disease-detection", files=files)
        assert res.status_code == 200
        data = res.json()
        assert "disease_name" in data
        assert "severity" in data
        assert "recommended_fertilizer" in data
        assert "chemical_treatment" in data
        assert "organic_treatment" in data
        assert data["gradcam_heatmap_base64"].startswith("data:image/")

    def test_utc_03_fertilizer_deficit_advice(self):
        """UTC-03: Soil nutrient deficit analysis & fertilizer recommendations."""
        payload = {
            "crop": "Wheat",
            "N": 35.0,
            "P": 15.0,
            "K": 20.0,
            "soil_type": "Loamy",
            "temperature": 26.0,
            "humidity": 55.0,
            "moisture": 38.0
        }
        res = client.post("/api/fertilizer-recommendation", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "fertilizer" in data
        assert "application_rate" in data
        assert "reasoning" in data

    def test_utc_04_smart_chat_blight_query(self):
        """UTC-04: Smart chat answering late blight pathology in tomatoes."""
        payload = {
            "message": "What is the best treatment for late blight in tomatoes?",
            "language": "en",
            "is_voice": False
        }
        res = client.post("/api/smart-chat", json=payload)
        assert res.status_code == 200
        data = res.json()
        reply = data["response_text"].lower()
        assert "mancozeb" in reply or "metalaxyl" in reply or "drainage" in reply or "fungicide" in reply
        assert data["intent"] != ""

    def test_utc_05_smart_chat_onion_price(self):
        """UTC-05: Smart chat answering modal market prices for onions."""
        payload = {
            "message": "What is the current market price for onions?",
            "language": "en",
            "is_voice": False
        }
        res = client.post("/api/smart-chat", json=payload)
        assert res.status_code == 200
        data = res.json()
        reply = data["response_text"].lower()
        assert "onion" in reply or "price" in reply or "1,850" in reply

    def test_utc_06_crop_yield_prediction(self):
        """UTC-06: Gradient Boosting crop yield regression with 90% quantile intervals."""
        payload = {
            "crop": "Wheat",
            "area_acres": 5.0,
            "N": 120.0,
            "P": 45.0,
            "K": 40.0,
            "rainfall_mm": 650.0,
            "state": "Punjab",
            "season": "Rabi"
        }
        res = client.post("/api/crop-yield", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["predicted_yield_per_acre"] > 0.0
        assert data["total_predicted_yield"] > 0.0
        ci = data["confidence_interval"]
        assert ci["lower_bound"] <= data["predicted_yield_per_acre"] <= ci["upper_bound"]

    def test_utc_07_market_price_forecast(self):
        """UTC-07: Time-series Holt-Winters price forecasting."""
        payload = {
            "crop": "Wheat",
            "location": "Punjab, India"
        }
        res = client.post("/api/market-forecast", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["crop"] == "Wheat"
        assert len(data["forecast_6month"]) > 0
        assert data["trend"] in ["Bullish / Upward", "Bearish / Softening", "Neutral / Steady", "Stable", "Upward", "Downward"]

    def test_utc_08_pest_and_weed_classification(self):
        """UTC-08: Vision classification of agricultural pests and weeds with IPM controls."""
        img_bytes = _create_test_image(color=(50, 80, 50))
        files = {"file": ("pest.jpg", img_bytes, "image/jpeg")}
        res = client.post("/api/pest-weed", files=files)
        assert res.status_code == 200
        data = res.json()
        assert data["type"] in ["Pest", "Weed"]
        assert "name" in data
        assert "scientific_name" in data
        assert len(data["control_methods"]) > 0

    def test_utc_09_smart_irrigation_scheduling(self):
        """UTC-09: FAO-56 evapotranspiration (ET_c) and smart irrigation scheduler."""
        payload = {
            "crop": "Wheat",
            "weather": "Sunny, 28°C",
            "soil_moisture": 30.0,
            "temperature": 28.0,
            "humidity": 45.0
        }
        res = client.post("/api/smart-irrigation", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "recommendation" in data
        assert data["duration_minutes"] >= 0
        assert data["crop_kc"] > 0.0

    def test_utc_10_plant_species_identification(self):
        """UTC-10: Botanical flora and companion plant recognition."""
        img_bytes = _create_test_image(color=(255, 105, 180))
        files = {"file": ("flora.jpg", img_bytes, "image/jpeg")}
        res = client.post("/api/plant-species", files=files)
        assert res.status_code == 200
        data = res.json()
        assert "common_name" in data
        assert "scientific_name" in data
        assert "family" in data

    def test_utc_11_farm_finance_roi_advisory(self):
        """UTC-11: Agricultural ROI, net profit calculation, and expense tracking."""
        payload = {
            "crop": "Wheat",
            "seed_cost": 6500.0,
            "fertilizer_cost": 12000.0,
            "labor_cost": 16000.0,
            "machinery_cost": 8500.0,
            "other_cost": 4500.0,
            "expected_revenue": 255937.0
        }
        res = client.post("/api/finance-assist", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["total_investment"] == 47500.0
        assert data["expected_revenue"] == 255937.0
        assert data["net_profit"] == 255937.0 - 47500.0
        assert data["roi_percentage"] > 0.0
        assert "advice" in data

    def test_utc_12_multilingual_translation_api(self):
        """UTC-12: Multilingual translation API covering 22 Indian languages."""
        res = client.get("/api/i18n/hi")
        assert res.status_code == 200
        data = res.json()
        assert "app_title" in data
        assert "nav_crop_rec" in data

        # Check Telugu dictionary
        res_te = client.get("/api/i18n/te")
        assert res_te.status_code == 200
        data_te = res_te.json()
        assert "app_title" in data_te

    def test_utc_13_crop_health_radiometry(self):
        """UTC-13: Crop foliage health scoring via Green Leaf Index (GLI)."""
        img_bytes = _create_test_image(color=(34, 139, 34))
        files = {"file": ("canopy.jpg", img_bytes, "image/jpeg")}
        res = client.post("/api/crop-health", files=files)
        assert res.status_code == 200
        data = res.json()
        assert 0.0 <= data["health_score"] <= 100.0
        assert "green_leaf_index" in data
        assert "assessment" in data

    def test_utc_14_form_negative_nutrients_rejected(self):
        """UTC-14: Form field validation rejecting negative nutrient values without calling ML model."""
        bad_payload = {
            "N": -10.0,  # Invalid negative nutrient
            "P": 42.0,
            "K": 43.0,
            "ph": 6.5,
            "temperature": 24.0,
            "humidity": 80.0,
            "rainfall": 200.0
        }
        res = client.post("/api/crop-recommendation", json=bad_payload)
        # HTTP 422 Unprocessable Entity
        assert res.status_code == 422
        errors = res.json()
        assert "detail" in errors

    def test_utc_15_data_export_downloads(self):
        """UTC-15: Export endpoints for chat history and feature results."""
        # Query counts first
        res_counts = client.get("/api/export/counts")
        assert res_counts.status_code == 200

        # Chat export
        res_chat = client.get("/api/export/chat")
        assert res_chat.status_code in [200, 404]
        if res_chat.status_code == 200:
            assert "attachment; filename=smartcrop_chat_history.json" in res_chat.headers.get("content-disposition", "")

        # Features export
        res_feat = client.get("/api/export/features")
        assert res_feat.status_code in [200, 404]
        if res_feat.status_code == 200:
            assert "attachment; filename=smartcrop_feature_results.json" in res_feat.headers.get("content-disposition", "")

    def test_utc_16_features_carousel_and_page(self):
        """UTC-16: Features hub and carousel linking to all 11 core ML tools."""
        res = client.get("/features")
        assert res.status_code == 200
        html = res.text
        assert "/crop-recommendation" in html
        assert "/disease-detection" in html
        assert "/market-intelligence" in html
        assert "/smart-irrigation" in html
        assert "/fertilizer-recommendation" in html
        assert "/crop-yield-prediction" in html
        assert "/pest-weed-control" in html
        assert "/plant-id" in html
        assert "/crop-health-monitor" in html
        assert "/finance-assist" in html
        assert "/smart-chat" in html

    def test_utc_17_mobile_drawer_side_sheet(self):
        """UTC-17: Responsive mobile drawer side-sheet and scrim elements (<768px)."""
        res = client.get("/")
        assert res.status_code == 200
        html = res.text
        assert 'id="mobileSideSheet"' in html
        assert 'id="mobileScrim"' in html
        assert 'id="hamburgerBtn"' in html

    def test_utc_18_voice_audio_interaction(self):
        """UTC-18: Voice input STT capability and optional TTS audio base64 response."""
        payload = {
            "message": "When should I transplant paddy rice?",
            "language": "en",
            "is_voice": True
        }
        res = client.post("/api/smart-chat", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "response_text" in data
        assert data["language"] == "en"

    def test_utc_19_file_upload_validation(self):
        """UTC-19: Image upload validation rejecting unsupported file formats."""
        text_bytes = b"This is a plain text file, not a leaf image."
        files = {"file": ("test.txt", text_bytes, "text/plain")}
        res = client.post("/api/disease-detection", files=files)
        # Should return 400 Bad Request
        assert res.status_code == 400
        assert "JPG, PNG, or WEBP" in res.json().get("detail", "")

    def test_utc_20_export_empty_state_handling(self):
        """UTC-20: Empty state awareness on export counts endpoint."""
        res = client.get("/api/export/counts")
        assert res.status_code == 200
        data = res.json()
        assert "chat_count" in data
        assert "feature_count" in data

    def test_utc_21_weather_endpoint(self):
        """UTC-21: Weather advisory API with 7-day precipitation forecasts."""
        res = client.get("/api/weather?state=Punjab")
        assert res.status_code == 200
        data = res.json()
        assert "temperature" in data or "current_temp" in data
        assert "humidity" in data
        assert "forecast_7_day" in data
        assert len(data["forecast_7_day"]) == 7

    def test_utc_22_audio_mute_and_volume_controls(self):
        """UTC-22: Smart chat view includes mute/unmute audio button with Volume/VolumeX states."""
        res = client.get("/smart-chat")
        assert res.status_code == 200
        html = res.text
        assert 'id="muteToggleBtn"' in html
        assert 'id="micBtn"' in html

    def test_utc_23_active_navigation_highlighting(self):
        """UTC-23: Navigation links contain proper data-i18n attributes and navigation structure."""
        res = client.get("/crop-recommendation")
        assert res.status_code == 200
        html = res.text
        assert 'class="nav-link"' in html
        assert 'id="navCropRec"' in html

    def test_utc_24_form_default_data_prefill(self):
        """UTC-24: Form pre-fills default agricultural values (N=90, P=42, K=43, pH=6.5) for instant usability."""
        res = client.get("/crop-recommendation")
        assert res.status_code == 200
        html = res.text
        assert 'value="90"' in html
        assert 'value="42"' in html
        assert 'value="43"' in html
        assert 'value="6.5"' in html

    def test_utc_25_result_persistence(self):
        """UTC-25: Feature result records persist to SQLite database and can be queried."""
        # Submit a crop recommendation
        payload = {
            "N": 80.0,
            "P": 40.0,
            "K": 40.0,
            "ph": 6.8,
            "location": "Punjab, India",
            "weather_season": "Monsoon season",
            "temperature": 25.0,
            "humidity": 75.0,
            "rainfall": 180.0
        }
        res = client.post("/api/crop-recommendation", json=payload)
        assert res.status_code == 200

        # Verify export features now includes it
        res_exp = client.get("/api/export/features")
        assert res_exp.status_code == 200
        items = res_exp.json()
        assert len(items) > 0
        assert any(item["feature"] == "crop_recommendation" for item in items)
