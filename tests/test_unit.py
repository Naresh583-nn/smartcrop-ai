"""
SmartCrop AI - Unit Test Suite
Tests Pydantic validation rules, data constraints,
and machine learning prediction services directly.
"""

import pytest
import io
from PIL import Image
from pydantic import ValidationError

from app.schemas.features import (
    CropRecommendationRequest,
    FertilizerRequest,
    YieldPredictionRequest,
    MarketForecastRequest,
    SmartIrrigationRequest,
    FinanceROIRequest,
    SmartChatRequest
)
from app.ml.services.crop_recommendation_service import predict_crop
from app.ml.services.disease_detection_service import predict_disease
from app.ml.services.fertilizer_service import predict_fertilizer
from app.ml.services.yield_service import predict_yield
from app.ml.services.market_service import forecast_market_trend
from app.ml.services.irrigation_service import schedule_irrigation
from app.ml.services.finance_service import calculate_farm_roi
from app.ml.services.chat_service import process_chat_message
from app.ml.services.plant_species_service import predict_species
from app.ml.services.pest_weed_service import predict_pest_weed
from app.ml.services.crop_health_service import analyze_crop_health
from app.i18n.translator import get_supported_languages, get_translations_for_lang


def _create_dummy_image_bytes(color=(34, 139, 34)):
    """Helper to generate dummy RGB image in memory."""
    img = Image.new("RGB", (224, 224), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestPydanticValidation:
    """Tests Pydantic constraints, bounds, and rejection of invalid data (UTC-14)."""

    def test_negative_nitrogen_rejected(self):
        with pytest.raises(ValidationError):
            CropRecommendationRequest(
                N=-10.0,
                P=42.0,
                K=43.0,
                ph=6.5,
                temperature=24.0,
                humidity=80.0,
                rainfall=200.0
            )

    def test_invalid_ph_bounds_rejected(self):
        # pH must reside between 0.0 and 14.0
        with pytest.raises(ValidationError):
            CropRecommendationRequest(
                N=90.0,
                P=42.0,
                K=43.0,
                ph=15.5,
                temperature=24.0,
                humidity=80.0,
                rainfall=200.0
            )

    def test_negative_fertilizer_nutrients_rejected(self):
        with pytest.raises(ValidationError):
            FertilizerRequest(
                crop="Wheat",
                N=-5.0,
                P=20.0,
                K=30.0,
                soil_type="Loamy"
            )

    def test_zero_or_negative_farm_area_rejected(self):
        with pytest.raises(ValidationError):
            YieldPredictionRequest(
                crop="Wheat",
                area_acres=0.0,
                N=120.0,
                P=40.0,
                K=40.0,
                rainfall_mm=600.0
            )

    def test_negative_finance_costs_rejected(self):
        with pytest.raises(ValidationError):
            FinanceROIRequest(
                crop="Wheat",
                seed_cost=-500.0,
                fertilizer_cost=10000.0,
                labor_cost=15000.0,
                machinery_cost=8000.0,
                expected_revenue=50000.0
            )


class TestMLServicesDirect:
    """Direct functional tests of all 11 ML prediction services."""

    def test_crop_recommendation_service(self):
        req = CropRecommendationRequest(
            N=90.0,
            P=42.0,
            K=43.0,
            ph=6.5,
            temperature=20.87,
            humidity=82.0,
            rainfall=202.93
        )
        res = predict_crop(req)
        assert res.recommended_crop != ""
        assert len(res.top_3) == 3
        assert res.confidence > 0.0
        assert res.planting_tips != ""

    def test_disease_detection_service_and_gradcam(self):
        img_bytes = _create_dummy_image_bytes(color=(120, 160, 80))
        res = predict_disease(img_bytes)
        assert res.disease_name != ""
        assert res.confidence >= 0.0
        assert res.severity in ["Low", "Moderate", "High", "Critical"]
        assert res.recommended_fertilizer != ""
        assert res.gradcam_heatmap_base64.startswith("data:image/")

    def test_plant_species_service(self):
        img_bytes = _create_dummy_image_bytes(color=(255, 140, 0))
        res = predict_species(img_bytes)
        assert res.common_name != ""
        assert res.scientific_name != ""
        assert res.confidence >= 0.0

    def test_pest_weed_service(self):
        img_bytes = _create_dummy_image_bytes(color=(60, 100, 40))
        res = predict_pest_weed(img_bytes)
        assert res.type in ["Pest", "Weed"]
        assert res.name != ""
        assert len(res.control_methods) > 0

    def test_crop_health_service(self):
        img_bytes = _create_dummy_image_bytes(color=(34, 139, 34))
        res = analyze_crop_health(img_bytes)
        assert 0.0 <= res.health_score <= 100.0
        assert res.assessment != ""
        assert len(res.maintenance_tips) > 0

    def test_fertilizer_service(self):
        req = FertilizerRequest(
            crop="Wheat",
            N=35.0,
            P=15.0,
            K=20.0,
            soil_type="Loamy",
            temperature=26.0,
            humidity=55.0,
            moisture=38.0
        )
        res = predict_fertilizer(req)
        assert res.fertilizer != ""
        assert res.application_rate != ""

    def test_crop_yield_service(self):
        req = YieldPredictionRequest(
            crop="Wheat",
            area_acres=5.0,
            N=120.0,
            P=45.0,
            K=40.0,
            rainfall_mm=650.0,
            state="Punjab",
            season="Rabi"
        )
        res = predict_yield(req)
        assert res.predicted_yield_per_acre > 0.0
        assert res.total_predicted_yield > 0.0
        assert res.confidence_interval.lower_bound <= res.predicted_yield_per_acre <= res.confidence_interval.upper_bound

    def test_market_service(self):
        req = MarketForecastRequest(crop="Wheat", location="Punjab, India")
        res = forecast_market_trend(req)
        assert res.crop == "Wheat"
        assert len(res.forecast_6month) > 0
        assert res.trend in ["Bullish / Upward", "Bearish / Softening", "Neutral / Steady", "Stable", "Upward", "Downward"]

    def test_irrigation_service(self):
        req = SmartIrrigationRequest(
            crop="Wheat",
            soil_moisture=30.0,
            temperature=28.0,
            humidity=45.0
        )
        res = schedule_irrigation(req)
        assert res.recommendation != ""
        assert res.duration_minutes >= 0
        assert res.crop_kc > 0.0

    def test_finance_service(self):
        req = FinanceROIRequest(
            crop="Wheat",
            seed_cost=6500.0,
            fertilizer_cost=12000.0,
            labor_cost=16000.0,
            machinery_cost=8500.0,
            other_cost=4500.0,
            expected_revenue=255937.0
        )
        res = calculate_farm_roi(req)
        assert res.total_investment == 47500.0
        assert res.net_profit == 255937.0 - 47500.0
        assert res.roi_percentage > 0.0
        assert res.advice != ""

    def test_chat_service_blight_query(self):
        req = SmartChatRequest(
            message="What is the best treatment for late blight in tomatoes?",
            language="en",
            is_voice=False
        )
        res = process_chat_message(req)
        reply = res.response_text.lower()
        assert "mancozeb" in reply or "drainage" in reply or "fungicide" in reply
        assert res.intent != ""

    def test_chat_service_onion_price_query(self):
        req = SmartChatRequest(
            message="What is the current market price for onions?",
            language="en",
            is_voice=False
        )
        res = process_chat_message(req)
        reply = res.response_text.lower()
        assert "onion" in reply or "price" in reply or "1,850" in reply

    def test_chat_service_potato_early_blight_and_bollworm(self):
        blight_res = process_chat_message(
            SmartChatRequest(message="How to treat potato early blight?", language="en", is_voice=False)
        )
        assert "potato early blight" in blight_res.response_text.lower()
        assert blight_res.intent == "disease_treatment"

        pest_res = process_chat_message(
            SmartChatRequest(message="How to control bollworm in cotton?", language="en", is_voice=False)
        )
        assert "bollworm" in pest_res.response_text.lower()
        assert pest_res.intent == "pest_control"

    def test_chat_service_live_market_and_weather_routing(self):
        rice_res = process_chat_message(
            SmartChatRequest(message="What is the mandi price of rice?", language="en", is_voice=False)
        )
        assert "rice" in rice_res.response_text.lower()
        assert rice_res.intent == "market_price"

        weather_res = process_chat_message(
            SmartChatRequest(message="Weather forecast in Pune today", language="en", is_voice=False)
        )
        assert "pune" in weather_res.response_text.lower()
        assert "°c" in weather_res.response_text.lower()
        assert weather_res.intent == "weather_query"

        hi_res = process_chat_message(
            SmartChatRequest(message="hi", language="en", is_voice=False)
        )
        assert hi_res.intent == "greeting"
        assert "welcome" in hi_res.response_text.lower()
        assert "npk" not in hi_res.response_text.lower()


class TestLocalization:
    """Tests 22 Indian languages and translation retrieval."""

    def test_all_22_languages_configured(self):
        langs = get_supported_languages()
        assert len(langs) >= 23  # en + 22 Indian languages
        assert "hi" in langs
        assert "te" in langs
        assert "bn" in langs
        assert "ta" in langs
        assert "mr" in langs

    def test_hindi_translations_available(self):
        hi_dict = get_translations_for_lang("hi")
        assert "app_title" in hi_dict
        assert "nav_crop_rec" in hi_dict
