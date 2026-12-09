"""
SmartCrop AI - Test Runner & Verification
Executes all integration tests (UTC-01 through UTC-25) and unit tests directly with unbuffered live reporting.
"""

import sys
import time
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "smartcrop_mpl"))

def run_all_tests():
    print("=" * 70, flush=True)
    print("  🧪 Running SmartCrop AI Comprehensive Test Suite", flush=True)
    print("=" * 70, flush=True)
    
    start_time = time.perf_counter()
    passed = 0
    failed = 0
    errors = []

    # Import test suites
    from tests.test_unit import TestPydanticValidation, TestLocalization, TestMLServicesDirect
    from tests.test_integration import TestSmartCropIntegrationCases

    # 1. Unit Tests - Pydantic Validation
    pydantic_tester = TestPydanticValidation()
    unit_methods = [
        ("test_negative_nitrogen_rejected", pydantic_tester.test_negative_nitrogen_rejected),
        ("test_invalid_ph_bounds_rejected", pydantic_tester.test_invalid_ph_bounds_rejected),
        ("test_negative_fertilizer_nutrients_rejected", pydantic_tester.test_negative_fertilizer_nutrients_rejected),
        ("test_zero_or_negative_farm_area_rejected", pydantic_tester.test_zero_or_negative_farm_area_rejected),
        ("test_negative_finance_costs_rejected", pydantic_tester.test_negative_finance_costs_rejected),
    ]

    # 2. Unit Tests - Localization
    loc_tester = TestLocalization()
    unit_methods.extend([
        ("test_all_22_languages_configured", loc_tester.test_all_22_languages_configured),
        ("test_hindi_translations_available", loc_tester.test_hindi_translations_available),
    ])

    # 3. Unit Tests - ML Services Direct
    ml_tester = TestMLServicesDirect()
    unit_methods.extend([
        ("test_crop_recommendation_service", ml_tester.test_crop_recommendation_service),
        ("test_disease_detection_service_and_gradcam", ml_tester.test_disease_detection_service_and_gradcam),
        ("test_fertilizer_service", ml_tester.test_fertilizer_service),
        ("test_crop_yield_service", ml_tester.test_crop_yield_service),
        ("test_market_service", ml_tester.test_market_service),
        ("test_pest_weed_service", ml_tester.test_pest_weed_service),
        ("test_plant_species_service", ml_tester.test_plant_species_service),
        ("test_crop_health_service", ml_tester.test_crop_health_service),
        ("test_irrigation_service", ml_tester.test_irrigation_service),
        ("test_finance_service", ml_tester.test_finance_service),
        ("test_chat_service_blight_query", ml_tester.test_chat_service_blight_query),
        ("test_chat_service_onion_price_query", ml_tester.test_chat_service_onion_price_query),
    ])

    print("--- Running Unit Tests ---", flush=True)
    for name, method in unit_methods:
        t0 = time.perf_counter()
        try:
            method()
            lat = (time.perf_counter() - t0) * 1000
            passed += 1
            print(f"  [PASS] {name:<45} ({lat:.1f} ms)", flush=True)
        except Exception as e:
            lat = (time.perf_counter() - t0) * 1000
            failed += 1
            errors.append((name, str(e)))
            print(f"  [FAIL] {name:<45} ({lat:.1f} ms): {e}", flush=True)

    # 4. Integration Tests - UTC-01 through UTC-25
    integration_tester = TestSmartCropIntegrationCases()
    utc_methods = [
        ("test_utc_01_crop_recommendation", integration_tester.test_utc_01_crop_recommendation),
        ("test_utc_02_disease_detection_gradcam", integration_tester.test_utc_02_disease_detection_gradcam),
        ("test_utc_03_fertilizer_deficit_advice", integration_tester.test_utc_03_fertilizer_deficit_advice),
        ("test_utc_04_smart_chat_blight_query", integration_tester.test_utc_04_smart_chat_blight_query),
        ("test_utc_05_smart_chat_onion_price", integration_tester.test_utc_05_smart_chat_onion_price),
        ("test_utc_06_crop_yield_prediction", integration_tester.test_utc_06_crop_yield_prediction),
        ("test_utc_07_market_price_forecast", integration_tester.test_utc_07_market_price_forecast),
        ("test_utc_08_pest_and_weed_classification", integration_tester.test_utc_08_pest_and_weed_classification),
        ("test_utc_09_smart_irrigation_scheduling", integration_tester.test_utc_09_smart_irrigation_scheduling),
        ("test_utc_10_plant_species_identification", integration_tester.test_utc_10_plant_species_identification),
        ("test_utc_11_farm_finance_roi_advisory", integration_tester.test_utc_11_farm_finance_roi_advisory),
        ("test_utc_12_multilingual_translation_api", integration_tester.test_utc_12_multilingual_translation_api),
        ("test_utc_13_crop_health_radiometry", integration_tester.test_utc_13_crop_health_radiometry),
        ("test_utc_14_form_negative_nutrients_rejected", integration_tester.test_utc_14_form_negative_nutrients_rejected),
        ("test_utc_15_data_export_downloads", integration_tester.test_utc_15_data_export_downloads),
        ("test_utc_16_features_carousel_and_page", integration_tester.test_utc_16_features_carousel_and_page),
        ("test_utc_17_mobile_drawer_side_sheet", integration_tester.test_utc_17_mobile_drawer_side_sheet),
        ("test_utc_18_voice_audio_interaction", integration_tester.test_utc_18_voice_audio_interaction),
        ("test_utc_19_file_upload_validation", integration_tester.test_utc_19_file_upload_validation),
        ("test_utc_20_export_empty_state_handling", integration_tester.test_utc_20_export_empty_state_handling),
        ("test_utc_21_weather_endpoint", integration_tester.test_utc_21_weather_endpoint),
        ("test_utc_22_audio_mute_and_volume_controls", integration_tester.test_utc_22_audio_mute_and_volume_controls),
        ("test_utc_23_active_navigation_highlighting", integration_tester.test_utc_23_active_navigation_highlighting),
        ("test_utc_24_form_default_data_prefill", integration_tester.test_utc_24_form_default_data_prefill),
        ("test_utc_25_result_persistence", integration_tester.test_utc_25_result_persistence),
    ]

    print("\n--- Running Integration Tests (UTC-01 through UTC-25) ---", flush=True)
    for name, method in utc_methods:
        t0 = time.perf_counter()
        try:
            method()
            lat = (time.perf_counter() - t0) * 1000
            passed += 1
            print(f"  [PASS] {name:<45} ({lat:.1f} ms)", flush=True)
        except Exception as e:
            lat = (time.perf_counter() - t0) * 1000
            failed += 1
            errors.append((name, str(e)))
            print(f"  [FAIL] {name:<45} ({lat:.1f} ms): {e}", flush=True)

    elapsed = (time.perf_counter() - start_time) * 1000
    total = passed + failed
    print("-" * 70, flush=True)
    print(f"  Final Results: {passed}/{total} passed ({passed/total*100:.1f}%) in {elapsed:.2f}ms", flush=True)
    print("=" * 70, flush=True)

    if failed > 0:
        print("\nFailures:", flush=True)
        for name, err in errors:
            print(f"- {name}: {err}", flush=True)
        return False
    return True

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
