"""
SmartCrop AI - Pydantic Request & Response Schemas
Validates all incoming payloads with strict type constraints,
field ranges (e.g. non-negative Nitrogen, valid pH 0-14),
and defines structured JSON return envelopes.
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field, field_validator

# -------------------------------------------------------------
# 1. Crop Recommendation Schemas
# -------------------------------------------------------------
class CropRecommendationRequest(BaseModel):
    N: float = Field(..., ge=0, le=250, description="Soil Nitrogen (mg/kg or kg/ha)")
    P: float = Field(..., ge=0, le=250, description="Soil Phosphorus (mg/kg or kg/ha)")
    K: float = Field(..., ge=0, le=300, description="Soil Potassium (mg/kg or kg/ha)")
    ph: float = Field(..., ge=0.0, le=14.0, description="Soil pH index [0.0 - 14.0]")
    location: Optional[str] = Field("Punjab, India", description="Farmer district/state or regional agro-climatic zone")
    weather_season: Optional[str] = Field("Monsoon season", description="Current or anticipated cropping season")
    temperature: Optional[float] = Field(None, ge=-10.0, le=60.0)
    humidity: Optional[float] = Field(None, ge=0.0, le=100.0)
    rainfall: Optional[float] = Field(None, ge=0.0, le=4000.0)

    @field_validator('N', 'P', 'K')
    def validate_positive_nutrients(cls, v, info):
        if v < 0:
            raise ValueError(f"{info.field_name} must be non-negative (>= 0).")
        return v

    @field_validator('ph')
    def validate_ph(cls, v):
        if not (0.0 <= v <= 14.0):
            raise ValueError("Soil pH must reside between 0.0 and 14.0.")
        return v

class CropProb(BaseModel):
    crop: str
    probability: float

class CropRecommendationResponse(BaseModel):
    recommended_crop: str
    confidence: float
    top_3: List[CropProb]
    reasoning: str
    planting_tips: str
    feature_importances: Dict[str, float]

# -------------------------------------------------------------
# 2. Plant Disease Schemas
# -------------------------------------------------------------
class DiseaseDetectionResponse(BaseModel):
    disease_name: str
    display_name: str
    confidence: float
    severity: str
    recommended_fertilizer: str
    chemical_treatment: str
    organic_treatment: str
    preventive_measures: str
    gradcam_heatmap_base64: Optional[str] = None

# -------------------------------------------------------------
# 3. Plant Species Schemas
# -------------------------------------------------------------
class PlantSpeciesResponse(BaseModel):
    common_name: str
    scientific_name: str
    family: str
    confidence: float
    description: str

# -------------------------------------------------------------
# 4. Pest & Weed Schemas
# -------------------------------------------------------------
class PestWeedResponse(BaseModel):
    type: str  # "Pest" or "Weed"
    name: str
    scientific_name: str
    confidence: float
    description: str
    damage_symptoms: str
    control_methods: List[str]

# -------------------------------------------------------------
# 5. Crop Health Monitor Schemas
# -------------------------------------------------------------
class CropHealthResponse(BaseModel):
    health_score: float
    assessment: str
    green_leaf_index: float
    foliar_uniformity: float
    maintenance_tips: List[str]

# -------------------------------------------------------------
# 6. Fertilizer Recommendation Schemas
# -------------------------------------------------------------
class FertilizerRequest(BaseModel):
    crop: str = Field(..., description="Target crop (e.g. Rice, Wheat, Maize)")
    N: float = Field(..., ge=0, description="Current soil Nitrogen")
    P: float = Field(..., ge=0, description="Current soil Phosphorus")
    K: float = Field(..., ge=0, description="Current soil Potassium")
    soil_type: Optional[str] = Field("Loamy", description="Soil texture category")
    temperature: Optional[float] = Field(26.0, ge=-10.0, le=55.0)
    humidity: Optional[float] = Field(65.0, ge=0.0, le=100.0)
    moisture: Optional[float] = Field(45.0, ge=0.0, le=100.0)

    @field_validator('N', 'P', 'K')
    def validate_fert_nutrients(cls, v):
        if v < 0:
            raise ValueError("Nutrient values must be non-negative.")
        return v

class FertilizerResponse(BaseModel):
    fertilizer: str
    application_rate: str
    timing: str
    reasoning: str

# -------------------------------------------------------------
# 7. Crop Yield Prediction Schemas
# -------------------------------------------------------------
class YieldPredictionRequest(BaseModel):
    crop: str = Field(..., description="Crop name (e.g. Rice, Wheat)")
    area_acres: float = Field(..., gt=0, description="Cultivated land area in acres")
    N: float = Field(..., ge=0, description="Nitrogen application")
    P: float = Field(..., ge=0, description="Phosphorus application")
    K: float = Field(..., ge=0, description="Potassium application")
    rainfall_mm: float = Field(..., ge=0, description="Seasonal rainfall in mm")
    state: Optional[str] = Field("Punjab", description="State or province")
    season: Optional[str] = Field("Kharif", description="Agricultural season")

    @field_validator('area_acres')
    def validate_area(cls, v):
        if v <= 0:
            raise ValueError("Cultivation area must be greater than zero.")
        return v

class ConfidenceInterval(BaseModel):
    lower_bound: float
    upper_bound: float

class YieldPredictionResponse(BaseModel):
    predicted_yield_per_acre: float
    total_predicted_yield: float
    confidence_interval: ConfidenceInterval
    confidence_score: float
    advice: str

# -------------------------------------------------------------
# 8. Market Price Intelligence Schemas
# -------------------------------------------------------------
class MarketForecastRequest(BaseModel):
    crop: str = Field(..., description="Commodity name (e.g. Wheat, Onion, Tomato)")
    location: Optional[str] = Field("Pune, India", description="Farmer reference location")

class WeeklyPoint(BaseModel):
    date: str
    price: float

class MandiRank(BaseModel):
    mandi: str
    state: str
    distance_km: int
    modal_price: float
    net_price: float

class MarketForecastResponse(BaseModel):
    crop: str
    current_price: float
    trend: str
    forecast_6month: List[WeeklyPoint]
    best_mandis: List[MandiRank]

# -------------------------------------------------------------
# 9. Smart Irrigation Schemas
# -------------------------------------------------------------
class SmartIrrigationRequest(BaseModel):
    crop: str = Field(..., description="Cultivated crop")
    weather: Optional[str] = Field("Sunny, 35°C", description="Ambient weather descriptor")
    soil_moisture: float = Field(..., ge=0, le=100, description="Soil moisture sensor percentage")
    temperature: Optional[float] = Field(35.0, ge=-10.0, le=55.0)
    humidity: Optional[float] = Field(45.0, ge=0.0, le=100.0)

class SmartIrrigationResponse(BaseModel):
    recommendation: str
    duration_minutes: int
    crop_kc: float
    evapotranspiration_etc: float
    reasoning: str

# -------------------------------------------------------------
# 10. Farm Finance Schemas
# -------------------------------------------------------------
class FinanceROIRequest(BaseModel):
    crop: str = Field("Wheat", description="Crop identifier")
    seed_cost: float = Field(..., ge=0)
    fertilizer_cost: float = Field(..., ge=0)
    labor_cost: float = Field(..., ge=0)
    machinery_cost: Optional[float] = Field(0.0, ge=0)
    other_cost: Optional[float] = Field(0.0, ge=0)
    expected_revenue: float = Field(..., ge=0)

class FinanceROIResponse(BaseModel):
    total_investment: float
    expected_revenue: float
    net_profit: float
    roi_percentage: float
    advice: str

# -------------------------------------------------------------
# 11. Smart Chat Schemas
# -------------------------------------------------------------
class SmartChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Farmer text query")
    language: Optional[str] = Field("en", description="ISO 639-1 language code")
    is_voice: Optional[bool] = Field(False, description="Whether query was voice originated")
    audio_base64: Optional[str] = Field(None, description="Raw speech audio base64 if STT needed")

class SmartChatResponse(BaseModel):
    response_text: str
    intent: str
    language: str
    audio_response_base64: Optional[str] = None
