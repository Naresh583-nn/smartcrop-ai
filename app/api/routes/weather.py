"""
SmartCrop AI - Weather Forecasting API Router
"""

from fastapi import APIRouter, Query, HTTPException

router = APIRouter(prefix="/api", tags=["Weather Forecasting"])

@router.get("/weather")
def weather_endpoint(city: str = Query("Pune", description="City or district name"), state: str = Query(None, description="State or district")):
    try:
        from app.ml.services.weather_service import get_weather_forecast
        query_location = state or city or "Pune"
        data = get_weather_forecast(query_location)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Weather service error: {str(e)}")
