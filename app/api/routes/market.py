"""
SmartCrop AI - Market Price Intelligence API Router
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.schemas.features import MarketForecastRequest, MarketForecastResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Market Price Intelligence"])

@router.post("/market-intelligence", response_model=MarketForecastResponse)
@router.post("/market-forecast", response_model=MarketForecastResponse)
def market_intelligence_endpoint(req: MarketForecastRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.market_service import forecast_market_trend
        result = forecast_market_trend(req)
        rec = FeatureResultRecord(
            feature_name="market_intelligence",
            input_data=req.model_dump(),
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Market forecasting failure: {str(e)}")
