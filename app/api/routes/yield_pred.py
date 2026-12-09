"""
SmartCrop AI - Crop Yield Prediction API Router
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.schemas.features import YieldPredictionRequest, YieldPredictionResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Crop Yield Prediction"])

@router.post("/crop-yield-prediction", response_model=YieldPredictionResponse)
@router.post("/crop-yield", response_model=YieldPredictionResponse)
def yield_prediction_endpoint(req: YieldPredictionRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.yield_service import predict_yield
        result = predict_yield(req)
        rec = FeatureResultRecord(
            feature_name="crop_yield_prediction",
            input_data=req.model_dump(),
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Yield prediction failure: {str(e)}")
