"""
SmartCrop AI - Fertilizer Recommendation API Router
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.schemas.features import FertilizerRequest, FertilizerResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Fertilizer Recommendation"])

@router.post("/fertilizer-recommendation", response_model=FertilizerResponse)
def fertilizer_recommendation_endpoint(req: FertilizerRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.fertilizer_service import predict_fertilizer
        result = predict_fertilizer(req)
        rec = FeatureResultRecord(
            feature_name="fertilizer_recommendation",
            input_data=req.model_dump(),
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fertilizer advice failure: {str(e)}")
