"""
SmartCrop AI - Crop Recommendation API Router
"""

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.schemas.features import CropRecommendationRequest, CropRecommendationResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Crop Recommendation"])

@router.post("/crop-recommendation", response_model=CropRecommendationResponse)
def crop_recommendation_endpoint(req: CropRecommendationRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.crop_recommendation_service import predict_crop
        result = predict_crop(req)
        # Log result in database
        rec = FeatureResultRecord(
            feature_name="crop_recommendation",
            input_data=req.model_dump(),
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Crop recommendation failure: {str(e)}")
