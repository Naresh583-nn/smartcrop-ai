"""
SmartCrop AI - Smart Irrigation API Router
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.schemas.features import SmartIrrigationRequest, SmartIrrigationResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Smart Irrigation"])

@router.post("/smart-irrigation", response_model=SmartIrrigationResponse)
def irrigation_endpoint(req: SmartIrrigationRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.irrigation_service import schedule_irrigation
        result = schedule_irrigation(req)
        rec = FeatureResultRecord(
            feature_name="smart_irrigation",
            input_data=req.model_dump(),
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Irrigation scheduler failure: {str(e)}")
