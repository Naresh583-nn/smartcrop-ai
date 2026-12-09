"""
SmartCrop AI - Crop Health Monitor API Router
"""

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.schemas.features import CropHealthResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Crop Health Monitor"])

ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp", "image/jpg"]
MAX_FILE_SIZE = 10 * 1024 * 1024

@router.post("/crop-health-monitor", response_model=CropHealthResponse)
@router.post("/crop-health", response_model=CropHealthResponse)
async def crop_health_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Please upload a JPG or PNG image."
        )

    content = await file.read()
    if len(content) == 0 or len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File size must be greater than 0 and less than 10MB."
        )

    try:
        from app.ml.services.crop_health_service import analyze_crop_health
        result = analyze_crop_health(content)
        rec = FeatureResultRecord(
            feature_name="crop_health_monitor",
            input_data={"filename": file.filename},
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Crop health analysis error: {str(e)}")
