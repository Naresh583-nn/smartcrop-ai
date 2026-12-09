"""
SmartCrop AI - Pest & Weed Control API Router
"""

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.schemas.features import PestWeedResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Pest & Weed Control"])

ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp", "image/jpg"]
MAX_FILE_SIZE = 10 * 1024 * 1024

@router.post("/pest-weed-control", response_model=PestWeedResponse)
@router.post("/pest-weed", response_model=PestWeedResponse)
async def pest_weed_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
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
        from app.ml.services.pest_weed_service import predict_pest_weed
        result = predict_pest_weed(content)
        rec = FeatureResultRecord(
            feature_name="pest_weed_control",
            input_data={"filename": file.filename},
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pest/Weed identification error: {str(e)}")
