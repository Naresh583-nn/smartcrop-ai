"""
SmartCrop AI - Plant Disease Detection API Router
"""

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.schemas.features import DiseaseDetectionResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Disease Detection"])

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp", "image/jpg"]

@router.post("/disease-detection", response_model=DiseaseDetectionResponse)
async def disease_detection_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type '{file.content_type}'. Please upload a valid JPG, PNG, or WEBP image."
        )

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File size exceeds maximum permitted limit of 10MB."
        )

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty."
        )

    try:
        from app.ml.services.disease_detection_service import predict_disease
        result = predict_disease(content)
        # Log in DB (omit large base64 heatmap in DB for storage efficiency)
        clean_output = result.model_dump()
        clean_output['gradcam_heatmap_base64'] = "[HEATMAP_AVAILABLE]"
        rec = FeatureResultRecord(
            feature_name="disease_detection",
            input_data={"filename": file.filename, "size_bytes": len(content)},
            output_data=clean_output
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Disease diagnosis error: {str(e)}")
