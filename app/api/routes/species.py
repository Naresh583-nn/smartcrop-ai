"""
SmartCrop AI - Plant Species Identification API Router
"""

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.schemas.features import PlantSpeciesResponse
from app.db.session import get_db
from app.db.models import FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Plant Species Identification"])

ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp", "image/jpg"]
MAX_FILE_SIZE = 10 * 1024 * 1024

@router.post("/plant-id", response_model=PlantSpeciesResponse)
@router.post("/plant-species", response_model=PlantSpeciesResponse)
async def plant_species_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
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
        from app.ml.services.plant_species_service import predict_species
        result = predict_species(content)
        rec = FeatureResultRecord(
            feature_name="plant_id",
            input_data={"filename": file.filename},
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Species identification error: {str(e)}")
