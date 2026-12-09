"""
SmartCrop AI - Farm Finance & Expense Tracking API Router
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.schemas.features import FinanceROIRequest, FinanceROIResponse
from app.db.session import get_db
from app.db.models import FarmExpenseRecord, FeatureResultRecord

router = APIRouter(prefix="/api", tags=["Farm Finance & Analytics"])

class ExpenseItemCreate(BaseModel):
    crop: str
    category: str
    amount: float
    notes: Optional[str] = None
    date: str

@router.post("/finance-assist", response_model=FinanceROIResponse)
def finance_assist_endpoint(req: FinanceROIRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.finance_service import calculate_farm_roi
        result = calculate_farm_roi(req)
        rec = FeatureResultRecord(
            feature_name="finance_assist",
            input_data=req.model_dump(),
            output_data=result.model_dump()
        )
        db.add(rec)
        db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Finance ROI computation failure: {str(e)}")

@router.get("/finance-expenses")
def list_expenses(db: Session = Depends(get_db)):
    records = db.query(FarmExpenseRecord).order_by(FarmExpenseRecord.id.desc()).all()
    return [
        {
            "id": r.id,
            "crop": r.crop,
            "category": r.category,
            "amount": r.amount,
            "notes": r.notes,
            "date": r.date
        }
        for r in records
    ]

@router.post("/finance-expenses")
def add_expense(item: ExpenseItemCreate, db: Session = Depends(get_db)):
    rec = FarmExpenseRecord(
        crop=item.crop,
        category=item.category,
        amount=item.amount,
        notes=item.notes,
        date=item.date
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return {"status": "success", "id": rec.id}
