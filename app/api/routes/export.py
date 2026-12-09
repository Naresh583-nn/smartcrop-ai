"""
SmartCrop AI - Data Export API Router
Exports chat history and feature results as structured JSON downloads.
"""

import json
from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.db.models import ChatRecord, FeatureResultRecord

router = APIRouter(prefix="/api/export", tags=["Data Export"])

@router.get("/counts")
def export_counts(db: Session = Depends(get_db)):
    chat_count = db.query(ChatRecord).count()
    feature_count = db.query(FeatureResultRecord).count()
    return {"chat_count": chat_count, "feature_count": feature_count}

@router.get("/chat")
def export_chat_history(db: Session = Depends(get_db)):
    records = db.query(ChatRecord).order_by(ChatRecord.id.asc()).all()
    if not records:
        raise HTTPException(status_code=404, detail="No chat history found to export.")

    data = [
        {
            "id": r.id,
            "user_query": r.user_text,
            "assistant_reply": r.bot_response,
            "language": r.language,
            "intent": r.intent,
            "timestamp": r.created_at.isoformat() if r.created_at else None
        }
        for r in records
    ]
    json_bytes = json.dumps(data, indent=2, ensure_ascii=False).encode('utf-8')
    return Response(
        content=json_bytes,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=smartcrop_chat_history.json"}
    )

@router.get("/features")
def export_feature_results(db: Session = Depends(get_db)):
    records = db.query(FeatureResultRecord).order_by(FeatureResultRecord.id.asc()).all()
    if not records:
        raise HTTPException(status_code=404, detail="No feature results found to export.")

    data = [
        {
            "id": r.id,
            "feature": r.feature_name,
            "input": r.input_data,
            "output": r.output_data,
            "timestamp": r.created_at.isoformat() if r.created_at else None
        }
        for r in records
    ]
    json_bytes = json.dumps(data, indent=2, ensure_ascii=False).encode('utf-8')
    return Response(
        content=json_bytes,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=smartcrop_feature_results.json"}
    )
