"""
SmartCrop AI - Smart Chat (Multilingual Text & Voice) API Router
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.schemas.features import SmartChatRequest, SmartChatResponse
from app.db.session import get_db
from app.db.models import ChatRecord

router = APIRouter(prefix="/api", tags=["Smart Chat"])

@router.post("/smart-chat", response_model=SmartChatResponse)
def smart_chat_endpoint(req: SmartChatRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.chat_service import process_chat_message
        result = process_chat_message(req)
        # Save conversation to database
        record = ChatRecord(
            user_text=req.message,
            bot_response=result.response_text,
            language=result.language,
            intent=result.intent
        )
        db.add(record)
        db.commit()
        return result
    except Exception as e:
        # Friendly non-crashing fallback
        return SmartChatResponse(
            response_text="Sorry, I encountered an issue processing your question. Please try asking again.",
            intent="system_error",
            language=req.language or "en"
        )
