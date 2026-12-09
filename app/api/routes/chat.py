"""
SmartCrop AI - Smart Chat (Multilingual Text & Voice) API Router
"""

import logging
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.schemas.features import SmartChatRequest, SmartChatResponse
from app.db.session import get_db
from app.db.models import ChatRecord

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Smart Chat"])

@router.post("/smart-chat", response_model=SmartChatResponse)
def smart_chat_endpoint(req: SmartChatRequest, db: Session = Depends(get_db)):
    try:
        from app.ml.services.chat_service import process_chat_message
        result = process_chat_message(req)
        # Save conversation to database without failing the chat response if DB write errors
        try:
            record = ChatRecord(
                user_text=req.message,
                bot_response=result.response_text,
                language=result.language,
                intent=result.intent
            )
            db.add(record)
            db.commit()
        except Exception as db_err:
            db.rollback()
            logger.warning(f"Failed to persist chat record: {db_err}")
        return result
    except Exception as e:
        logger.error(f"Smart chat endpoint error: {e}")
        # Friendly non-crashing fallback
        return SmartChatResponse(
            response_text="Sorry, I encountered an issue processing your question. Please try asking again.",
            intent="system_error",
            language=req.language or "en"
        )
