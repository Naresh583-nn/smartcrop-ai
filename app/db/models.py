"""
SmartCrop AI - SQLAlchemy Database Models
Stores chat messages, feature predictions, and farm financial expenses.
"""

from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, JSON
from app.db.session import Base

class ChatRecord(Base):
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), index=True, default="default")
    user_text = Column(Text, nullable=False)
    bot_response = Column(Text, nullable=False)
    language = Column(String(16), default="en")
    intent = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class FeatureResultRecord(Base):
    __tablename__ = "feature_results"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), index=True, default="default")
    feature_name = Column(String(64), index=True, nullable=False)
    input_data = Column(JSON, nullable=False)
    output_data = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class FarmExpenseRecord(Base):
    __tablename__ = "farm_expenses"

    id = Column(Integer, primary_key=True, index=True)
    crop = Column(String(64), nullable=False)
    category = Column(String(64), nullable=False)  # seed, fertilizer, labor, machinery, other
    amount = Column(Float, nullable=False)
    notes = Column(String(256), nullable=True)
    date = Column(String(32), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
