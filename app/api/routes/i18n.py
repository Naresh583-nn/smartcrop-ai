"""
SmartCrop AI - Localization / Translation API Router
"""

from fastapi import APIRouter, Response
from pydantic import BaseModel
from app.i18n.translator import get_all_strings, SUPPORTED_LANGUAGES, translate_text

router = APIRouter(prefix="/api/i18n", tags=["Localization"])

class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "hi"

@router.get("/languages")
def list_languages():
    return [{"code": code, "name": name} for code, name in SUPPORTED_LANGUAGES.items()]

@router.get("/{lang}")
def get_language_strings(response: Response, lang: str = "en"):
    response.headers["Cache-Control"] = "public, max-age=3600, stale-while-revalidate=86400"
    return get_all_strings(lang)

@router.post("/translate")
def translate_endpoint(req: TranslateRequest):
    translated = translate_text(req.text, target_lang=req.target_lang)
    return {"original": req.text, "translated": translated, "target_lang": req.target_lang}
