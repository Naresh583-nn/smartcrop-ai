"""
SmartCrop AI - Frontend Views Router
Serves Jinja2 templates for all UI pages.
"""

import os
from pathlib import Path
from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

router = APIRouter(include_in_schema=False)

# Locate templates directory reliably
TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "frontend" / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

@router.get("/")
def home_page(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@router.get("/features")
def features_page(request: Request):
    return templates.TemplateResponse(request=request, name="features.html")

@router.get("/crop-recommendation")
def crop_recommendation_page(request: Request):
    return templates.TemplateResponse(request=request, name="crop_rec.html")

@router.get("/disease-detection")
def disease_detection_page(request: Request):
    return templates.TemplateResponse(request=request, name="disease.html")

@router.get("/market-intelligence")
def market_intelligence_page(request: Request):
    return templates.TemplateResponse(request=request, name="market.html")

@router.get("/weather")
def weather_page(request: Request):
    return templates.TemplateResponse(request=request, name="weather.html")

@router.get("/smart-irrigation")
def smart_irrigation_page(request: Request):
    return templates.TemplateResponse(request=request, name="irrigation.html")

@router.get("/fertilizer-recommendation")
def fertilizer_page(request: Request):
    return templates.TemplateResponse(request=request, name="fertilizer.html")

@router.get("/crop-yield-prediction")
def yield_page(request: Request):
    return templates.TemplateResponse(request=request, name="yield.html")

@router.get("/pest-weed-control")
def pest_weed_page(request: Request):
    return templates.TemplateResponse(request=request, name="pest_weed.html")

@router.get("/plant-id")
def plant_id_page(request: Request):
    return templates.TemplateResponse(request=request, name="species.html")

@router.get("/crop-health-monitor")
def crop_health_page(request: Request):
    return templates.TemplateResponse(request=request, name="health.html")

@router.get("/finance-assist")
def finance_page(request: Request):
    return templates.TemplateResponse(request=request, name="finance.html")

@router.get("/smart-chat")
def smart_chat_page(request: Request):
    return templates.TemplateResponse(request=request, name="chat.html")

@router.get("/export-data")
def export_page(request: Request):
    return templates.TemplateResponse(request=request, name="export.html")

@router.get("/diagnostics")
def diagnostics_page(request: Request):
    return templates.TemplateResponse(request=request, name="diagnostics.html")
