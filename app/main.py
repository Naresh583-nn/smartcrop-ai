"""
SmartCrop AI: AI-Powered Tools for Smarter, More Sustainable Farming
Main FastAPI Application Entrypoint
"""

import os
import tempfile
import threading
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Optimize Matplotlib & thread settings before loading ML modules
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "smartcrop_mpl"))

from app.db.session import engine
from app.db.models import Base
from app.ml.warmup import warmup_all_models, is_warmed

# Import API & View Routers
from app.api.routes import (
    views,
    crop,
    disease,
    species,
    pest_weed,
    health,
    fertilizer,
    yield_pred,
    market,
    weather,
    irrigation,
    finance,
    chat,
    export,
    i18n
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize SQLite database tables on startup
    Base.metadata.create_all(bind=engine)
    # Pre-warm ML pipelines only on persistent servers (not ephemeral serverless cold starts)
    if not (os.getenv("VERCEL") or os.getenv("VERCEL_ENV")):
        threading.Timer(0.5, warmup_all_models).start()
    yield

app = FastAPI(
    title="SmartCrop AI",
    description="Offline-first, scientific machine learning digital assistant for sustainable farming.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Static Assets
STATIC_DIR = Path(__file__).resolve().parent / "frontend" / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Register API Routers
app.include_router(crop.router)
app.include_router(disease.router)
app.include_router(species.router)
app.include_router(pest_weed.router)
app.include_router(health.router)
app.include_router(fertilizer.router)
app.include_router(yield_pred.router)
app.include_router(market.router)
app.include_router(weather.router)
app.include_router(irrigation.router)
app.include_router(finance.router)
app.include_router(chat.router)
app.include_router(export.router)
app.include_router(i18n.router)

# Register Frontend View Router (Serves HTML UI)
app.include_router(views.router)

@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "app": "SmartCrop AI",
        "version": "1.0.0",
        "engine": "FastAPI + PyTorch + Scikit-Learn",
        "models_warmed": is_warmed()
    }

@app.get("/api/system-check", tags=["System"])
def system_check_endpoint():
    """Runs automated functional and latency diagnostics on all 11 ML engines."""
    from auto_check import run_single_pass
    return run_single_pass("Live System Diagnostics")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
