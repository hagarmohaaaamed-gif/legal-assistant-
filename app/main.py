"""FastAPI application entrypoint for the Legal AI Assistant middleware."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.routes_chat import router as chat_router
from app.api.routes_voice import router as voice_router
from app.config import settings

logger = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Legal AI Assistant Middleware",
    version="1.0.0",
    description="Modular FastAPI + LangGraph + Hybrid RAG assistant between Client App and Backend Server.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(voice_router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "حدث خطأ داخلي مؤقت، يرجى المحاولة مرة أخرى."},
    )


@app.get("/")
async def chat_ui() -> FileResponse:
    """Interactive mobile-style Arabic chat UI for testing end-to-end flows."""
    return FileResponse(_STATIC_DIR / "chat.html")


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_models": settings.llm_model_list,
        "backend_api_enabled": settings.use_backend_api,
    }
