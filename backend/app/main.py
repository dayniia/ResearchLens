"""FastAPI application entry point for ResearchLens."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.uploads import router as uploads_router
from app.config import settings


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI-powered academic research paper analysis platform supporting "
        "PDF, DOCX, TXT, MD, and TEX documents."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(uploads_router)


@app.get("/api/health", tags=["system"])
def health_check() -> dict[str, object]:
    """Return service health and supported document formats."""
    return {
        "status": "ok",
        "version": settings.app_version,
        "supported_formats": [ext.lstrip(".") for ext in settings.allowed_extensions],
    }
