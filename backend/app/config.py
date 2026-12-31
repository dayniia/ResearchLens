"""Application configuration settings for ResearchLens."""

from pathlib import Path
from pydantic_settings import BaseSettings


BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for upload limits, paths, and extraction thresholds."""

    app_name: str = "ResearchLens API"
    app_version: str = "0.1.0"
    upload_dir: Path = BACKEND_DIR / "uploads"
    max_file_size_bytes: int = 25 * 1024 * 1024  # 25 MB
    min_extractable_chars: int = 50
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md", ".tex")


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
