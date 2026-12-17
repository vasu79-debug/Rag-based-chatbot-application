import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    HOST: str = "0.0.0.0"
    PORT: int = 8011
    ENVIRONMENT: str = "development"
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:5179,http://localhost:9000,http://127.0.0.1:5179"

    # AI Provider & Model
    AI_PROVIDER: str = "groq"  # groq, openai, deepseek, openrouter
    AI_DEFAULT_MODEL: str = "llama-3.3-70b-versatile"
    AI_TEMPERATURE: float = 0.0

    GROQ_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    DEEPSEEK_API_KEY: Optional[str] = None
    OPENROUTER_API_KEY: Optional[str] = None

    # PostgreSQL (reuses local mcpchat DB with subscriptions & software_internships)
    DATABASE_URL: str = "postgresql://postgres:Krify%40123@localhost:5432/mcpchat"

    # Planner-Executive Guardrails
    MAX_PLAN_STEPS: int = 6
    MAX_REPLANS: int = 6

    BASE_DIR: Path = Path(__file__).resolve().parent

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
