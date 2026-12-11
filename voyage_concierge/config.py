"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Voyage Concierge Agent.

    All cloud and model settings are externalized to environment variables so
    no credentials or environment-specific resource IDs are ever hardcoded.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application identity
    app_name: str = Field(default="voyage_concierge", alias="VOYAGE_APP_NAME")
    app_version: str = "1.0.0"

    # Model configuration
    default_model: str = Field(default="gemini-2.5-flash", alias="VOYAGE_MODEL")
    planner_model: str = Field(default="gemini-2.5-flash", alias="VOYAGE_PLANNER_MODEL")

    # Session & memory backends
    session_backend: Literal["in_memory", "database", "vertex_ai"] = Field(
        default="in_memory", alias="SESSION_BACKEND"
    )
    session_db_url: str = Field(default="", alias="SESSION_DB_URL")
    memory_backend: Literal["in_memory", "vertex_ai"] = Field(
        default="in_memory", alias="MEMORY_BACKEND"
    )
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field(default="us-central1", alias="GOOGLE_CLOUD_LOCATION")
    agent_engine_id: str = Field(default="", alias="AGENT_ENGINE_ID")

    # Orchestration & guardrail bounds
    max_refinement_iterations: int = Field(default=3, ge=1, le=6, alias="MAX_REFINEMENT_ITERATIONS")
    max_tool_calls_per_turn: int = Field(default=25, ge=5, le=100, alias="MAX_TOOL_CALLS_PER_TURN")
    context_invocations_to_keep: int = Field(
        default=6, ge=2, le=50, alias="CONTEXT_INVOCATIONS_TO_KEEP"
    )

    # Observability & OpenTelemetry
    otel_service_name: str = Field(default="voyage-concierge-agent", alias="OTEL_SERVICE_NAME")
    otel_enabled: bool = Field(default=True, alias="OTEL_ENABLED")
    otel_exporter_otlp_endpoint: str = Field(default="", alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    otel_console_export: bool = Field(default=False, alias="OTEL_CONSOLE_EXPORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_json: bool = Field(default=True, alias="LOG_JSON")

    # HTTP server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8080, alias="PORT")
    public_base_url: str = Field(default="http://localhost:8080", alias="PUBLIC_BASE_URL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
