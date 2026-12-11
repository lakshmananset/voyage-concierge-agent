"""Pluggable SessionService, MemoryService, and ArtifactService factories."""

from __future__ import annotations

from dataclasses import dataclass

from google.adk.artifacts import BaseArtifactService, InMemoryArtifactService
from google.adk.memory import BaseMemoryService, InMemoryMemoryService
from google.adk.sessions import BaseSessionService, InMemorySessionService

from voyage_concierge.config import Settings, get_settings


@dataclass(frozen=True)
class RuntimeServices:
    """Container bundling ADK session, memory, and artifact services."""

    session_service: BaseSessionService
    memory_service: BaseMemoryService
    artifact_service: BaseArtifactService


def build_session_service(settings: Settings | None = None) -> BaseSessionService:
    """Create the configured SessionService (in-memory, SQL database, or Vertex AI)."""
    cfg = settings or get_settings()

    if cfg.session_backend == "database":
        if not cfg.session_db_url:
            raise ValueError("SESSION_DB_URL must be set when SESSION_BACKEND=database.")
        from google.adk.sessions import DatabaseSessionService

        return DatabaseSessionService(db_url=cfg.session_db_url)

    if cfg.session_backend == "vertex_ai":
        from google.adk.sessions import VertexAiSessionService

        return VertexAiSessionService(
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
            agent_engine_id=cfg.agent_engine_id or None,
        )

    return InMemorySessionService()


def build_memory_service(settings: Settings | None = None) -> BaseMemoryService:
    """Create the configured MemoryService (in-memory or Vertex AI Memory Bank)."""
    cfg = settings or get_settings()

    if cfg.memory_backend == "vertex_ai":
        from google.adk.memory import VertexAiMemoryBankService

        return VertexAiMemoryBankService(
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
            agent_engine_id=cfg.agent_engine_id or None,
        )

    return InMemoryMemoryService()


def build_runtime_services(settings: Settings | None = None) -> RuntimeServices:
    """Instantiate all three ADK runtime services from configuration."""
    cfg = settings or get_settings()
    return RuntimeServices(
        session_service=build_session_service(cfg),
        memory_service=build_memory_service(cfg),
        artifact_service=InMemoryArtifactService(),
    )
