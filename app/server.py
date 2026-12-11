"""FastAPI server exposing Voyage Concierge, A2A AgentCard, HITL resume, and telemetry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from google.adk import Runner
from google.genai import types
from pydantic import BaseModel, Field
from voyage_concierge.agent import ModelSpec, build_voyage_app
from voyage_concierge.config import Settings, get_settings
from voyage_concierge.observability.telemetry import METRICS, configure_observability
from voyage_concierge.schemas import TravelerPreferences
from voyage_concierge.services import RuntimeServices, build_runtime_services
from voyage_concierge.tools.memory_tools import USER_PREFERENCES_KEY


class ChatRequest(BaseModel):
    """Incoming travel planning or concierge query."""

    user_id: str = Field(..., min_length=1, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)


class ResumeRequest(BaseModel):
    """Human-in-the-Loop (HITL) booking approval decision."""

    user_id: str = Field(..., min_length=1, max_length=128)
    function_call_id: str = Field(..., min_length=1)
    approved: bool
    traveler_note: str = Field(default="", max_length=500)


class ChatResponse(BaseModel):
    """Structured API response handling both completed runs and HITL pauses."""

    session_id: str
    status: str  # "completed" | "awaiting_approval"
    reply: str = ""
    output: Any = None
    interrupt: dict[str, Any] | None = None
    artifact_name: str = ""


def _build_agent_card(cfg: Settings) -> dict[str, Any]:
    """Return an A2A-compliant Agent Card descriptor (`/.well-known/agent-card.json`)."""
    base_url = cfg.public_base_url.rstrip("/")
    return {
        "name": "Voyage Concierge Agent",
        "description": (
            "Multi-city travel and budget concierge built on Google ADK 2.x featuring "
            "parallel flight/hotel/activity research, deterministic budget verification loops, "
            "cross-session traveler preference memory, and Human-in-the-Loop booking approval."
        ),
        "url": base_url,
        "version": cfg.app_version,
        "protocolVersion": "0.3.0",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["text/plain", "application/json"],
        "defaultOutputModes": ["text/plain", "application/json", "text/markdown"],
        "skills": [
            {
                "id": "multi-city-itinerary-planning",
                "name": "Multi-City Itinerary & Budget Planning",
                "description": (
                    "Researches multi-leg flights, hotels, dietary-matched dining, and weather "
                    "in parallel, then verifies and refines plans within strict budget caps."
                ),
                "tags": ["travel", "budget", "concierge", "multi-agent", "hitl"],
            },
            {
                "id": "traveler-preference-memory",
                "name": "Persistent Traveler Preferences & Recall",
                "description": (
                    "Stores standing travel preferences in user-scoped state and recalls "
                    "previous trips across sessions via ADK MemoryService."
                ),
                "tags": ["memory", "personalization", "preferences"],
            },
        ],
    }


def _collect_run_outcome(events: list[Any], session_id: str) -> ChatResponse:
    """Inspect ADK run events to determine completion vs HITL pause."""
    interrupt_info: dict[str, Any] | None = None
    text_chunks: list[str] = []
    final_output: Any = None
    artifact_name = ""

    for event in events:
        if getattr(event, "actions", None) and getattr(event.actions, "state_delta", None):
            delta = event.actions.state_delta
            if "itinerary_artifact_name" in delta:
                artifact_name = str(delta["itinerary_artifact_name"])

        fcs = event.get_function_calls() if hasattr(event, "get_function_calls") else []
        for fc in fcs:
            if fc.name == "adk_request_input":
                interrupt_info = {
                    "function_call_id": fc.id,
                    "name": fc.name,
                    "args": dict(fc.args or {}),
                }

        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "text", None):
                    text_chunks.append(part.text)

        if getattr(event, "output", None) is not None:
            final_output = event.output

    if interrupt_info is not None:
        return ChatResponse(
            session_id=session_id,
            status="awaiting_approval",
            reply=str(interrupt_info["args"].get("message", "Approval required.")),
            output=final_output,
            interrupt=interrupt_info,
            artifact_name=artifact_name,
        )

    return ChatResponse(
        session_id=session_id,
        status="completed",
        reply=text_chunks[-1] if text_chunks else "",
        output=final_output,
        artifact_name=artifact_name,
    )


def create_fastapi_app(
    *,
    settings: Settings | None = None,
    models: ModelSpec | Mapping[str, ModelSpec] | None = None,
    services: RuntimeServices | None = None,
) -> FastAPI:
    """Build the FastAPI server wrapping the ADK Runner, A2A card, and observability endpoints."""
    cfg = settings or get_settings()
    configure_observability(cfg)
    runtime_services = services or build_runtime_services(cfg)
    adk_app = build_voyage_app(settings=cfg, models=models, app_name=cfg.app_name)
    runner = Runner(
        app=adk_app,
        session_service=runtime_services.session_service,
        memory_service=runtime_services.memory_service,
        artifact_service=runtime_services.artifact_service,
    )

    api = FastAPI(
        title="Voyage Concierge Agent API",
        version=cfg.app_version,
        description="Production FastAPI + A2A wrapper around Google ADK 2.x Voyage Concierge.",
    )

    # Store runtime handles on app.state for tests and introspection
    api.state.runner = runner
    api.state.services = runtime_services
    api.state.settings = cfg

    @api.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": cfg.otel_service_name, "version": cfg.app_version}

    @api.get("/readyz")
    async def readyz() -> dict[str, Any]:
        return {
            "status": "ready",
            "session_backend": cfg.session_backend,
            "memory_backend": cfg.memory_backend,
            "model": cfg.default_model,
        }

    @api.get("/.well-known/agent-card.json")
    async def agent_card() -> dict[str, Any]:
        return _build_agent_card(cfg)

    @api.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> str:
        return METRICS.to_prometheus_text()

    @api.get("/metrics/json")
    async def json_metrics() -> dict[str, Any]:
        return METRICS.snapshot()

    @api.post("/v1/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
        session = None
        if request.session_id:
            session = await runtime_services.session_service.get_session(
                app_name=cfg.app_name,
                user_id=request.user_id,
                session_id=request.session_id,
            )
        if session is None:
            session = await runtime_services.session_service.create_session(
                app_name=cfg.app_name,
                user_id=request.user_id,
                session_id=request.session_id,
            )

        user_msg = types.Content(role="user", parts=[types.Part(text=request.message)])
        events = [
            event
            async for event in runner.run_async(
                user_id=request.user_id,
                session_id=session.id,
                new_message=user_msg,
            )
        ]
        return _collect_run_outcome(events, session.id)

    @api.post("/v1/sessions/{session_id}/resume", response_model=ChatResponse)
    async def resume_booking(session_id: str, request: ResumeRequest) -> ChatResponse:
        session = await runtime_services.session_service.get_session(
            app_name=cfg.app_name,
            user_id=request.user_id,
            session_id=session_id,
        )
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

        resume_msg = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=request.function_call_id,
                        name="adk_request_input",
                        response={
                            "approved": request.approved,
                            "traveler_note": request.traveler_note,
                        },
                    )
                )
            ],
        )
        events = [
            event
            async for event in runner.run_async(
                user_id=request.user_id,
                session_id=session.id,
                new_message=resume_msg,
            )
        ]
        return _collect_run_outcome(events, session.id)

    @api.get("/v1/sessions/{session_id}/artifacts/{filename}")
    async def get_artifact(session_id: str, filename: str, user_id: str) -> dict[str, Any]:
        part = await runtime_services.artifact_service.load_artifact(
            app_name=cfg.app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
        )
        if part is None or part.inline_data is None:
            raise HTTPException(status_code=404, detail=f"Artifact '{filename}' not found.")
        raw_bytes = part.inline_data.data or b""
        return {
            "filename": filename,
            "mime_type": part.inline_data.mime_type or "text/markdown",
            "content": raw_bytes.decode("utf-8", errors="replace"),
        }

    @api.put("/v1/preferences/{user_id}")
    async def put_preferences(user_id: str, prefs: TravelerPreferences) -> dict[str, Any]:
        session = await runtime_services.session_service.create_session(
            app_name=cfg.app_name,
            user_id=user_id,
            state={USER_PREFERENCES_KEY: prefs.model_dump()},
        )
        return {
            "user_id": user_id,
            "session_id": session.id,
            "preferences": prefs.model_dump(),
        }

    return api


fastapi_app = create_fastapi_app()


def main() -> None:
    """Entrypoint for `voyage-api` console script."""
    cfg = get_settings()
    uvicorn.run(
        "app.server:fastapi_app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
