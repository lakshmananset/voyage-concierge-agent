"""FastAPI server, A2A AgentCard, HITL resume, artifact, and metrics endpoint tests."""

from __future__ import annotations

from app.server import create_fastapi_app
from fastapi.testclient import TestClient
from voyage_concierge.config import Settings

from tests.test_workflow_orchestration import _compliant_japan_plan, _japan_research_models


def test_fastapi_health_a2a_card_metrics_and_hitl_lifecycle() -> None:
    cfg = Settings(VOYAGE_APP_NAME="test_api_app", OTEL_ENABLED=False)
    models = _japan_research_models(
        synthesizer_plan=_compliant_japan_plan(5200.0),
        critic_turns=[
            {
                "approved": True,
                "compliance_score": 99,
                "violations": [],
                "refinement_instructions": "All checks passed.",
            }
        ],
        budget_cap=5200.0,
        request_approval=True,
    )
    api = create_fastapi_app(settings=cfg, models=models)
    client = TestClient(api)

    # Health & readiness
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").json()["status"] == "ready"

    # A2A AgentCard discovery endpoint
    card_resp = client.get("/.well-known/agent-card.json")
    assert card_resp.status_code == 200
    card = card_resp.json()
    assert card["name"] == "Voyage Concierge Agent"
    assert len(card["skills"]) >= 2

    # Save user preferences via REST
    pref_resp = client.put(
        "/v1/preferences/api_user_1",
        json={"home_airport": "SFO", "dietary_requirements": ["vegetarian"]},
    )
    assert pref_resp.status_code == 200
    assert pref_resp.json()["preferences"]["home_airport"] == "SFO"

    # Trigger multi-city planning -> pauses for HITL approval
    chat_resp = client.post(
        "/v1/chat",
        json={
            "user_id": "api_user_1",
            "message": "Plan Tokyo and Kyoto for 2 people under $5200",
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert body["status"] == "awaiting_approval"
    assert body["interrupt"] is not None
    session_id = body["session_id"]
    fc_id = body["interrupt"]["function_call_id"]

    # Resume with HITL approval
    resume_resp = client.post(
        f"/v1/sessions/{session_id}/resume",
        json={
            "user_id": "api_user_1",
            "function_call_id": fc_id,
            "approved": True,
            "traveler_note": "Approved via API",
        },
    )
    assert resume_resp.status_code == 200
    resumed = resume_resp.json()
    assert resumed["status"] == "completed"
    assert "VOY-" in resumed["reply"]

    # Fetch offloaded Markdown artifact
    art_resp = client.get(
        f"/v1/sessions/{session_id}/artifacts/confirmed_itinerary.md",
        params={"user_id": "api_user_1"},
    )
    assert art_resp.status_code == 200
    assert "Autumn Tokyo & Kyoto Boutique Escape" in art_resp.json()["content"]

    # Metrics endpoints
    prom_resp = client.get("/metrics")
    assert prom_resp.status_code == 200
    assert "voyage_agent_runs_total" in prom_resp.text
    assert client.get("/metrics/json").json()["hitl_approved_total"] >= 1
