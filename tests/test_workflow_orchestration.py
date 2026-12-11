"""End-to-end ADK Workflow & App integration tests using deterministic FakeLlm."""

from __future__ import annotations

from typing import Any

import pytest
from google.adk import Runner
from google.adk.artifacts import InMemoryArtifactService
from google.adk.memory import InMemoryMemoryService
from google.adk.sessions import InMemorySessionService
from google.genai import types
from voyage_concierge.agent import build_voyage_app
from voyage_concierge.config import Settings
from voyage_concierge.observability.telemetry import METRICS
from voyage_concierge.tools.memory_tools import USER_PREFERENCES_KEY

from tests.fakes import FakeLlm, ScriptedTurn


def _node_name(event: Any) -> str | None:
    node_info = getattr(event, "node_info", None)
    if not node_info or not getattr(node_info, "path", None):
        return None
    return str(node_info.path).split("/")[-1].split("@")[0]


def _japan_research_models(
    *,
    synthesizer_plan: dict[str, Any],
    critic_turns: list[dict[str, Any]],
    refiner_turns: list[dict[str, Any]] | None = None,
    budget_cap: float = 5200.0,
    request_approval: bool = True,
) -> dict[str, FakeLlm]:
    return {
        "intake_router": FakeLlm(
            [
                {
                    "intent": "plan_trip",
                    "rationale": "User asked to plan a 2-city Japan trip with a budget cap.",
                    "trip_brief": {
                        "origin_airport": "SFO",
                        "destinations": [
                            {"city": "Tokyo", "nights": 2},
                            {"city": "Kyoto", "nights": 2},
                        ],
                        "travel_month": "October",
                        "travelers": 2,
                        "total_budget_usd": budget_cap,
                        "special_requests": ["vegetarian dining"],
                        "request_booking_approval": request_approval,
                    },
                    "direct_query": "",
                }
            ]
        ),
        "flight_research": FakeLlm(
            [
                ScriptedTurn(
                    tool_call=(
                        "search_multi_city_flights",
                        {
                            "origin": "SFO",
                            "destination_cities": ["Tokyo", "Kyoto"],
                            "travelers": 2,
                            "cabin_class": "economy",
                            "avoid_red_eye": True,
                        },
                    )
                ),
                {
                    "recommended_legs": [
                        {
                            "flight_id": "PH-101",
                            "carrier": "Pacific Horizon Air",
                            "origin": "SFO",
                            "destination": "TYO",
                            "cabin_class": "economy",
                            "departure_hour_local": 11,
                            "duration_hours": 11.2,
                            "stops": 0,
                            "is_red_eye": False,
                            "refundable": True,
                            "price_per_person_usd": 690.0,
                        },
                        {
                            "flight_id": "SB-302",
                            "carrier": "SkyBridge Airways",
                            "origin": "TYO",
                            "destination": "KIX",
                            "cabin_class": "economy",
                            "departure_hour_local": 10,
                            "duration_hours": 2.2,
                            "stops": 0,
                            "is_red_eye": False,
                            "refundable": True,
                            "price_per_person_usd": 115.0,
                        },
                        {
                            "flight_id": "PH-102",
                            "carrier": "Pacific Horizon Air",
                            "origin": "KIX",
                            "destination": "SFO",
                            "cabin_class": "economy",
                            "departure_hour_local": 15,
                            "duration_hours": 10.6,
                            "stops": 0,
                            "is_red_eye": False,
                            "refundable": True,
                            "price_per_person_usd": 670.0,
                        },
                    ],
                    "alternative_budget_legs": [],
                    "total_flights_usd": 2950.0,
                    "notes": "Daytime nonstop flights selected.",
                },
            ]
        ),
        "hotel_research": FakeLlm(
            [
                ScriptedTurn(
                    tool_call=(
                        "search_city_hotels",
                        {"city": "Tokyo", "nights": 2, "max_nightly_usd": 260.0},
                    )
                ),
                ScriptedTurn(
                    tool_call=(
                        "search_city_hotels",
                        {"city": "Kyoto", "nights": 2, "max_nightly_usd": 260.0},
                    )
                ),
                {
                    "recommended_hotels": [
                        {
                            "hotel_id": "HT-TYO-01",
                            "city": "Tokyo",
                            "name": "Kanda Lantern Boutique Inn",
                            "neighborhood": "Chiyoda",
                            "style": "boutique",
                            "rating": 4.6,
                            "nightly_rate_usd": 195.0,
                            "free_cancellation": True,
                            "wheelchair_accessible": True,
                            "transit_score": 97,
                        },
                        {
                            "hotel_id": "HT-KYO-01",
                            "city": "Kyoto",
                            "name": "Higashiyama Maple Ryokan Suites",
                            "neighborhood": "Higashiyama",
                            "style": "boutique",
                            "rating": 4.8,
                            "nightly_rate_usd": 210.0,
                            "free_cancellation": True,
                            "wheelchair_accessible": True,
                            "transit_score": 94,
                        },
                    ],
                    "alternative_budget_hotels": [
                        {
                            "hotel_id": "HT-TYO-03",
                            "city": "Tokyo",
                            "name": "Asakusa Cedar Compact Hotel",
                            "neighborhood": "Asakusa",
                            "style": "budget",
                            "rating": 4.3,
                            "nightly_rate_usd": 125.0,
                            "free_cancellation": True,
                            "wheelchair_accessible": True,
                            "transit_score": 92,
                        },
                        {
                            "hotel_id": "HT-KYO-03",
                            "city": "Kyoto",
                            "name": "Karashima Transit Lodge",
                            "neighborhood": "Nakagyo",
                            "style": "budget",
                            "rating": 4.2,
                            "nightly_rate_usd": 118.0,
                            "free_cancellation": True,
                            "wheelchair_accessible": True,
                            "transit_score": 95,
                        },
                    ],
                    "total_lodging_usd": 810.0,
                    "notes": "Boutique stays with high transit scores.",
                },
            ]
        ),
        "activity_research": FakeLlm(
            [
                ScriptedTurn(
                    tool_call=(
                        "search_activities_and_dining",
                        {"city": "Tokyo", "travelers": 2, "dietary_requirements": ["vegetarian"]},
                    )
                ),
                ScriptedTurn(
                    tool_call=(
                        "get_weather_and_advisory",
                        {"city": "Tokyo", "travel_month": "October"},
                    )
                ),
                {
                    "recommended_activities": [
                        {
                            "activity_id": "ACT-TYO-01",
                            "city": "Tokyo",
                            "title": "Meiji Shrine & Yoyogi Morning Heritage Walk",
                            "category": "culture",
                            "duration_hours": 2.5,
                            "price_per_person_usd": 25.0,
                            "tags": ["culture", "nature", "wheelchair_accessible"],
                            "indoor": False,
                        },
                        {
                            "activity_id": "ACT-TYO-02",
                            "city": "Tokyo",
                            "title": "Shinjuku Plant-Based Ramen & Izakaya Tasting Tour",
                            "category": "food",
                            "duration_hours": 3.0,
                            "price_per_person_usd": 65.0,
                            "tags": ["food", "vegetarian", "vegan"],
                            "indoor": True,
                        },
                        {
                            "activity_id": "ACT-KYO-01",
                            "city": "Kyoto",
                            "title": "Shojin Ryori Temple Vegetarian Lunch & Zen Garden",
                            "category": "food",
                            "duration_hours": 2.5,
                            "price_per_person_usd": 52.0,
                            "tags": ["food", "culture", "vegetarian"],
                            "indoor": True,
                        },
                    ],
                    "weather_advisories": [
                        {
                            "city": "Tokyo",
                            "season": "autumn",
                            "avg_high_c": 22,
                            "avg_low_c": 14,
                            "rain_chance_pct": 25,
                            "packing_tip": "Layered cardigan and comfortable walking shoes.",
                            "visa_note": "Synthetic Advisory: 6+ months passport validity.",
                        }
                    ],
                    "estimated_activities_usd": 284.0,
                    "notes": "Vegetarian-friendly autumn schedule.",
                },
            ]
        ),
        "itinerary_synthesizer": FakeLlm([synthesizer_plan]),
        "verification_critic": FakeLlm(critic_turns),
        "itinerary_refiner": FakeLlm(refiner_turns or [synthesizer_plan]),
        "quick_concierge": FakeLlm(["Quick concierge ready."]),
    }


def _compliant_japan_plan(budget_cap: float = 5200.0) -> dict[str, Any]:
    return {
        "trip_title": "Autumn Tokyo & Kyoto Boutique Escape",
        "summary": "4-night cultural and plant-based culinary trip across Tokyo and Kyoto.",
        "travelers": 2,
        "selected_flight_ids": ["PH-101", "SB-302", "PH-102"],
        "selected_hotel_ids": ["HT-TYO-01", "HT-KYO-01"],
        "days": [
            {
                "day_number": 1,
                "city": "Tokyo",
                "hotel_id": "HT-TYO-01",
                "hotel_name": "Kanda Lantern Boutique Inn",
                "activities": ["Meiji Shrine & Yoyogi Morning Heritage Walk"],
                "activity_ids": ["ACT-TYO-01"],
                "transit_notes": "Arrive TYO via PH-101; Narita/Haneda Express to Chiyoda.",
                "daily_estimated_spend_usd": 245.0,
            },
            {
                "day_number": 2,
                "city": "Tokyo",
                "hotel_id": "HT-TYO-01",
                "hotel_name": "Kanda Lantern Boutique Inn",
                "activities": ["Shinjuku Plant-Based Ramen & Izakaya Tasting Tour"],
                "activity_ids": ["ACT-TYO-02"],
                "transit_notes": "Local metro.",
                "daily_estimated_spend_usd": 325.0,
            },
            {
                "day_number": 3,
                "city": "Kyoto",
                "hotel_id": "HT-KYO-01",
                "hotel_name": "Higashiyama Maple Ryokan Suites",
                "activities": ["Shojin Ryori Temple Vegetarian Lunch & Zen Garden"],
                "activity_ids": ["ACT-KYO-01"],
                "transit_notes": "Morning leg SB-302 from TYO to KIX.",
                "daily_estimated_spend_usd": 314.0,
            },
            {
                "day_number": 4,
                "city": "Kyoto",
                "hotel_id": "HT-KYO-01",
                "hotel_name": "Higashiyama Maple Ryokan Suites",
                "activities": ["Philosopher's Path & Silver Pavilion Stroll"],
                "activity_ids": ["ACT-KYO-02"],
                "transit_notes": "Return home via PH-102 next afternoon.",
                "daily_estimated_spend_usd": 250.0,
            },
        ],
        "budget": {
            "flights_usd": 2950.0,
            "lodging_usd": 810.0,
            "activities_and_dining_usd": 324.0,
            "contingency_buffer_usd": 204.2,
            "total_usd": 4288.2,
            "budget_cap_usd": budget_cap,
            "remaining_usd": round(budget_cap - 4288.2, 2),
            "within_budget": budget_cap >= 4288.2,
            "display_currency": "USD",
            "total_display_currency": 4288.2,
        },
        "advisories": ["Layered cardigan for mild autumn days (14-22C)."],
        "revision_notes": "Initial draft within budget.",
    }


def _overbudget_luxury_plan(budget_cap: float = 4500.0) -> dict[str, Any]:
    plan = _compliant_japan_plan(budget_cap=budget_cap)
    plan["trip_title"] = "Luxury Tokyo & Kyoto Draft"
    plan["selected_hotel_ids"] = ["HT-TYO-02", "HT-KYO-02"]
    for day in plan["days"]:
        if day["city"] == "Tokyo":
            day["hotel_id"] = "HT-TYO-02"
            day["hotel_name"] = "Shibuya Skyline Grand"
        else:
            day["hotel_id"] = "HT-KYO-02"
            day["hotel_name"] = "Arashiyama River Pavilion"
    plan["budget"] = {
        "flights_usd": 2950.0,
        "lodging_usd": 1900.0,
        "activities_and_dining_usd": 324.0,
        "contingency_buffer_usd": 258.7,
        "total_usd": 5432.7,
        "budget_cap_usd": budget_cap,
        "remaining_usd": round(budget_cap - 5432.7, 2),
        "within_budget": False,
        "display_currency": "USD",
        "total_display_currency": 5432.7,
    }
    return plan


@pytest.mark.asyncio
async def test_quick_path_persists_user_preferences_and_cross_session_memory() -> None:
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    artifact_service = InMemoryArtifactService()

    models_s1 = {
        "intake_router": FakeLlm(
            [
                {
                    "intent": "quick_answer",
                    "rationale": "Traveler wants to save standing preferences.",
                    "trip_brief": None,
                    "direct_query": "Save my preferences: vegetarian, avoid red-eye, home SFO.",
                }
            ]
        ),
        "quick_concierge": FakeLlm(
            [
                ScriptedTurn(
                    tool_call=(
                        "update_traveler_preferences",
                        {
                            "home_airport": "SFO",
                            "dietary_requirements": ["vegetarian"],
                            "avoid_red_eye": True,
                            "hotel_style": "boutique",
                        },
                    )
                ),
                (
                    "Saved your standing preferences: SFO home airport, vegetarian dining, "
                    "boutique hotels, and no red-eye flights."
                ),
            ]
        ),
    }

    adk_app = build_voyage_app(models=models_s1, app_name="test_memory_app")
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
        artifact_service=artifact_service,
    )

    s1 = await session_service.create_session(app_name="test_memory_app", user_id="traveler_42")
    events_s1 = [
        e
        async for e in runner.run_async(
            user_id="traveler_42",
            session_id=s1.id,
            new_message=types.Content(
                role="user",
                parts=[
                    types.Part(text="Remember I fly out of SFO, eat vegetarian, and hate red-eyes.")
                ],
            ),
        )
    ]
    assert any(_node_name(e) == "emit_quick_answer" for e in events_s1)

    # New session for same user: user:preferences should persist automatically!
    s2 = await session_service.create_session(app_name="test_memory_app", user_id="traveler_42")
    assert s2.state[USER_PREFERENCES_KEY]["dietary_requirements"] == ["vegetarian"]
    assert s2.state[USER_PREFERENCES_KEY]["home_airport"] == "SFO"

    # Cross-session MemoryService search should find session 1's conversation
    mem_results = await memory_service.search_memory(
        app_name="test_memory_app",
        user_id="traveler_42",
        query="vegetarian SFO",
    )
    assert len(mem_results.memories) >= 1


@pytest.mark.asyncio
async def test_full_parallel_planning_artifact_and_hitl_approval() -> None:
    METRICS.reset()
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    artifact_service = InMemoryArtifactService()

    models = _japan_research_models(
        synthesizer_plan=_compliant_japan_plan(5200.0),
        critic_turns=[
            {
                "approved": True,
                "compliance_score": 98,
                "violations": [],
                "refinement_instructions": "Verified ready for booking.",
            }
        ],
        budget_cap=5200.0,
        request_approval=True,
    )
    adk_app = build_voyage_app(models=models, app_name="test_happy_path")
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
        artifact_service=artifact_service,
    )

    session = await session_service.create_session(app_name="test_happy_path", user_id="u_happy")
    paused_events = [
        e
        async for e in runner.run_async(
            user_id="u_happy",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part(text="Plan a 4-night Tokyo and Kyoto trip for 2 under $5200.")],
            ),
        )
    ]

    executed_nodes = {_node_name(e) for e in paused_events if _node_name(e)}
    assert {"flight_research", "hotel_research", "activity_research", "research_join"}.issubset(
        executed_nodes
    )
    assert "deterministic_policy_verifier" in executed_nodes

    # Must pause at HITL booking approval gate
    fc_events = [e for e in paused_events if e.get_function_calls()]
    assert fc_events, "Expected HITL RequestInput interrupt"
    fc = fc_events[-1].get_function_calls()[0]
    assert fc.name == "adk_request_input"

    # Draft itinerary artifact was offloaded during verification
    draft_artifact = await artifact_service.load_artifact(
        app_name="test_happy_path",
        user_id="u_happy",
        session_id=session.id,
        filename="itinerary_draft_v1.md",
    )
    assert draft_artifact is not None

    # Resume with HITL approval
    resume_msg = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=fc.id,
                    name=fc.name,
                    response={"approved": True, "traveler_note": "Looks wonderful!"},
                )
            )
        ],
    )
    resumed_events = [
        e
        async for e in runner.run_async(
            user_id="u_happy",
            session_id=session.id,
            new_message=resume_msg,
        )
    ]
    final_booking_events = [
        e for e in resumed_events if _node_name(e) == "execute_reservation" and e.output
    ]
    assert final_booking_events
    output = final_booking_events[-1].output
    assert output["status"] == "booked"
    assert output["receipt"]["confirmation_code"].startswith("VOY-")
    assert METRICS.hitl_approved_total == 1
    assert METRICS.llm_calls_total >= 5


@pytest.mark.asyncio
async def test_overbudget_triggers_refinement_loop_and_hitl_decline() -> None:
    METRICS.reset()
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    artifact_service = InMemoryArtifactService()

    # Deliberately test deterministic override: critic approves draft 1,
    # yet deterministic verifier sees BUDGET_EXCEEDED and forces a revise loop!
    models = _japan_research_models(
        synthesizer_plan=_overbudget_luxury_plan(budget_cap=4500.0),
        critic_turns=[
            {
                "approved": True,  # Optimistic LLM critic — deterministic gate must override!
                "compliance_score": 95,
                "violations": [],
                "refinement_instructions": "Looks nice.",
            },
            {
                "approved": True,
                "compliance_score": 97,
                "violations": [],
                "refinement_instructions": "Downgraded hotels fit cleanly under $4500.",
            },
        ],
        refiner_turns=[_compliant_japan_plan(budget_cap=4500.0)],
        budget_cap=4500.0,
        request_approval=True,
    )
    adk_app = build_voyage_app(models=models, app_name="test_refinement_loop")
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
        artifact_service=artifact_service,
    )

    session = await session_service.create_session(
        app_name="test_refinement_loop", user_id="u_loop"
    )
    paused_events = [
        e
        async for e in runner.run_async(
            user_id="u_loop",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part(text="Plan Tokyo and Kyoto under $4500.")],
            ),
        )
    ]

    executed_nodes = [_node_name(e) for e in paused_events if _node_name(e)]
    assert "itinerary_refiner" in executed_nodes
    assert METRICS.refinement_loops_total >= 1

    after_pause = await session_service.get_session(
        app_name="test_refinement_loop", user_id="u_loop", session_id=session.id
    )
    assert after_pause is not None
    assert after_pause.state["refinement_iteration"] == 1
    assert after_pause.state["verification_report"]["approved"] is True

    # Decline HITL booking -> should finalize cleanly without placing reservation
    fc = [e for e in paused_events if e.get_function_calls()][-1].get_function_calls()[0]
    resumed_events = [
        e
        async for e in runner.run_async(
            user_id="u_loop",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=fc.id,
                            name=fc.name,
                            response={"approved": False, "traveler_note": "Save plan only."},
                        )
                    )
                ],
            ),
        )
    ]
    final_plan_events = [
        e for e in resumed_events if _node_name(e) == "finalize_plan_only" and e.output
    ]
    assert final_plan_events
    assert final_plan_events[-1].output["status"] == "plan_only"
    assert METRICS.hitl_declined_total == 1


@pytest.mark.asyncio
async def test_max_refinement_iterations_circuit_breaker() -> None:
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    artifact_service = InMemoryArtifactService()

    # Impossible budget cap ($1500) forces revisions up to max_refinement_iterations=2 then exits
    cfg = Settings(MAX_REFINEMENT_ITERATIONS=2)
    models = _japan_research_models(
        synthesizer_plan=_overbudget_luxury_plan(budget_cap=1500.0),
        critic_turns=[
            {
                "approved": False,
                "compliance_score": 40,
                "violations": [],
                "refinement_instructions": "Still over budget.",
            }
        ],
        refiner_turns=[_overbudget_luxury_plan(budget_cap=1500.0)],
        budget_cap=1500.0,
        request_approval=False,
    )
    adk_app = build_voyage_app(settings=cfg, models=models, app_name="test_max_iter")
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
        artifact_service=artifact_service,
    )

    session = await session_service.create_session(app_name="test_max_iter", user_id="u_cap")
    events = [
        e
        async for e in runner.run_async(
            user_id="u_cap",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part(text="Plan Tokyo and Kyoto for $1500 without booking.")],
            ),
        )
    ]
    after = await session_service.get_session(
        app_name="test_max_iter", user_id="u_cap", session_id=session.id
    )
    assert after is not None
    assert after.state["refinement_iteration"] == 2
    assert any(_node_name(e) == "finalize_plan_only" for e in events)
