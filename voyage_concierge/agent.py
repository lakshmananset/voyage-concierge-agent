"""Voyage Concierge multi-agent ADK 2.x Workflow and App definition.

Architecture overview:
  START
    -> intake_router (LlmAgent, output_schema=IntakeDecision)
    -> dispatch_intent (FunctionNode: routes 'quick_answer' vs 'plan_trip')
       ├── quick_answer -> quick_concierge_agent (tools: preferences + memory + MCP/weather)
       │                -> emit_quick_answer
       └── plan_trip    -> prepare_research_context (loads user:preferences + MemoryService)
                        -> PARALLEL FAN-OUT:
                             (flight_research_agent, hotel_research_agent, activity_research_agent)
                        -> research_join (JoinNode)
                        -> merge_research_bundle (FunctionNode)
                        -> itinerary_synthesizer (LlmAgent, output_schema=ItineraryPlan)
                        -> deterministic_policy_verifier (FunctionNode + Artifact offloading)
                        -> verification_critic (LlmAgent, output_schema=VerificationReport)
                        -> verification_router (FunctionNode: bounded refinement loop <= 3)
                             ├── revise -> itinerary_refiner -> deterministic_policy_verifier
                             └── ready_for_approval -> booking_approval_gate (HITL RequestInput)
                                   ├── approved -> execute_reservation_node
                                   └── declined -> finalize_plan_only_node
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from google.adk import Agent, Context, Event, Workflow
from google.adk.apps import App, ResumabilityConfig
from google.adk.events import RequestInput
from google.adk.models.base_llm import BaseLlm
from google.adk.plugins.context_filter_plugin import ContextFilterPlugin
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.adk.tools import load_artifacts, load_memory
from google.adk.workflow import FunctionNode, JoinNode, RetryConfig

from voyage_concierge.config import Settings, get_settings
from voyage_concierge.data.synthetic_catalog import CATALOG_VERSION, FX_RATES_FROM_USD
from voyage_concierge.observability.telemetry import METRICS, configure_observability
from voyage_concierge.plugins import (
    MemoryPersistencePlugin,
    ObservabilityPlugin,
    SafetyGuardrailPlugin,
)
from voyage_concierge.schemas import (
    ActivityResearchResult,
    BookingApprovalDecision,
    FlightResearchResult,
    HotelResearchResult,
    IntakeDecision,
    ItineraryPlan,
    TravelerPreferences,
    TripBrief,
    VerificationReport,
)
from voyage_concierge.tools import (
    USER_PREFERENCES_KEY,
    calculate_trip_budget,
    create_simulated_reservation,
    evaluate_itinerary_rules,
    get_traveler_preferences,
    get_weather_and_advisory,
    recall_past_trips,
    render_itinerary_markdown,
    save_itinerary_artifact,
    search_activities_and_dining,
    search_city_hotels,
    search_multi_city_flights,
    update_traveler_preferences,
)

logger = logging.getLogger("voyage_concierge.workflow")

ModelSpec = str | BaseLlm


def _workflow_event(
    *,
    output: Any = None,
    route: str | None = None,
    state: dict[str, Any] | None = None,
    message: str | None = None,
) -> Event:
    """Build an ADK 2.x workflow Event with clean static typing."""
    kwargs: dict[str, Any] = {}
    if output is not None:
        kwargs["output"] = output
    if route is not None:
        kwargs["route"] = route
    if state is not None:
        kwargs["state"] = state
    if message is not None:
        kwargs["message"] = message
    return Event(**kwargs)


def _resolve_model(
    models: ModelSpec | Mapping[str, ModelSpec] | None,
    role: str,
    fallback: str,
) -> ModelSpec:
    if models is None:
        return fallback
    if isinstance(models, Mapping):
        return models.get(role, models.get("default", fallback))
    return models


def _coerce_model_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def build_voyage_workflow(
    *,
    settings: Settings | None = None,
    models: ModelSpec | Mapping[str, ModelSpec] | None = None,
) -> Workflow:
    """Construct the Voyage Concierge ADK 2.x graph workflow.

    Args:
      settings: Optional Settings override (defaults to environment settings).
      models: Optional single model ID / BaseLlm, or per-agent mapping keyed by
        agent name ('intake_router', 'quick_concierge', 'flight_research',
        'hotel_research', 'activity_research', 'itinerary_synthesizer',
        'verification_critic', 'itinerary_refiner').

    Returns:
      Configured ADK Workflow ready for Runner, `adk web`, or FastAPI serving.
    """
    cfg = settings or get_settings()
    default_model = cfg.default_model
    planner_model = cfg.planner_model
    max_revisions = cfg.max_refinement_iterations

    retry_policy = RetryConfig(
        max_attempts=2,
        initial_delay=0.2,
        backoff_factor=2.0,
        jitter=0.0,
        exceptions=[TimeoutError, ConnectionError],
    )

    # ------------------------------------------------------------------
    # Stage 1: Intake Classification & Intent Routing
    # ------------------------------------------------------------------
    intake_router = Agent(
        name="intake_router",
        model=_resolve_model(models, "intake_router", default_model),
        description=(
            "Classifies traveler requests into multi-city planning vs quick Q&A/preferences."
        ),
        instruction=(
            "You are the intake coordinator for Voyage Concierge, a smart multi-city "
            "travel and budget concierge. Analyze the user's message carefully.\n"
            "Known user preferences (if any): {user:preferences?}\n\n"
            "Classify intent as:\n"
            "- 'plan_trip': when the user asks to plan, budget, or build an itinerary for "
            "one or more destination cities. Populate `trip_brief` with origin_airport "
            "(default from preferences or 'SFO'), destinations with nights, travel_month, "
            "travelers, total_budget_usd, special_requests, and request_booking_approval.\n"
            "- 'quick_answer': when the user wants to save/check travel preferences, "
            "recall past trips from memory, check weather/currency, or ask general questions. "
            "Populate `direct_query`.\n"
            "Return strictly valid JSON matching IntakeDecision."
        ),
        output_schema=IntakeDecision,
        output_key="intake_decision",
        include_contents="none",
    )

    def dispatch_intent(ctx: Context, node_input: dict[str, Any]) -> Event:
        decision = IntakeDecision.model_validate(_coerce_model_dict(node_input))
        ctx.state["app:catalog_version"] = CATALOG_VERSION
        ctx.state["app:fx_rates"] = FX_RATES_FROM_USD

        if decision.intent == "plan_trip" and decision.trip_brief is not None:
            return _workflow_event(
                output=decision.trip_brief.model_dump(),
                route="plan_trip",
                state={
                    "trip_brief": decision.trip_brief.model_dump(),
                    "refinement_iteration": 0,
                    "booking_approved": False,
                },
            )
        return _workflow_event(
            output=decision.direct_query or decision.rationale,
            route="quick_answer",
        )

    dispatch_intent_node = FunctionNode(func=dispatch_intent, name="dispatch_intent")

    # ------------------------------------------------------------------
    # Branch A: Quick Concierge (Preferences, Memory Recall, Weather Q&A)
    # ------------------------------------------------------------------
    quick_concierge = Agent(
        name="quick_concierge",
        model=_resolve_model(models, "quick_concierge", default_model),
        description="Handles preference updates, memory recall, and quick travel Q&A.",
        instruction=(
            "You are Voyage Concierge's quick-assist specialist.\n"
            "Current user preferences: {user:preferences?}\n"
            "Use `update_traveler_preferences` when the user states standing preferences "
            "(home airport, currency, dietary needs, accessibility, hotel style, avoid red-eyes).\n"
            "Use `get_traveler_preferences` to inspect saved settings.\n"
            "Use `recall_past_trips` or `load_memory` to search past trips.\n"
            "Use `get_weather_and_advisory` for seasonal weather or visa questions.\n"
            "Use `load_artifacts` if the user asks to review a saved itinerary artifact.\n"
            "Respond concisely and clearly."
        ),
        tools=[
            get_traveler_preferences,
            update_traveler_preferences,
            recall_past_trips,
            get_weather_and_advisory,
            load_memory,
            load_artifacts,
        ],
        output_key="quick_response",
    )

    def emit_quick_answer(node_input: str) -> Iterator[Event]:
        text = str(node_input).strip()
        yield _workflow_event(message=text)
        yield _workflow_event(output=text)

    emit_quick_answer_node = FunctionNode(func=emit_quick_answer, name="emit_quick_answer")

    # ------------------------------------------------------------------
    # Branch B: Context Preparation & Parallel Specialist Fan-Out
    # ------------------------------------------------------------------
    async def prepare_research_context(ctx: Context, node_input: dict[str, Any]) -> Event:
        brief = TripBrief.model_validate(_coerce_model_dict(node_input))
        raw_prefs = ctx.state.get(USER_PREFERENCES_KEY)
        prefs = (
            TravelerPreferences.model_validate(raw_prefs)
            if isinstance(raw_prefs, dict)
            else TravelerPreferences()
        )

        # Pull cross-session memory context if available
        memory_snippets: list[str] = []
        city_query = " ".join(stay.city for stay in brief.destinations)
        try:
            mem_resp = await ctx.search_memory(f"travel preferences {city_query}")
            for entry in getattr(mem_resp, "memories", []) or []:
                content = getattr(entry, "content", None)
                if content and getattr(content, "parts", None):
                    joined = " ".join(p.text for p in content.parts if getattr(p, "text", None))
                    if joined.strip():
                        memory_snippets.append(joined.strip()[:240])
        except Exception:
            memory_snippets = []

        research_prompt_payload = {
            "trip_brief": brief.model_dump(),
            "traveler_preferences": prefs.model_dump(),
            "recalled_memories": memory_snippets[:3],
        }
        return _workflow_event(
            output=json.dumps(research_prompt_payload),
            state={
                "trip_brief": brief.model_dump(),
                "traveler_preferences_snapshot": prefs.model_dump(),
                "recalled_memories": memory_snippets[:3],
            },
        )

    prepare_research_node = FunctionNode(
        func=prepare_research_context,
        name="prepare_research_context",
        retry_config=retry_policy,
    )

    # Parallel Specialist 1: Flights
    flight_research = Agent(
        name="flight_research",
        model=_resolve_model(models, "flight_research", default_model),
        description="Researches multi-city flight legs and lower-cost alternatives.",
        instruction=(
            "You are the Flight Research Specialist.\n"
            "Call `search_multi_city_flights` using the origin_airport, destination cities, "
            "travelers, cabin_class, avoid_red_eye, and preferred_currency from the user input.\n"
            "Return strictly valid JSON matching FlightResearchResult containing both "
            "recommended_legs and alternative_budget_legs so downstream budget refinement works."
        ),
        tools=[search_multi_city_flights],
        output_schema=FlightResearchResult,
        output_key="flight_research",
        include_contents="none",
    )

    # Parallel Specialist 2: Hotels
    hotel_research = Agent(
        name="hotel_research",
        model=_resolve_model(models, "hotel_research", default_model),
        description="Researches city hotels matching style, accessibility, and nightly caps.",
        instruction=(
            "You are the Hotel Research Specialist.\n"
            "For EVERY destination city in the user input, call `search_city_hotels` with the "
            "requested nights, max_hotel_nightly_usd, hotel_style, and accessibility requirement.\n"
            "Return strictly valid JSON matching HotelResearchResult including both "
            "recommended_hotels and alternative_budget_hotels for every city."
        ),
        tools=[search_city_hotels],
        output_schema=HotelResearchResult,
        output_key="hotel_research",
        include_contents="none",
    )

    # Parallel Specialist 3: Activities, Dining & Seasonal Weather
    activity_research = Agent(
        name="activity_research",
        model=_resolve_model(models, "activity_research", default_model),
        description=(
            "Researches curated activities, dietary dining, and seasonal weather advisories."
        ),
        instruction=(
            "You are the Local Activities & Weather Specialist.\n"
            "For EVERY destination city in the user input, call both "
            "`search_activities_and_dining` (passing interests, dietary_requirements, and "
            "accessibility_needs) and `get_weather_and_advisory` (passing travel_month).\n"
            "Return strictly valid JSON matching ActivityResearchResult."
        ),
        tools=[search_activities_and_dining, get_weather_and_advisory],
        output_schema=ActivityResearchResult,
        output_key="activity_research",
        include_contents="none",
    )

    research_join = JoinNode(name="research_join")

    def merge_research_bundle(ctx: Context, node_input: dict[str, Any]) -> Event:
        bundle = {
            "trip_brief": ctx.state.get("trip_brief", {}),
            "traveler_preferences": ctx.state.get("traveler_preferences_snapshot", {}),
            "recalled_memories": ctx.state.get("recalled_memories", []),
            "flights": _coerce_model_dict(node_input.get("flight_research", {})),
            "hotels": _coerce_model_dict(node_input.get("hotel_research", {})),
            "activities_and_weather": _coerce_model_dict(node_input.get("activity_research", {})),
        }
        return _workflow_event(
            output=json.dumps(bundle),
            state={"research_bundle": bundle},
        )

    merge_research_node = FunctionNode(
        func=merge_research_bundle,
        name="merge_research_bundle",
    )

    # ------------------------------------------------------------------
    # Stage 2: Itinerary Synthesis
    # ------------------------------------------------------------------
    itinerary_synthesizer = Agent(
        name="itinerary_synthesizer",
        model=_resolve_model(models, "itinerary_synthesizer", planner_model),
        description="Synthesizes parallel research into a verified multi-city ItineraryPlan.",
        instruction=(
            "You are the Lead Multi-City Itinerary Planner.\n"
            "Using the researched flights, hotels, activities, weather advisories, and "
            "traveler preferences in the user input:\n"
            "1. Select flight IDs, hotel IDs, and day-by-day activity IDs covering EVERY city.\n"
            "2. Respect max_daily_activities, dietary_requirements, accessibility_needs, "
            "and avoid_red_eye.\n"
            "3. Call `calculate_trip_budget` with the chosen catalog IDs to compute exact "
            "deterministic costs — NEVER guess arithmetic.\n"
            "4. Return strictly valid JSON matching ItineraryPlan."
        ),
        tools=[calculate_trip_budget],
        output_schema=ItineraryPlan,
        output_key="current_itinerary",
        include_contents="none",
    )

    # ------------------------------------------------------------------
    # Stage 3: Hybrid Deterministic + Critic Verification & Bounded Loop
    # ------------------------------------------------------------------
    async def deterministic_policy_verifier(ctx: Context, node_input: dict[str, Any]) -> Event:
        plan = ItineraryPlan.model_validate(_coerce_model_dict(node_input))
        brief = TripBrief.model_validate(ctx.state.get("trip_brief", {}))
        prefs = TravelerPreferences.model_validate(
            ctx.state.get("traveler_preferences_snapshot", {})
        )

        det_report = evaluate_itinerary_rules(plan=plan, brief=brief, preferences=prefs)
        iteration = int(ctx.state.get("refinement_iteration", 0))
        artifact_name = await save_itinerary_artifact(
            plan=plan,
            tool_context=ctx,
            filename=f"itinerary_draft_v{iteration + 1}.md",
        )

        payload = {
            "iteration": iteration,
            "max_iterations": max_revisions,
            "artifact_name": artifact_name,
            "deterministic_report": det_report.model_dump(),
            "itinerary": plan.model_dump(),
            "trip_brief": brief.model_dump(),
        }
        return _workflow_event(
            output=json.dumps(payload),
            state={
                "current_itinerary": plan.model_dump(),
                "deterministic_verification": det_report.model_dump(),
                "itinerary_artifact_name": artifact_name,
            },
        )

    deterministic_verify_node = FunctionNode(
        func=deterministic_policy_verifier,
        name="deterministic_policy_verifier",
    )

    verification_critic = Agent(
        name="verification_critic",
        model=_resolve_model(models, "verification_critic", default_model),
        description="Audits itinerary coherence, pacing, and deterministic policy results.",
        instruction=(
            "You are the Travel Quality & Budget Critic.\n"
            "Inspect the itinerary and the `deterministic_report` in the user input.\n"
            "If `deterministic_report.approved` is false, you MUST set `approved=false` and "
            "preserve all blocker violations while giving concrete cost/schedule swap guidance "
            "referencing the researched budget alternatives.\n"
            "Also check qualitative day-to-day flow and transit feasibility.\n"
            "Return strictly valid JSON matching VerificationReport."
        ),
        output_schema=VerificationReport,
        output_key="critic_report",
        include_contents="none",
    )

    def route_verification(ctx: Context, node_input: dict[str, Any]) -> Event:
        critic = VerificationReport.model_validate(_coerce_model_dict(node_input))
        det_raw = ctx.state.get("deterministic_verification")
        det = VerificationReport.model_validate(det_raw) if isinstance(det_raw, dict) else critic

        # Deterministic policy gate cannot be overridden by optimistic LLM approval
        det_blockers = [v for v in det.violations if v.severity == "blocker"]
        final_approved = bool(critic.approved and len(det_blockers) == 0)

        merged_violations = list(det.violations)
        existing_codes = {v.code for v in merged_violations}
        for v in critic.violations:
            if v.code not in existing_codes:
                merged_violations.append(v)

        merged_report = VerificationReport(
            approved=final_approved,
            compliance_score=min(det.compliance_score, critic.compliance_score),
            violations=merged_violations,
            refinement_instructions=(critic.refinement_instructions or det.refinement_instructions),
        )

        iteration = int(ctx.state.get("refinement_iteration", 0))
        METRICS.record_verification(approved=final_approved, is_retry=iteration > 0)

        if final_approved or iteration >= max_revisions:
            if not final_approved:
                logger.warning(
                    "Refinement loop reached max_iterations=%d; proceeding with best-effort plan.",
                    max_revisions,
                )
            return _workflow_event(
                output=json.dumps(
                    {
                        "itinerary": ctx.state.get("current_itinerary", {}),
                        "verification": merged_report.model_dump(),
                        "iterations_used": iteration,
                    }
                ),
                route="ready_for_approval",
                state={
                    "verification_report": merged_report.model_dump(),
                    "refinement_iteration": iteration,
                },
            )

        next_iteration = iteration + 1
        refinement_payload = {
            "iteration": next_iteration,
            "current_itinerary": ctx.state.get("current_itinerary", {}),
            "verification_report": merged_report.model_dump(),
            "research_bundle": ctx.state.get("research_bundle", {}),
        }
        return _workflow_event(
            output=json.dumps(refinement_payload),
            route="revise",
            state={
                "verification_report": merged_report.model_dump(),
                "refinement_iteration": next_iteration,
            },
        )

    verification_router_node = FunctionNode(
        func=route_verification,
        name="verification_router",
    )

    itinerary_refiner = Agent(
        name="itinerary_refiner",
        model=_resolve_model(models, "itinerary_refiner", planner_model),
        description="Revises an itinerary to resolve budget, pacing, or preference violations.",
        instruction=(
            "You are the Itinerary Budget & Constraint Refiner.\n"
            "Your previous itinerary failed verification. Inspect `verification_report` and "
            "`research_bundle` in the user input.\n"
            "1. Fix EVERY blocker violation (e.g., swap luxury hotels for boutique/budget "
            "alternatives from `research_bundle.hotels`, replace red-eye flights, trim "
            "overpacked days).\n"
            "2. Call `calculate_trip_budget` with the updated catalog IDs to confirm exact math.\n"
            "3. Explain your changes briefly in `revision_notes`.\n"
            "Return strictly valid JSON matching ItineraryPlan."
        ),
        tools=[calculate_trip_budget],
        output_schema=ItineraryPlan,
        output_key="current_itinerary",
        include_contents="none",
    )

    # ------------------------------------------------------------------
    # Stage 4: Human-in-the-Loop (HITL) Booking Approval Gate
    # ------------------------------------------------------------------
    async def booking_approval_gate(
        ctx: Context, node_input: Any
    ) -> AsyncIterator[Event | RequestInput]:
        brief = TripBrief.model_validate(ctx.state.get("trip_brief", {}))
        plan = ItineraryPlan.model_validate(ctx.state.get("current_itinerary", {}))
        report = VerificationReport.model_validate(
            ctx.state.get("verification_report", {"approved": True, "compliance_score": 100})
        )

        if not brief.request_booking_approval:
            yield _workflow_event(
                output=plan.model_dump(),
                route="declined",
                state={"booking_approved": False},
            )
            return

        approval_seq = int(ctx.state.get("approval_seq", 0))
        interrupt_id = f"booking_approval_{approval_seq}"
        answer = ctx.resume_inputs.get(interrupt_id)

        if answer is None:
            summary_payload = {
                "trip_title": plan.trip_title,
                "total_usd": plan.budget.total_usd,
                "budget_cap_usd": plan.budget.budget_cap_usd,
                "within_budget": plan.budget.within_budget,
                "compliance_score": report.compliance_score,
                "selected_flight_ids": plan.selected_flight_ids,
                "selected_hotel_ids": plan.selected_hotel_ids,
                "artifact_name": ctx.state.get("itinerary_artifact_name", ""),
                "cancellation_policy": "Synthetic Flex: 100% free cancellation up to 48h prior.",
            }
            yield RequestInput(
                interrupt_id=interrupt_id,
                message=(
                    f"Itinerary '{plan.trip_title}' verified "
                    f"(score {report.compliance_score}/100, "
                    f"total ${plan.budget.total_usd:,.2f} USD vs cap "
                    f"${plan.budget.budget_cap_usd:,.2f} USD). "
                    "Approve simulated reservation? Respond with approved=true/false."
                ),
                payload=summary_payload,
                response_schema=BookingApprovalDecision,
            )
            return

        approved = False
        note = ""
        if isinstance(answer, dict):
            raw_val = answer.get("approved", answer.get("result", False))
            approved = (
                raw_val
                if isinstance(raw_val, bool)
                else str(raw_val).strip().lower() in {"true", "yes", "y", "approve", "approved"}
            )
            note = str(answer.get("traveler_note", ""))
        else:
            approved = str(answer).strip().lower() in {"true", "yes", "y", "approve", "approved"}

        METRICS.record_hitl_decision(approved=approved)
        yield _workflow_event(
            output={
                "approved": approved,
                "traveler_note": note,
                "plan": plan.model_dump(),
            },
            route="approved" if approved else "declined",
            state={
                "booking_approved": approved,
                "booking_decision_note": note,
                "approval_seq": approval_seq + 1,
            },
        )

    booking_approval_node = FunctionNode(
        func=booking_approval_gate,
        name="booking_approval_gate",
        rerun_on_resume=True,
    )

    async def execute_reservation(ctx: Context, node_input: Any) -> AsyncIterator[Event]:
        plan = ItineraryPlan.model_validate(ctx.state.get("current_itinerary", {}))
        artifact_name = await save_itinerary_artifact(
            plan=plan,
            tool_context=ctx,
            filename="confirmed_itinerary.md",
        )
        booking_env = create_simulated_reservation(
            trip_title=plan.trip_title,
            flight_ids=plan.selected_flight_ids,
            hotel_ids=plan.selected_hotel_ids,
            total_usd=plan.budget.total_usd,
            tool_context=ctx,
        )
        receipt = booking_env.get("data", {}).get("receipt", {})
        markdown = render_itinerary_markdown(plan)
        final_text = (
            f"## Simulated Reservation Confirmed — {receipt.get('confirmation_code', 'N/A')}\n"
            f"- **Status:** {receipt.get('status', 'confirmed')}\n"
            f"- **Total:** ${plan.budget.total_usd:,.2f} USD\n"
            f"- **Cancellation Policy:** {receipt.get('cancellation_policy', '')}\n"
            f"- **Saved Artifact:** `{artifact_name}`\n\n"
            f"{markdown}"
        )
        yield _workflow_event(message=final_text)
        yield _workflow_event(
            output={
                "status": "booked",
                "receipt": receipt,
                "artifact_name": artifact_name,
                "itinerary": plan.model_dump(),
            }
        )

    execute_reservation_node = FunctionNode(
        func=execute_reservation,
        name="execute_reservation",
    )

    async def finalize_plan_only(ctx: Context, node_input: Any) -> AsyncIterator[Event]:
        plan = ItineraryPlan.model_validate(ctx.state.get("current_itinerary", {}))
        report = VerificationReport.model_validate(
            ctx.state.get("verification_report", {"approved": True, "compliance_score": 100})
        )
        artifact_name = await save_itinerary_artifact(
            plan=plan,
            tool_context=ctx,
            filename="final_itinerary.md",
        )
        markdown = render_itinerary_markdown(plan)
        final_text = (
            "## Final Verified Itinerary (No Reservation Placed)\n"
            f"- **Verification Score:** {report.compliance_score}/100\n"
            f"- **Saved Artifact:** `{artifact_name}`\n\n"
            f"{markdown}"
        )
        yield _workflow_event(message=final_text)
        yield _workflow_event(
            output={
                "status": "plan_only",
                "verification": report.model_dump(),
                "artifact_name": artifact_name,
                "itinerary": plan.model_dump(),
            }
        )

    finalize_plan_node = FunctionNode(
        func=finalize_plan_only,
        name="finalize_plan_only",
    )

    # ------------------------------------------------------------------
    # Assemble Explicit ADK 2.x Workflow Graph
    # ------------------------------------------------------------------
    return Workflow(
        name="voyage_concierge_workflow",
        description=(
            "Smart multi-city travel and budget concierge with parallel flight/hotel/activity "
            "research, deterministic budget verification loop, persistent preferences/memory, "
            "artifact offloading, and Human-in-the-Loop booking confirmation."
        ),
        edges=[
            ("START", intake_router, dispatch_intent_node),
            (
                dispatch_intent_node,
                {
                    "quick_answer": quick_concierge,
                    "plan_trip": prepare_research_node,
                },
            ),
            (quick_concierge, emit_quick_answer_node),
            (
                prepare_research_node,
                (flight_research, hotel_research, activity_research),
            ),
            (
                (flight_research, hotel_research, activity_research),
                research_join,
            ),
            (
                research_join,
                merge_research_node,
                itinerary_synthesizer,
                deterministic_verify_node,
                verification_critic,
                verification_router_node,
            ),
            (
                verification_router_node,
                {
                    "revise": itinerary_refiner,
                    "ready_for_approval": booking_approval_node,
                },
            ),
            (itinerary_refiner, deterministic_verify_node),
            (
                booking_approval_node,
                {
                    "approved": execute_reservation_node,
                    "declined": finalize_plan_node,
                },
            ),
        ],
    )


def build_voyage_app(
    *,
    settings: Settings | None = None,
    models: ModelSpec | Mapping[str, ModelSpec] | None = None,
    app_name: str | None = None,
) -> App:
    """Create the production ADK App wrapping the workflow, resumability, and plugins."""
    cfg = settings or get_settings()
    tracer = configure_observability(cfg)
    workflow = build_voyage_workflow(settings=cfg, models=models)

    return App(
        name=app_name or cfg.app_name,
        root_agent=workflow,
        resumability_config=ResumabilityConfig(is_resumable=True),
        plugins=[
            SafetyGuardrailPlugin(max_tool_calls_per_turn=cfg.max_tool_calls_per_turn),
            ObservabilityPlugin(tracer=tracer),
            ContextFilterPlugin(num_invocations_to_keep=cfg.context_invocations_to_keep),
            ReflectAndRetryToolPlugin(max_retries=2, throw_exception_if_retry_exceeded=False),
            MemoryPersistencePlugin(),
        ],
    )


# Standard ADK CLI exports (`adk web`, `adk run`, `adk api_server`)
root_agent = build_voyage_workflow()
app = build_voyage_app()
