"""Traveler preference state, artifact offloading, and long-term memory tools."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext
from google.genai import types

from voyage_concierge.schemas import ItineraryPlan, ToolEnvelope, TravelerPreferences

USER_PREFERENCES_KEY = "user:preferences"


def get_traveler_preferences(tool_context: ToolContext) -> dict[str, Any]:
    """Load the traveler's persistent preferences from `user:preferences` state.

    Args:
      tool_context: ADK ToolContext (injected automatically).

    Returns:
      Structured ToolEnvelope containing the validated TravelerPreferences profile.
    """
    raw = tool_context.state.get(USER_PREFERENCES_KEY)
    prefs = (
        TravelerPreferences.model_validate(raw) if isinstance(raw, dict) else TravelerPreferences()
    )
    return ToolEnvelope(
        status="ok",
        message="Loaded traveler preferences.",
        data={"preferences": prefs.model_dump()},
    ).model_dump()


def update_traveler_preferences(
    tool_context: ToolContext,
    home_airport: str | None = None,
    preferred_currency: str | None = None,
    cabin_class: str | None = None,
    hotel_style: str | None = None,
    max_hotel_nightly_usd: float | None = None,
    dietary_requirements: list[str] | None = None,
    accessibility_needs: list[str] | None = None,
    avoid_red_eye: bool | None = None,
    max_daily_activities: int | None = None,
    interests: list[str] | None = None,
) -> dict[str, Any]:
    """Update persistent traveler preferences in `user:preferences` scoped state.

    Preferences written under the `user:` prefix persist across sessions for the
    same user in ADK session services.

    Args:
      tool_context: ADK ToolContext (injected automatically).
      home_airport: Optional 3-letter origin airport code (e.g., 'SFO', 'JFK').
      preferred_currency: Optional currency code ('USD', 'EUR', 'GBP', 'JPY', 'CAD', 'AUD').
      cabin_class: Optional cabin ('economy', 'premium_economy', 'business').
      hotel_style: Optional hotel tier ('budget', 'boutique', 'business', 'luxury').
      max_hotel_nightly_usd: Optional nightly USD rate cap.
      dietary_requirements: Optional list of dietary tags (e.g., ['vegetarian']).
      accessibility_needs: Optional list of accessibility tags (e.g., ['wheelchair_accessible']).
      avoid_red_eye: Optional boolean to avoid overnight red-eye flights.
      max_daily_activities: Optional cap on scheduled activities per day (1-6).
      interests: Optional list of activity interests (e.g., ['culture', 'food', 'nature']).

    Returns:
      Structured ToolEnvelope containing the updated TravelerPreferences profile.
    """
    existing = tool_context.state.get(USER_PREFERENCES_KEY)
    current = (
        TravelerPreferences.model_validate(existing).model_dump()
        if isinstance(existing, dict)
        else TravelerPreferences().model_dump()
    )

    updates = {
        "home_airport": home_airport,
        "preferred_currency": preferred_currency,
        "cabin_class": cabin_class,
        "hotel_style": hotel_style,
        "max_hotel_nightly_usd": max_hotel_nightly_usd,
        "dietary_requirements": dietary_requirements,
        "accessibility_needs": accessibility_needs,
        "avoid_red_eye": avoid_red_eye,
        "max_daily_activities": max_daily_activities,
        "interests": interests,
    }
    for key, value in updates.items():
        if value is not None:
            current[key] = value

    try:
        validated = TravelerPreferences.model_validate(current)
    except Exception as exc:
        return ToolEnvelope(
            status="error",
            error_code="INVALID_PREFERENCE_VALUE",
            message=f"Could not update traveler preferences: {exc}",
        ).model_dump()

    tool_context.state[USER_PREFERENCES_KEY] = validated.model_dump()
    return ToolEnvelope(
        status="ok",
        message="Updated persistent traveler preferences in user-scoped state.",
        data={"preferences": validated.model_dump()},
    ).model_dump()


async def recall_past_trips(
    query: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Search long-term MemoryService for past trips, preferences, or notes.

    Args:
      query: Natural-language query (e.g., 'Japan preferences' or 'past hotels').
      tool_context: ADK ToolContext (injected automatically).

    Returns:
      Structured ToolEnvelope with matching memory snippets.
    """
    try:
        response = await tool_context.search_memory(query)
    except Exception as exc:
        return ToolEnvelope(
            status="ok",
            message=(
                f"Memory service unavailable in current context ({exc}); returning empty recall."
            ),
            data={"memories": []},
        ).model_dump()

    snippets: list[dict[str, Any]] = []
    for entry in getattr(response, "memories", []) or []:
        text_parts = []
        content = getattr(entry, "content", None)
        if content and getattr(content, "parts", None):
            for part in content.parts:
                if getattr(part, "text", None):
                    text_parts.append(part.text)
        snippets.append(
            {
                "author": getattr(entry, "author", "unknown"),
                "timestamp": str(getattr(entry, "timestamp", "")),
                "text": " ".join(text_parts).strip(),
            }
        )

    return ToolEnvelope(
        status="ok",
        message=f"Retrieved {len(snippets)} long-term memory match(es) for '{query}'.",
        data={"query": query, "memories": snippets},
    ).model_dump()


def render_itinerary_markdown(plan: ItineraryPlan) -> str:
    """Render an ItineraryPlan as a clean Markdown dossier for artifact offloading."""
    lines = [
        f"# {plan.trip_title}",
        "",
        plan.summary,
        "",
        "## Budget Summary",
        f"- **Flights:** ${plan.budget.flights_usd:,.2f} USD",
        f"- **Lodging:** ${plan.budget.lodging_usd:,.2f} USD",
        f"- **Activities & Dining:** ${plan.budget.activities_and_dining_usd:,.2f} USD",
        f"- **Contingency Buffer:** ${plan.budget.contingency_buffer_usd:,.2f} USD",
        (
            f"- **Total:** ${plan.budget.total_usd:,.2f} USD "
            f"(Cap: ${plan.budget.budget_cap_usd:,.2f} USD | "
            f"Remaining: ${plan.budget.remaining_usd:,.2f} USD)"
        ),
        (
            f"- **Display Currency ({plan.budget.display_currency}):** "
            f"{plan.budget.total_display_currency:,.2f} {plan.budget.display_currency}"
        ),
        "",
        "## Selected Reservations",
        f"- **Flight IDs:** {', '.join(plan.selected_flight_ids) or 'None'}",
        f"- **Hotel IDs:** {', '.join(plan.selected_hotel_ids) or 'None'}",
        "",
        "## Day-by-Day Schedule",
    ]

    for day in plan.days:
        lines.append(f"### Day {day.day_number} — {day.city} ({day.hotel_name})")
        if day.transit_notes:
            lines.append(f"- **Transit:** {day.transit_notes}")
        for act in day.activities:
            lines.append(f"- {act}")
        lines.append(f"- **Est. Daily Spend:** ${day.daily_estimated_spend_usd:,.2f} USD")
        lines.append("")

    if plan.advisories:
        lines.append("## Weather & Travel Advisories")
        for adv in plan.advisories:
            lines.append(f"- {adv}")
        lines.append("")

    return "\n".join(lines)


async def save_itinerary_artifact(
    plan: ItineraryPlan,
    tool_context: ToolContext,
    filename: str = "latest_itinerary.md",
) -> str:
    """Persist full itinerary Markdown to ADK ArtifactService to keep context lean."""
    markdown = render_itinerary_markdown(plan)
    part = types.Part.from_bytes(
        data=markdown.encode("utf-8"),
        mime_type="text/markdown",
    )
    try:
        version = await tool_context.save_artifact(filename=filename, artifact=part)
        artifact_ref = f"{filename}@v{version}"
    except Exception:
        artifact_ref = f"{filename}@inline"
    tool_context.state["itinerary_artifact_name"] = artifact_ref
    return artifact_ref
