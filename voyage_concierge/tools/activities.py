"""Deterministic activity, dietary dining, and seasonal weather advisory tools."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from voyage_concierge.data.synthetic_catalog import (
    SYNTHETIC_ACTIVITIES,
    SYNTHETIC_VISA_ADVISORIES,
    SYNTHETIC_WEATHER,
    month_to_season,
)
from voyage_concierge.schemas import ActivityOption, ToolEnvelope, WeatherAdvisory


def search_activities_and_dining(
    city: str,
    travelers: int = 2,
    interests: list[str] | None = None,
    dietary_requirements: list[str] | None = None,
    accessibility_needs: list[str] | None = None,
    max_results: int = 4,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic city activities and dining experiences matching traveler constraints.

    Prioritizes experiences tagged with the traveler's dietary requirements,
    accessibility needs, and thematic interests.

    Args:
      city: Destination city name (e.g., 'Tokyo', 'Kyoto', 'Lisbon', 'Barcelona').
      travelers: Number of travelers for subtotal estimation.
      interests: Preferred themes (e.g., ['culture', 'food', 'nature']).
      dietary_requirements: Dietary tags (e.g., ['vegetarian', 'vegan', 'gluten_free']).
      accessibility_needs: Accessibility tags (e.g., ['wheelchair_accessible']).
      max_results: Maximum number of activities to return (1-10).
      tool_context: ADK ToolContext (injected automatically).

    Returns:
      Structured ToolEnvelope dictionary with ranked activities and estimated costs.
    """
    city_lower = city.strip().lower()
    raw = [ActivityOption(**a) for a in SYNTHETIC_ACTIVITIES if a["city"].lower() == city_lower]
    if not raw:
        return ToolEnvelope(
            status="error",
            error_code="CITY_NOT_IN_CATALOG",
            message=f"No synthetic activities found for '{city}'.",
        ).model_dump()

    interest_set = {i.strip().lower() for i in (interests or [])}
    dietary_set = {d.strip().lower() for d in (dietary_requirements or [])}
    access_set = {a.strip().lower() for a in (accessibility_needs or [])}

    def _score(act: ActivityOption) -> tuple[int, int, float]:
        tags = {t.lower() for t in act.tags}
        access_penalty = 0 if (not access_set or access_set.issubset(tags)) else 1
        dietary_bonus = 0
        if act.category == "food" and dietary_set:
            dietary_bonus = -2 if dietary_set.intersection(tags) else 2
        interest_bonus = -len(interest_set.intersection(tags | {act.category.lower()}))
        return (access_penalty, dietary_bonus + interest_bonus, act.price_per_person_usd)

    ranked = sorted(raw, key=_score)[: max(1, min(max_results, 10))]
    estimated_total = round(sum(a.price_per_person_usd for a in ranked) * max(1, travelers), 2)

    if tool_context is not None:
        tool_context.state[f"temp:activities_{city_lower}_count"] = len(ranked)

    return ToolEnvelope(
        status="ok",
        message=f"Returned {len(ranked)} curated experience(s) in {ranked[0].city}.",
        data={
            "city": ranked[0].city,
            "activities": [a.model_dump() for a in ranked],
            "estimated_total_usd": estimated_total,
        },
    ).model_dump()


def get_weather_and_advisory(
    city: str,
    travel_month: str = "October",
) -> dict[str, Any]:
    """Return synthetic seasonal weather profile, packing advice, and entry notes.

    Args:
      city: Destination city name.
      travel_month: Travel month or season (e.g., 'October', 'Spring').

    Returns:
      Structured ToolEnvelope dictionary containing WeatherAdvisory fields.
    """
    city_lower = city.strip().lower()
    season = month_to_season(travel_month)
    city_weather = SYNTHETIC_WEATHER.get(city_lower)
    if not city_weather:
        return ToolEnvelope(
            status="error",
            error_code="WEATHER_NOT_FOUND",
            message=f"No synthetic weather profile available for '{city}'.",
        ).model_dump()

    profile = city_weather[season]
    advisory = WeatherAdvisory(
        city=city.strip().title(),
        season=season,
        avg_high_c=profile["avg_high_c"],
        avg_low_c=profile["avg_low_c"],
        rain_chance_pct=profile["rain_chance_pct"],
        packing_tip=profile["packing_tip"],
        visa_note=SYNTHETIC_VISA_ADVISORIES.get(
            city_lower,
            "Synthetic Advisory: Verify standard passport validity (6+ months) before travel.",
        ),
    )
    return ToolEnvelope(
        status="ok",
        message=f"Loaded {season} advisory for {advisory.city}.",
        data={"advisory": advisory.model_dump()},
    ).model_dump()
