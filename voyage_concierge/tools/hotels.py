"""Deterministic hotel search and style/budget filtering tools."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from voyage_concierge.data.synthetic_catalog import SYNTHETIC_HOTELS
from voyage_concierge.schemas import HotelOption, ToolEnvelope


def search_city_hotels(
    city: str,
    nights: int,
    max_nightly_usd: float = 300.0,
    preferred_style: str = "boutique",
    require_wheelchair_accessible: bool = False,
    min_rating: float = 4.0,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic hotels for a specific destination city.

    Returns primary hotel matches aligned with style and budget constraints, plus
    budget fallback properties so the Itinerary Refiner can trade down cleanly when
    overall trip spend exceeds the traveler's cap.

    Args:
      city: Destination city name (e.g., 'Tokyo', 'Kyoto', 'Lisbon', 'Barcelona').
      nights: Number of nights staying in the city (1-21).
      max_nightly_usd: Target maximum nightly rate in USD.
      preferred_style: Desired tier ('budget', 'boutique', 'business', or 'luxury').
      require_wheelchair_accessible: If True, filter out non-accessible properties.
      min_rating: Minimum guest rating threshold (1.0-5.0).
      tool_context: ADK ToolContext (injected automatically).

    Returns:
      Structured ToolEnvelope dictionary with recommended and fallback hotels.
    """
    if nights < 1 or nights > 21:
        return ToolEnvelope(
            status="error",
            error_code="INVALID_NIGHTS",
            message="Nights must be between 1 and 21.",
        ).model_dump()

    city_lower = city.strip().lower()
    candidates = [
        HotelOption(**h)
        for h in SYNTHETIC_HOTELS
        if h["city"].lower() == city_lower
        and h["rating"] >= min_rating
        and (not require_wheelchair_accessible or h["wheelchair_accessible"])
    ]

    if not candidates:
        return ToolEnvelope(
            status="error",
            error_code="CITY_NOT_IN_CATALOG",
            message=f"No synthetic hotels found matching filters in '{city}'.",
            data={"supported_cities": sorted({h["city"] for h in SYNTHETIC_HOTELS})},
        ).model_dump()

    within_cap = [h for h in candidates if h.nightly_rate_usd <= max_nightly_usd]
    ranked = sorted(
        within_cap or candidates,
        key=lambda h: (
            0 if h.style == preferred_style else 1,
            -h.rating,
            h.nightly_rate_usd,
        ),
    )
    cheapest_ranked = sorted(candidates, key=lambda h: h.nightly_rate_usd)

    primary = ranked[0]
    fallback = cheapest_ranked[0]
    total_stay_usd = round(primary.nightly_rate_usd * nights, 2)

    if tool_context is not None:
        tool_context.state[f"temp:hotel_quote_{city_lower}_usd"] = total_stay_usd

    return ToolEnvelope(
        status="ok",
        message=f"Found {len(candidates)} hotel option(s) in {primary.city} for {nights} night(s).",
        data={
            "city": primary.city,
            "nights": nights,
            "recommended_hotel": primary.model_dump(),
            "recommended_stay_total_usd": total_stay_usd,
            "budget_fallback_hotel": fallback.model_dump(),
            "budget_fallback_stay_total_usd": round(fallback.nightly_rate_usd * nights, 2),
            "all_matching_hotels": [h.model_dump() for h in ranked],
        },
    ).model_dump()
