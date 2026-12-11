"""Deterministic flight search and multi-leg routing tools."""

from __future__ import annotations

import itertools
from typing import Any

from google.adk.tools import ToolContext

from voyage_concierge.data.synthetic_catalog import (
    CITY_TO_AIRPORT,
    FX_RATES_FROM_USD,
    SYNTHETIC_FLIGHTS,
)
from voyage_concierge.schemas import FlightOption, ToolEnvelope


def _normalize_airport(location: str) -> str:
    cleaned = location.strip()
    upper = cleaned.upper()
    if len(upper) == 3 and upper.isalpha():
        return upper
    return CITY_TO_AIRPORT.get(cleaned.lower(), upper)


def search_multi_city_flights(
    origin: str,
    destination_cities: list[str],
    travelers: int = 2,
    cabin_class: str = "economy",
    avoid_red_eye: bool = True,
    max_stops: int = 1,
    currency: str = "USD",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic multi-city flight legs returning to the origin airport.

    Builds an open-jaw / multi-city sequence: origin -> city[0] -> ... -> city[-1] -> origin.
    Applies cabin class, stop count, and red-eye avoidance filters, and also surfaces
    lower-cost fallback legs when available for budget refinement.

    Args:
      origin: 3-letter origin airport code or city name (e.g., 'SFO', 'JFK').
      destination_cities: Ordered list of destination cities (e.g., ['Tokyo', 'Kyoto']).
      travelers: Number of adult travelers (1-12).
      cabin_class: Desired cabin ('economy', 'premium_economy', or 'business').
      avoid_red_eye: If True, prioritize daytime departures and flag red-eye options.
      max_stops: Maximum layovers per leg (0-3).
      currency: Output display currency ('USD', 'EUR', 'GBP', 'JPY', 'CAD', 'AUD').
      tool_context: ADK ToolContext (injected automatically by the framework).

    Returns:
      Structured ToolEnvelope dictionary with per-leg options and subtotal estimates.
    """
    if not destination_cities:
        return ToolEnvelope(
            status="error",
            error_code="EMPTY_DESTINATIONS",
            message="At least one destination city is required to search flights.",
        ).model_dump()

    if travelers < 1 or travelers > 12:
        return ToolEnvelope(
            status="error",
            error_code="INVALID_TRAVELER_COUNT",
            message="Travelers must be between 1 and 12.",
        ).model_dump()

    fx_rate = FX_RATES_FROM_USD.get(currency.upper(), 1.0)
    origin_code = _normalize_airport(origin)
    dest_codes = [_normalize_airport(city) for city in destination_cities]

    # Build ordered leg pairs: origin -> d1 -> d2 -> ... -> origin
    route_codes = [origin_code, *dest_codes, origin_code]
    leg_pairs = list(itertools.pairwise(route_codes))

    recommended_legs: list[dict[str, Any]] = []
    alternative_legs: list[dict[str, Any]] = []
    missing_legs: list[str] = []

    for leg_origin, leg_dest in leg_pairs:
        matches = [
            FlightOption(**f)
            for f in SYNTHETIC_FLIGHTS
            if f["origin"] == leg_origin
            and f["destination"] == leg_dest
            and f["stops"] <= max_stops
        ]
        if not matches:
            missing_legs.append(f"{leg_origin}->{leg_dest}")
            continue

        # Sort preferred options: exact cabin match, non-red-eye if requested, lowest price
        preferred = sorted(
            matches,
            key=lambda opt: (
                0 if opt.cabin_class == cabin_class else 1,
                1 if (avoid_red_eye and opt.is_red_eye) else 0,
                opt.price_per_person_usd,
            ),
        )
        recommended_legs.append(preferred[0].model_dump())

        # Surface cheapest economy fallback for refinement loops
        cheapest = sorted(matches, key=lambda opt: opt.price_per_person_usd)[0]
        if cheapest.flight_id != preferred[0].flight_id:
            alternative_legs.append(cheapest.model_dump())

    total_usd = round(sum(leg["price_per_person_usd"] for leg in recommended_legs) * travelers, 2)
    if tool_context is not None:
        tool_context.state["temp:last_flight_search_usd"] = total_usd
        tool_context.state["app:fx_rates"] = FX_RATES_FROM_USD

    status_msg = (
        f"Found {len(recommended_legs)} flight legs for {travelers} traveler(s)."
        if not missing_legs
        else f"Found {len(recommended_legs)} legs; no direct catalog routes for {missing_legs}."
    )

    return ToolEnvelope(
        status="ok" if recommended_legs else "error",
        error_code=None if recommended_legs else "NO_ROUTES_FOUND",
        message=status_msg,
        data={
            "origin_airport": origin_code,
            "route_airports": route_codes,
            "travelers": travelers,
            "recommended_legs": recommended_legs,
            "alternative_budget_legs": alternative_legs,
            "missing_legs": missing_legs,
            "total_flights_usd": total_usd,
            "currency": currency.upper(),
            "total_flights_display": round(total_usd * fx_rate, 2),
        },
    ).model_dump()
