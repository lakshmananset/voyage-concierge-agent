"""Deterministic trip budget calculator and constraint verifier tools."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from voyage_concierge.data.synthetic_catalog import (
    FX_RATES_FROM_USD,
    SYNTHETIC_ACTIVITIES,
    SYNTHETIC_FLIGHTS,
    SYNTHETIC_HOTELS,
)
from voyage_concierge.schemas import (
    BudgetBreakdown,
    ItineraryPlan,
    PolicyViolation,
    ToolEnvelope,
    TravelerPreferences,
    TripBrief,
    VerificationReport,
)

FLIGHT_INDEX = {f["flight_id"]: f for f in SYNTHETIC_FLIGHTS}
HOTEL_INDEX = {h["hotel_id"]: h for h in SYNTHETIC_HOTELS}
ACTIVITY_INDEX = {a["activity_id"]: a for a in SYNTHETIC_ACTIVITIES}


def calculate_trip_budget(
    flight_ids: list[str],
    hotel_nights: dict[str, int],
    activity_ids: list[str],
    travelers: int,
    budget_cap_usd: float,
    currency: str = "USD",
    contingency_pct: float = 0.05,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Deterministically compute itemized multi-city trip cost from catalog IDs.

    Never relies on LLM arithmetic: looks up verified catalog prices for every
    flight, hotel stay, and activity, adds an optional contingency buffer, and
    converts the final total to the traveler's preferred currency.

    Args:
      flight_ids: List of catalog flight IDs (e.g., ['PH-101', 'SB-302', 'PH-102']).
      hotel_nights: Mapping of hotel_id -> number of nights (e.g., {'HT-TYO-01': 3}).
      activity_ids: List of catalog activity IDs.
      travelers: Number of travelers.
      budget_cap_usd: Maximum allowable all-in trip budget in USD.
      currency: Display currency code (default 'USD').
      contingency_pct: Contingency percentage buffer (default 0.05 = 5%).
      tool_context: ADK ToolContext (injected automatically).

    Returns:
      Structured ToolEnvelope dictionary containing validated BudgetBreakdown.
    """
    unknown_ids: list[str] = []

    flights_usd = 0.0
    for fid in flight_ids:
        flight = FLIGHT_INDEX.get(fid)
        if not flight:
            unknown_ids.append(fid)
            continue
        flights_usd += float(flight["price_per_person_usd"]) * travelers

    lodging_usd = 0.0
    for hid, nights in hotel_nights.items():
        hotel = HOTEL_INDEX.get(hid)
        if not hotel:
            unknown_ids.append(hid)
            continue
        lodging_usd += float(hotel["nightly_rate_usd"]) * max(1, int(nights))

    activities_usd = 0.0
    for aid in activity_ids:
        activity = ACTIVITY_INDEX.get(aid)
        if not activity:
            unknown_ids.append(aid)
            continue
        activities_usd += float(activity["price_per_person_usd"]) * travelers

    if unknown_ids:
        return ToolEnvelope(
            status="error",
            error_code="UNKNOWN_CATALOG_IDS",
            message=f"Catalog IDs not found: {unknown_ids}",
            data={"unknown_ids": unknown_ids},
        ).model_dump()

    subtotal = flights_usd + lodging_usd + activities_usd
    contingency = round(subtotal * max(0.0, min(contingency_pct, 0.25)), 2)
    total_usd = round(subtotal + contingency, 2)
    remaining_usd = round(budget_cap_usd - total_usd, 2)
    fx = FX_RATES_FROM_USD.get(currency.upper(), 1.0)

    breakdown = BudgetBreakdown(
        flights_usd=round(flights_usd, 2),
        lodging_usd=round(lodging_usd, 2),
        activities_and_dining_usd=round(activities_usd, 2),
        contingency_buffer_usd=contingency,
        total_usd=total_usd,
        budget_cap_usd=round(budget_cap_usd, 2),
        remaining_usd=remaining_usd,
        within_budget=total_usd <= budget_cap_usd,
        display_currency=currency.upper(),
        total_display_currency=round(total_usd * fx, 2),
    )

    if tool_context is not None:
        tool_context.state["temp:last_budget_calc"] = breakdown.model_dump()

    return ToolEnvelope(
        status="ok",
        message=(
            f"Budget total ${breakdown.total_usd:.2f} USD "
            f"({'within' if breakdown.within_budget else 'EXCEEDS'} "
            f"cap of ${breakdown.budget_cap_usd:.2f} USD)."
        ),
        data={"budget": breakdown.model_dump()},
    ).model_dump()


def evaluate_itinerary_rules(
    plan: ItineraryPlan,
    brief: TripBrief,
    preferences: TravelerPreferences,
) -> VerificationReport:
    """Deterministic constraint checker for budget, pacing, accessibility, and red-eye rules.

    Separated as a pure Python function so both ADK workflow nodes and unit tests
    can verify itinerary compliance deterministically without LLM drift.
    """
    violations: list[PolicyViolation] = []

    # 1. Recompute true catalog costs to prevent LLM hallucinated math
    hotel_nights: dict[str, int] = {}
    for day in plan.days:
        if day.hotel_id in HOTEL_INDEX:
            hotel_nights[day.hotel_id] = hotel_nights.get(day.hotel_id, 0) + 1

    # Fallback if days didn't list every selected hotel
    if not hotel_nights and plan.selected_hotel_ids:
        for idx, hid in enumerate(plan.selected_hotel_ids):
            if hid in HOTEL_INDEX:
                nights = brief.destinations[idx].nights if idx < len(brief.destinations) else 2
                hotel_nights[hid] = nights

    all_activity_ids = [
        aid for day in plan.days for aid in day.activity_ids if aid in ACTIVITY_INDEX
    ]

    recalc_flights = sum(
        float(FLIGHT_INDEX[fid]["price_per_person_usd"]) * brief.travelers
        for fid in plan.selected_flight_ids
        if fid in FLIGHT_INDEX
    )
    recalc_lodging = sum(
        float(HOTEL_INDEX[hid]["nightly_rate_usd"]) * nights for hid, nights in hotel_nights.items()
    )
    recalc_activities = sum(
        float(ACTIVITY_INDEX[aid]["price_per_person_usd"]) * brief.travelers
        for aid in all_activity_ids
    )
    verified_total = (
        round((recalc_flights + recalc_lodging + recalc_activities) * 1.05, 2)
        if (recalc_flights or recalc_lodging)
        else plan.budget.total_usd
    )

    effective_total = max(verified_total, plan.budget.total_usd)

    # Rule 1: Budget compliance
    if effective_total > brief.total_budget_usd:
        overage = round(effective_total - brief.total_budget_usd, 2)
        violations.append(
            PolicyViolation(
                code="BUDGET_EXCEEDED",
                severity="blocker",
                message=(
                    f"Itinerary total (${effective_total:.2f} USD) exceeds budget cap "
                    f"(${brief.total_budget_usd:.2f} USD) by ${overage:.2f} USD."
                ),
                suggested_fix=(
                    "Downgrade luxury hotels to boutique or budget tier properties, "
                    "switch premium_economy flights to daytime economy legs, or reduce paid tours."
                ),
            )
        )

    # Rule 2: Red-eye avoidance preference
    if preferences.avoid_red_eye:
        for fid in plan.selected_flight_ids:
            flight = FLIGHT_INDEX.get(fid)
            if flight and flight["is_red_eye"]:
                violations.append(
                    PolicyViolation(
                        code="RED_EYE_VIOLATION",
                        severity="blocker",
                        message=(
                            f"Selected flight {fid} "
                            f"({flight['origin']}->{flight['destination']}) is a red-eye."
                        ),
                        suggested_fix=(
                            "Replace red-eye flight with a daytime departure from the catalog."
                        ),
                    )
                )

    # Rule 3: Accessibility requirement check
    if "wheelchair_accessible" in {a.lower() for a in preferences.accessibility_needs}:
        for hid in plan.selected_hotel_ids:
            hotel = HOTEL_INDEX.get(hid)
            if hotel and not hotel["wheelchair_accessible"]:
                violations.append(
                    PolicyViolation(
                        code="ACCESSIBILITY_VIOLATION",
                        severity="blocker",
                        message=(
                            f"Selected hotel {hid} ({hotel['name']}) "
                            "is not marked wheelchair accessible."
                        ),
                        suggested_fix="Swap to a wheelchair-accessible hotel in the same city.",
                    )
                )

    # Rule 4: Daily pacing limit
    for day in plan.days:
        if len(day.activities) > preferences.max_daily_activities:
            violations.append(
                PolicyViolation(
                    code="OVERPACKED_DAY",
                    severity="blocker",
                    message=(
                        f"Day {day.day_number} in {day.city} schedules "
                        f"{len(day.activities)} activities, "
                        f"exceeding traveler's max of {preferences.max_daily_activities}/day."
                    ),
                    suggested_fix=(
                        f"Trim Day {day.day_number} to at most "
                        f"{preferences.max_daily_activities} activities."
                    ),
                )
            )

    # Rule 5: All requested destination cities covered
    planned_cities = {d.city.strip().lower() for d in plan.days}
    for stay in brief.destinations:
        if stay.city.strip().lower() not in planned_cities:
            violations.append(
                PolicyViolation(
                    code="MISSING_DESTINATION",
                    severity="blocker",
                    message=(
                        f"Requested destination '{stay.city}' is missing from the daily schedule."
                    ),
                    suggested_fix=f"Add {stay.nights} day(s) covering {stay.city}.",
                )
            )

    # Rule 6: Dietary preference warning if food activities lack required dietary tag
    dietary_req = {d.strip().lower() for d in preferences.dietary_requirements}
    if dietary_req:
        food_activities = [
            ACTIVITY_INDEX[aid]
            for aid in all_activity_ids
            if aid in ACTIVITY_INDEX and ACTIVITY_INDEX[aid]["category"] == "food"
        ]
        if food_activities and not any(
            dietary_req.intersection({t.lower() for t in act["tags"]}) for act in food_activities
        ):
            violations.append(
                PolicyViolation(
                    code="DIETARY_MISMATCH",
                    severity="warning",
                    message=(
                        f"Selected dining activities do not match dietary preference(s): "
                        f"{sorted(dietary_req)}."
                    ),
                    suggested_fix="Include a dietary-tagged dining experience from the catalog.",
                )
            )

    blocker_count = sum(1 for v in violations if v.severity == "blocker")
    warning_count = sum(1 for v in violations if v.severity == "warning")
    score = max(0, 100 - blocker_count * 25 - warning_count * 10)
    approved = blocker_count == 0

    instructions = (
        "All deterministic budget, pacing, accessibility, and route constraints satisfied."
        if approved
        else "Fix all blocker violations: "
        + " | ".join(f"[{v.code}] {v.suggested_fix}" for v in violations if v.severity == "blocker")
    )

    return VerificationReport(
        approved=approved,
        compliance_score=score,
        violations=violations,
        refinement_instructions=instructions,
    )


def verify_itinerary_constraints(
    plan_json: dict[str, Any],
    brief_json: dict[str, Any],
    preferences_json: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tool wrapper around deterministic itinerary rule verification.

    Args:
      plan_json: Serialized ItineraryPlan dictionary.
      brief_json: Serialized TripBrief dictionary.
      preferences_json: Optional serialized TravelerPreferences dictionary.

    Returns:
      Structured ToolEnvelope containing the VerificationReport.
    """
    try:
        plan = ItineraryPlan.model_validate(plan_json)
        brief = TripBrief.model_validate(brief_json)
        prefs = TravelerPreferences.model_validate(preferences_json or {})
    except Exception as exc:
        return ToolEnvelope(
            status="error",
            error_code="SCHEMA_VALIDATION_ERROR",
            message=f"Could not validate itinerary verification input: {exc}",
        ).model_dump()

    report = evaluate_itinerary_rules(plan=plan, brief=brief, preferences=prefs)
    return ToolEnvelope(
        status="ok",
        message=(
            f"Verification {'APPROVED' if report.approved else 'FAILED'} "
            f"(score={report.compliance_score}/100, violations={len(report.violations)})."
        ),
        data={"verification": report.model_dump()},
    ).model_dump()
