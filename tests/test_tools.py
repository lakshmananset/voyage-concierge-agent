"""Unit tests for deterministic travel tools, budget verifier, and MCP server tools."""

from __future__ import annotations

from voyage_concierge.mcp_server.travel_catalog_server import (
    check_entry_advisory,
    convert_currency,
    list_supported_destinations,
)
from voyage_concierge.schemas import (
    BudgetBreakdown,
    CityStay,
    ItineraryDay,
    ItineraryPlan,
    TravelerPreferences,
    TripBrief,
)
from voyage_concierge.tools import (
    calculate_trip_budget,
    create_simulated_reservation,
    evaluate_itinerary_rules,
    get_weather_and_advisory,
    search_activities_and_dining,
    search_city_hotels,
    search_multi_city_flights,
    verify_itinerary_constraints,
)


def test_search_multi_city_flights_avoids_redeye_and_builds_open_jaw() -> None:
    res = search_multi_city_flights(
        origin="SFO",
        destination_cities=["Tokyo", "Kyoto"],
        travelers=2,
        cabin_class="economy",
        avoid_red_eye=True,
        currency="USD",
    )
    assert res["status"] == "ok"
    legs = res["data"]["recommended_legs"]
    assert len(legs) == 3
    assert [leg["flight_id"] for leg in legs] == ["PH-101", "SB-302", "PH-102"]
    assert all(not leg["is_red_eye"] for leg in legs)
    assert res["data"]["total_flights_usd"] == (690.0 + 115.0 + 670.0) * 2
    assert len(res["data"]["alternative_budget_legs"]) >= 1


def test_search_multi_city_flights_rejects_invalid_inputs() -> None:
    empty = search_multi_city_flights(origin="SFO", destination_cities=[])
    assert empty["status"] == "error"
    assert empty["error_code"] == "EMPTY_DESTINATIONS"

    bad_count = search_multi_city_flights(origin="SFO", destination_cities=["Tokyo"], travelers=0)
    assert bad_count["status"] == "error"
    assert bad_count["error_code"] == "INVALID_TRAVELER_COUNT"


def test_search_city_hotels_filters_style_accessibility_and_returns_fallback() -> None:
    res = search_city_hotels(
        city="Kyoto",
        nights=3,
        max_nightly_usd=250.0,
        preferred_style="boutique",
        require_wheelchair_accessible=True,
    )
    assert res["status"] == "ok"
    rec = res["data"]["recommended_hotel"]
    fallback = res["data"]["budget_fallback_hotel"]
    assert rec["hotel_id"] == "HT-KYO-01"
    assert rec["wheelchair_accessible"] is True
    assert fallback["hotel_id"] == "HT-KYO-03"
    assert res["data"]["recommended_stay_total_usd"] == 210.0 * 3


def test_search_activities_prioritizes_dietary_and_weather_lookup() -> None:
    res = search_activities_and_dining(
        city="Tokyo",
        travelers=2,
        interests=["food", "culture"],
        dietary_requirements=["vegetarian"],
        accessibility_needs=["wheelchair_accessible"],
    )
    assert res["status"] == "ok"
    activities = res["data"]["activities"]
    assert len(activities) >= 3
    assert any("vegetarian" in a["tags"] for a in activities)

    weather = get_weather_and_advisory(city="Tokyo", travel_month="October")
    assert weather["status"] == "ok"
    assert weather["data"]["advisory"]["season"] == "autumn"
    assert "Synthetic Advisory" in weather["data"]["advisory"]["visa_note"]


def test_calculate_trip_budget_deterministic_math_and_fx() -> None:
    res = calculate_trip_budget(
        flight_ids=["PH-101", "SB-302", "PH-102"],
        hotel_nights={"HT-TYO-01": 2, "HT-KYO-01": 2},
        activity_ids=["ACT-TYO-01", "ACT-TYO-02", "ACT-KYO-01"],
        travelers=2,
        budget_cap_usd=5000.0,
        currency="JPY",
    )
    assert res["status"] == "ok"
    budget = res["data"]["budget"]
    assert budget["flights_usd"] == 2950.0
    assert budget["lodging_usd"] == (195.0 * 2) + (210.0 * 2)
    assert budget["activities_and_dining_usd"] == (25.0 + 65.0 + 52.0) * 2
    assert budget["within_budget"] is True
    assert budget["display_currency"] == "JPY"
    assert budget["total_display_currency"] == round(budget["total_usd"] * 150.0, 2)

    bad = calculate_trip_budget(
        flight_ids=["NO-SUCH-FLIGHT"],
        hotel_nights={},
        activity_ids=[],
        travelers=1,
        budget_cap_usd=1000.0,
    )
    assert bad["status"] == "error"
    assert bad["error_code"] == "UNKNOWN_CATALOG_IDS"


def test_evaluate_itinerary_rules_catches_blockers() -> None:
    brief = TripBrief(
        origin_airport="SFO",
        destinations=[CityStay(city="Tokyo", nights=2), CityStay(city="Kyoto", nights=2)],
        travel_month="October",
        travelers=2,
        total_budget_usd=4200.0,
    )
    prefs = TravelerPreferences(
        avoid_red_eye=True,
        accessibility_needs=["wheelchair_accessible"],
        dietary_requirements=["vegetarian"],
        max_daily_activities=2,
    )
    bad_plan = ItineraryPlan(
        trip_title="Overbudget Japan Draft",
        summary="Luxury draft with red-eye and non-accessible hotel.",
        travelers=2,
        selected_flight_ids=["PH-109", "SB-302", "PH-102"],  # PH-109 is red-eye
        selected_hotel_ids=[
            "HT-TYO-02",
            "HT-KYO-02",
        ],  # HT-KYO-02 not wheelchair accessible & luxury
        days=[
            ItineraryDay(
                day_number=1,
                city="Tokyo",
                hotel_id="HT-TYO-02",
                hotel_name="Shibuya Skyline Grand",
                activities=["A", "B", "C"],  # exceeds max_daily_activities=2
                activity_ids=["ACT-TYO-04"],
                daily_estimated_spend_usd=500.0,
            ),
            ItineraryDay(
                day_number=2,
                city="Tokyo",
                hotel_id="HT-TYO-02",
                hotel_name="Shibuya Skyline Grand",
                activities=["D"],
                activity_ids=[],
                daily_estimated_spend_usd=460.0,
            ),
            # Intentionally omit Kyoto from days to trigger MISSING_DESTINATION
        ],
        budget=BudgetBreakdown(
            flights_usd=2610.0,
            lodging_usd=1900.0,
            activities_and_dining_usd=110.0,
            contingency_buffer_usd=231.0,
            total_usd=4851.0,
            budget_cap_usd=4200.0,
            remaining_usd=-651.0,
            within_budget=False,
        ),
    )

    report = evaluate_itinerary_rules(plan=bad_plan, brief=brief, preferences=prefs)
    assert report.approved is False
    codes = {v.code for v in report.violations}
    assert {
        "BUDGET_EXCEEDED",
        "RED_EYE_VIOLATION",
        "ACCESSIBILITY_VIOLATION",
        "OVERPACKED_DAY",
        "MISSING_DESTINATION",
    }.issubset(codes)

    env = verify_itinerary_constraints(
        plan_json=bad_plan.model_dump(),
        brief_json=brief.model_dump(),
        preferences_json=prefs.model_dump(),
    )
    assert env["status"] == "ok"
    assert env["data"]["verification"]["approved"] is False


def test_simulated_reservation_deterministic_confirmation() -> None:
    res1 = create_simulated_reservation(
        trip_title="Autumn Japan",
        flight_ids=["PH-101", "PH-102"],
        hotel_ids=["HT-TYO-01"],
        total_usd=3500.0,
    )
    res2 = create_simulated_reservation(
        trip_title="Autumn Japan",
        flight_ids=["PH-102", "PH-101"],
        hotel_ids=["HT-TYO-01"],
        total_usd=3500.0,
    )
    assert res1["status"] == "ok"
    code1 = res1["data"]["receipt"]["confirmation_code"]
    code2 = res2["data"]["receipt"]["confirmation_code"]
    assert code1.startswith("VOY-")
    assert code1 == code2


def test_mcp_server_tools() -> None:
    fx = convert_currency(1000.0, "EUR")
    assert fx["status"] == "ok"
    assert fx["converted_amount"] == 920.0

    bad_fx = convert_currency(100.0, "ZZZ")
    assert bad_fx["status"] == "error"

    dests = list_supported_destinations()
    assert "Tokyo" in dests["destinations"]
    assert "Lisbon" in dests["destinations"]

    adv = check_entry_advisory("Barcelona")
    assert adv["status"] == "ok"
    assert "Schengen" in adv["advisory"]


def test_mcp_toolset_factory_and_memory_tools() -> None:
    from types import SimpleNamespace

    from voyage_concierge.tools import get_traveler_preferences, update_traveler_preferences
    from voyage_concierge.tools.mcp_client import build_travel_catalog_mcp_toolset

    toolset = build_travel_catalog_mcp_toolset(tool_filter=["convert_currency"])
    assert toolset is not None

    ctx = SimpleNamespace(state={})
    initial = get_traveler_preferences(ctx)  # type: ignore[arg-type]
    assert initial["data"]["preferences"]["home_airport"] == "SFO"

    updated = update_traveler_preferences(
        ctx,  # type: ignore[arg-type]
        home_airport="jfk",
        preferred_currency="EUR",
        dietary_requirements=["vegan"],
    )
    assert updated["status"] == "ok"
    assert updated["data"]["preferences"]["home_airport"] == "JFK"
    assert updated["data"]["preferences"]["preferred_currency"] == "EUR"
