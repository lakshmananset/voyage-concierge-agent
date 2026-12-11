"""Strongly typed Pydantic v2 schemas for tools, state, and agent contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ToolEnvelope(BaseModel):
    """Consistent structured response envelope returned by every tool."""

    status: Literal["ok", "error"] = "ok"
    error_code: str | None = None
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class TravelerPreferences(BaseModel):
    """Persistent traveler profile stored under `user:preferences` state."""

    home_airport: str = Field(default="SFO", description="3-letter IATA origin airport code.")
    preferred_currency: Literal["USD", "EUR", "GBP", "JPY", "CAD", "AUD"] = "USD"
    cabin_class: Literal["economy", "premium_economy", "business"] = "economy"
    hotel_style: Literal["budget", "boutique", "business", "luxury"] = "boutique"
    max_hotel_nightly_usd: float = Field(default=260.0, gt=0)
    dietary_requirements: list[str] = Field(
        default_factory=list,
        description="E.g. ['vegetarian'], ['vegan'], ['gluten_free'].",
    )
    accessibility_needs: list[str] = Field(
        default_factory=list,
        description="E.g. ['wheelchair_accessible'].",
    )
    avoid_red_eye: bool = True
    max_daily_activities: int = Field(default=3, ge=1, le=6)
    interests: list[str] = Field(default_factory=lambda: ["culture", "food"])

    @field_validator("home_airport")
    @classmethod
    def _uppercase_airport(cls, value: str) -> str:
        return value.strip().upper()


class CityStay(BaseModel):
    """Requested stay duration for a destination city."""

    city: str = Field(..., min_length=2)
    nights: int = Field(..., ge=1, le=21)


class TripBrief(BaseModel):
    """Structured multi-city trip request extracted during intake."""

    origin_airport: str = Field(default="SFO", min_length=3, max_length=4)
    destinations: list[CityStay] = Field(..., min_length=1, max_length=5)
    travel_month: str = Field(
        default="October",
        description="Target month or season (e.g., 'October', 'Spring').",
    )
    travelers: int = Field(default=2, ge=1, le=12)
    total_budget_usd: float = Field(..., gt=0)
    special_requests: list[str] = Field(default_factory=list)
    request_booking_approval: bool = Field(
        default=True,
        description="Whether to pause for human booking confirmation after verification.",
    )

    @field_validator("origin_airport")
    @classmethod
    def _upper_origin(cls, value: str) -> str:
        return value.strip().upper()


class IntakeDecision(BaseModel):
    """Structured intent classification output from the Intake Router."""

    intent: Literal["plan_trip", "quick_answer"] = Field(
        ...,
        description=(
            "'plan_trip' when the user wants a multi-city itinerary planned or budgeted; "
            "'quick_answer' for preference updates, past-trip recall, or quick travel Q&A."
        ),
    )
    rationale: str = Field(..., description="Short explanation of the routing decision.")
    trip_brief: TripBrief | None = Field(
        default=None,
        description="Populated when intent == 'plan_trip'.",
    )
    direct_query: str = Field(
        default="",
        description="Clean summary of the user question when intent == 'quick_answer'.",
    )


class FlightOption(BaseModel):
    """Synthetic multi-leg flight itinerary option."""

    flight_id: str
    carrier: str
    origin: str
    destination: str
    cabin_class: Literal["economy", "premium_economy", "business"]
    departure_hour_local: int = Field(..., ge=0, le=23)
    duration_hours: float = Field(..., gt=0)
    stops: int = Field(..., ge=0, le=3)
    is_red_eye: bool
    refundable: bool = True
    price_per_person_usd: float = Field(..., gt=0)


class FlightResearchResult(BaseModel):
    """Output contract of the parallel Flight Research specialist."""

    recommended_legs: list[FlightOption] = Field(default_factory=list)
    alternative_budget_legs: list[FlightOption] = Field(default_factory=list)
    total_flights_usd: float = Field(default=0.0, ge=0)
    notes: str = ""


class HotelOption(BaseModel):
    """Synthetic city hotel option."""

    hotel_id: str
    city: str
    name: str
    neighborhood: str
    style: Literal["budget", "boutique", "business", "luxury"]
    rating: float = Field(..., ge=1.0, le=5.0)
    nightly_rate_usd: float = Field(..., gt=0)
    free_cancellation: bool = True
    wheelchair_accessible: bool = True
    transit_score: int = Field(default=90, ge=1, le=100)


class HotelResearchResult(BaseModel):
    """Output contract of the parallel Hotel Research specialist."""

    recommended_hotels: list[HotelOption] = Field(default_factory=list)
    alternative_budget_hotels: list[HotelOption] = Field(default_factory=list)
    total_lodging_usd: float = Field(default=0.0, ge=0)
    notes: str = ""


class ActivityOption(BaseModel):
    """Synthetic curated activity or dining recommendation."""

    activity_id: str
    city: str
    title: str
    category: str
    duration_hours: float = Field(..., gt=0)
    price_per_person_usd: float = Field(..., ge=0)
    tags: list[str] = Field(default_factory=list)
    indoor: bool = False


class WeatherAdvisory(BaseModel):
    """Synthetic seasonal weather and entry advisory for a city."""

    city: str
    season: str
    avg_high_c: int
    avg_low_c: int
    rain_chance_pct: int = Field(..., ge=0, le=100)
    packing_tip: str
    visa_note: str


class ActivityResearchResult(BaseModel):
    """Output contract of the parallel Activity & Weather specialist."""

    recommended_activities: list[ActivityOption] = Field(default_factory=list)
    weather_advisories: list[WeatherAdvisory] = Field(default_factory=list)
    estimated_activities_usd: float = Field(default=0.0, ge=0)
    notes: str = ""


class ItineraryDay(BaseModel):
    """Single day in the synthesized multi-city itinerary."""

    day_number: int = Field(..., ge=1)
    city: str
    hotel_id: str
    hotel_name: str
    activities: list[str] = Field(default_factory=list)
    activity_ids: list[str] = Field(default_factory=list)
    transit_notes: str = ""
    daily_estimated_spend_usd: float = Field(default=0.0, ge=0)


class BudgetBreakdown(BaseModel):
    """Deterministic itemized trip cost breakdown."""

    flights_usd: float = Field(..., ge=0)
    lodging_usd: float = Field(..., ge=0)
    activities_and_dining_usd: float = Field(..., ge=0)
    contingency_buffer_usd: float = Field(default=0.0, ge=0)
    total_usd: float = Field(..., ge=0)
    budget_cap_usd: float = Field(..., gt=0)
    remaining_usd: float = 0.0
    within_budget: bool = True
    display_currency: str = "USD"
    total_display_currency: float = Field(default=0.0, ge=0)


class ItineraryPlan(BaseModel):
    """Complete synthesized multi-city travel plan."""

    trip_title: str
    summary: str
    travelers: int = Field(..., ge=1)
    selected_flight_ids: list[str] = Field(default_factory=list)
    selected_hotel_ids: list[str] = Field(default_factory=list)
    days: list[ItineraryDay] = Field(default_factory=list)
    budget: BudgetBreakdown
    advisories: list[str] = Field(default_factory=list)
    revision_notes: str = ""


class PolicyViolation(BaseModel):
    """Specific deterministic or qualitative violation found during verification."""

    code: str
    severity: Literal["blocker", "warning"] = "blocker"
    message: str
    suggested_fix: str


class VerificationReport(BaseModel):
    """Output of the hybrid deterministic + critic verification stage."""

    approved: bool
    compliance_score: int = Field(..., ge=0, le=100)
    violations: list[PolicyViolation] = Field(default_factory=list)
    refinement_instructions: str = ""


class BookingApprovalDecision(BaseModel):
    """Expected Human-in-the-Loop (HITL) response schema for booking approval."""

    approved: bool = Field(..., description="True to execute simulated reservation, False to skip.")
    traveler_note: str = Field(default="", description="Optional note from the traveler.")


class BookingReceipt(BaseModel):
    """Synthetic booking confirmation returned after HITL approval."""

    confirmation_code: str
    status: Literal["confirmed", "declined_by_traveler"]
    total_charged_usd: float = Field(default=0.0, ge=0)
    flight_ids: list[str] = Field(default_factory=list)
    hotel_ids: list[str] = Field(default_factory=list)
    cancellation_policy: str
    artifact_name: str = ""
