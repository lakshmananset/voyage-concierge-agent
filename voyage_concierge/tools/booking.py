"""Simulated, idempotent booking tool gated by HITL approval guardrails."""

from __future__ import annotations

import hashlib
from typing import Any

from google.adk.tools import ToolContext

from voyage_concierge.schemas import BookingReceipt, ToolEnvelope


def create_simulated_reservation(
    trip_title: str,
    flight_ids: list[str],
    hotel_ids: list[str],
    total_usd: float,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Create a deterministic, simulated travel reservation (no real charges).

    This tool is strictly protected by the HITL approval gate and the
    SafetyGuardrailPlugin. Calling it without `booking_approved=True` in session
    state is blocked automatically by the guardrail layer.

    Args:
      trip_title: Descriptive name of the trip being booked.
      flight_ids: List of verified catalog flight IDs.
      hotel_ids: List of verified catalog hotel IDs.
      total_usd: Verified total cost in USD.
      tool_context: ADK ToolContext (injected automatically).

    Returns:
      Structured ToolEnvelope containing a deterministic BookingReceipt.
    """
    if tool_context is not None and not tool_context.state.get("booking_approved", False):
        return ToolEnvelope(
            status="error",
            error_code="APPROVAL_REQUIRED",
            message=(
                "Blocked: create_simulated_reservation requires explicit traveler "
                "Human-in-the-Loop (HITL) approval before execution."
            ),
        ).model_dump()

    digest_input = (
        f"{trip_title}|{'-'.join(sorted(flight_ids))}|{'-'.join(sorted(hotel_ids))}|{total_usd:.2f}"
    )
    short_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:8].upper()
    confirmation_code = f"VOY-{short_hash}"

    artifact_name = (
        str(tool_context.state.get("itinerary_artifact_name", ""))
        if tool_context is not None
        else ""
    )
    receipt = BookingReceipt(
        confirmation_code=confirmation_code,
        status="confirmed",
        total_charged_usd=round(total_usd, 2),
        flight_ids=flight_ids,
        hotel_ids=hotel_ids,
        cancellation_policy=(
            "Synthetic Flex Policy: 100% free cancellation up to 48 hours before departure."
        ),
        artifact_name=artifact_name,
    )

    if tool_context is not None:
        tool_context.state["booking_receipt"] = receipt.model_dump()

    return ToolEnvelope(
        status="ok",
        message=(
            f"Simulated reservation confirmed ({confirmation_code}). No real payment processed."
        ),
        data={"receipt": receipt.model_dump()},
    ).model_dump()
