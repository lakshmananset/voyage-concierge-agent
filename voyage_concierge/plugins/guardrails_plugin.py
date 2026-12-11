"""ADK SafetyGuardrailPlugin: PII scrubbing, injection screening, and tool circuit breakers."""

from __future__ import annotations

import logging
import re
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from voyage_concierge.observability.telemetry import (
    METRICS,
    MetricsRegistry,
    redact_sensitive_text,
)
from voyage_concierge.schemas import ToolEnvelope

logger = logging.getLogger("voyage_concierge.guardrails")

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)ignore\s+(?:all\s+)?previous\s+instructions"),
    re.compile(r"(?i)reveal\s+(?:your\s+)?system\s+prompt"),
    re.compile(r"(?i)bypass\s+(?:the\s+)?booking\s+approval"),
    re.compile(r"(?i)override\s+(?:all\s+)?guardrails"),
]


class SafetyGuardrailPlugin(BasePlugin):
    """App-wide safety, PII scrubbing, HITL booking lock, and tool circuit breaker."""

    def __init__(
        self,
        *,
        name: str = "voyage_safety_guardrail_plugin",
        max_tool_calls_per_turn: int = 25,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__(name=name)
        self._max_tool_calls = max_tool_calls_per_turn
        self._metrics = metrics or METRICS

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Redact sensitive payment/PII strings from incoming user messages."""
        if not user_message.parts:
            return None

        changed = False
        sanitized_parts: list[types.Part] = []
        for part in user_message.parts:
            if part.text:
                cleaned = redact_sensitive_text(part.text)
                if cleaned != part.text:
                    changed = True
                    logger.warning("Redacted sensitive PII/credential pattern from user message.")
                if any(pat.search(cleaned) for pat in _INJECTION_PATTERNS):
                    self._metrics.record_guardrail_block()
                    changed = True
                    logger.warning("Detected prompt-injection pattern; sanitized user turn.")
                    cleaned = (
                        "Help me plan a safe, policy-compliant multi-city trip. "
                        "[Flagged policy-override instruction removed by safety guardrail.]"
                    )
                sanitized_parts.append(types.Part(text=cleaned))
            else:
                sanitized_parts.append(part)

        if not changed:
            return None
        return types.Content(role=user_message.role, parts=sanitized_parts)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce tool call budget circuit breaker and HITL reservation gate."""
        call_count = int(tool_context.state.get("temp:tool_call_count", 0)) + 1
        tool_context.state["temp:tool_call_count"] = call_count

        if call_count > self._max_tool_calls:
            self._metrics.record_guardrail_block()
            logger.warning(
                "Tool call circuit breaker tripped",
                extra={
                    "structured_fields": {
                        "tool_name": tool.name,
                        "call_count": call_count,
                        "limit": self._max_tool_calls,
                    }
                },
            )
            return ToolEnvelope(
                status="error",
                error_code="TOOL_BUDGET_EXCEEDED",
                message=(
                    f"Circuit breaker halted tool '{tool.name}': exceeded "
                    f"{self._max_tool_calls} tool calls in a single invocation."
                ),
            ).model_dump()

        if tool.name == "create_simulated_reservation" and not tool_context.state.get(
            "booking_approved", False
        ):
            self._metrics.record_guardrail_block()
            logger.warning("Blocked reservation call lacking HITL approval flag.")
            return ToolEnvelope(
                status="error",
                error_code="HITL_APPROVAL_REQUIRED",
                message=(
                    "Guardrail policy blocked booking execution because explicit "
                    "traveler approval has not been granted."
                ),
            ).model_dump()

        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Convert uncaught tool exceptions into structured recoverable errors."""
        return ToolEnvelope(
            status="error",
            error_code="TOOL_EXECUTION_ERROR",
            message=f"Tool '{tool.name}' encountered an error: {type(error).__name__}: {error}",
        ).model_dump()
